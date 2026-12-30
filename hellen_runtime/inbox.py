"""Durable per-session inbox and safe-point user input delivery (ADR-0011)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    SessionId,
    UserInputStatus,
    UserInputStep,
)
from hellen_storage.psi.contracts.alpha import BlobRef

try:  # POSIX advisory file lock for cross-process mutations.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback is documented
    fcntl = None  # type: ignore[assignment]

_FILE_MODE = 0o600
_DIR_MODE = 0o700


class InboxStatus(StrEnum):
    QUEUED = "queued"
    PENDING = "pending"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class InboxError(ValueError):
    """Invalid inbox operation or item."""


class InboxConflictError(InboxError):
    """Duplicate message/inbox id or invalid state transition."""


class InboxNotFoundError(InboxError):
    """Inbox item not found for owner session."""


class InboxStoreError(InboxError):
    """Corrupt or unreadable durable inbox storage."""


@dataclass(frozen=True, slots=True)
class InboxItem:
    session_id: str
    message_id: str
    status: InboxStatus = InboxStatus.QUEUED
    inbox_id: str | None = None
    text: str | None = None
    input: Any = None
    attachments: tuple[BlobRef, ...] = ()
    actor: str = Actor.USER.value
    exchange_id: str | None = None
    participant_id: str | None = None
    target_participant_id: str | None = None
    owner: str = "shared"
    run_id: str | None = None
    retryable: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    delivered_at: datetime | None = None
    cancelled_at: datetime | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "message_id": self.message_id,
            "inbox_id": self.inbox_id,
            "status": self.status.value,
            "actor": self.actor,
            "text": self.text,
            "input": self.input,
            "attachments": [
                {
                    "sha256": ref.sha256,
                    "media_type": ref.media_type,
                    "size": ref.size,
                }
                for ref in self.attachments
            ],
            "exchange_id": self.exchange_id,
            "participant_id": self.participant_id,
            "target_participant_id": self.target_participant_id,
            "owner": self.owner,
            "run_id": self.run_id,
            "retryable": self.retryable,
            "created_at": self.created_at.astimezone(UTC).isoformat(),
            "updated_at": self.updated_at.astimezone(UTC).isoformat(),
            "delivered_at": (
                self.delivered_at.astimezone(UTC).isoformat()
                if self.delivered_at is not None
                else None
            ),
            "cancelled_at": (
                self.cancelled_at.astimezone(UTC).isoformat()
                if self.cancelled_at is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InboxItem:
        session_id = raw.get("session_id")
        message_id = raw.get("message_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise InboxStoreError("inbox item session_id must be non-empty")
        if not isinstance(message_id, str) or not message_id.strip():
            raise InboxStoreError("inbox item message_id must be non-empty")
        inbox_id = raw.get("inbox_id")
        if inbox_id is not None and (not isinstance(inbox_id, str) or not inbox_id.strip()):
            raise InboxStoreError("inbox item inbox_id must be non-empty string or null")
        status_raw = raw.get("status", InboxStatus.QUEUED.value)
        try:
            status = InboxStatus(str(status_raw))
        except ValueError as error:
            raise InboxStoreError(f"invalid inbox status: {status_raw!r}") from error
        raw_attachments = raw.get("attachments", [])
        if not isinstance(raw_attachments, list):
            raise InboxStoreError("inbox item attachments must be a list")
        attachments: list[BlobRef] = []
        for entry in raw_attachments:
            if not isinstance(entry, Mapping):
                raise InboxStoreError("inbox item attachment must be an object")
            try:
                attachments.append(
                    BlobRef(
                        sha256=str(entry["sha256"]),
                        media_type=str(entry["media_type"]),
                        size=int(entry["size"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise InboxStoreError(f"invalid inbox attachment: {error}") from error
        actor = raw.get("actor", Actor.USER.value)
        if actor != Actor.USER.value:
            raise InboxStoreError("inbox item actor must be user")
        text = raw.get("text")
        if text is not None and not isinstance(text, str):
            raise InboxStoreError("inbox item text must be string or null")
        exchange_id = raw.get("exchange_id")
        if exchange_id is not None and (
            not isinstance(exchange_id, str) or not exchange_id.strip()
        ):
            raise InboxStoreError("inbox item exchange_id must be non-empty string or null")
        participant_id = _validate_participant_ref(
            raw.get("participant_id"),
            "participant_id",
        )
        target_participant_id = _validate_participant_ref(
            raw.get("target_participant_id"),
            "target_participant_id",
        )
        if participant_id is not None and target_participant_id is not None:
            if participant_id != target_participant_id:
                raise InboxStoreError("inbox participant_id and target_participant_id differ")
        elif participant_id is not None:
            target_participant_id = participant_id
        elif target_participant_id is not None:
            participant_id = target_participant_id
        owner_raw = raw.get("owner", "shared")
        if not isinstance(owner_raw, str) or not _valid_owner(owner_raw):
            raise InboxStoreError("inbox item owner must be shared or participant:<id>")
        owner = owner_raw
        run_id = raw.get("run_id")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise InboxStoreError("inbox item run_id must be non-empty string or null")
        retryable_raw = raw.get("retryable", False)
        if not isinstance(retryable_raw, bool):
            raise InboxStoreError("inbox item retryable must be bool")
        created_at = _parse_dt(raw.get("created_at"), "created_at")
        updated_at = _parse_dt(raw.get("updated_at", created_at.isoformat()), "updated_at")
        delivered_at = _parse_optional_dt(raw.get("delivered_at"), "delivered_at")
        cancelled_at = _parse_optional_dt(raw.get("cancelled_at"), "cancelled_at")
        try:
            normalized = UserInputStep(
                message_id=message_id,
                inbox_id=inbox_id,
                text=text,
                input=raw.get("input"),
                attachments=tuple(attachments),
                actor=Actor.USER,
                status=UserInputStatus.DELIVERED,
                session_id=SessionId(session_id),
                exchange_id=exchange_id,
            )
        except (TypeError, ValueError) as error:
            raise InboxStoreError(f"invalid inbox item: {error}") from error
        return cls(
            session_id=session_id,
            message_id=message_id,
            status=status,
            inbox_id=inbox_id,
            text=normalized.text,
            input=normalized.input,
            attachments=normalized.attachments,
            actor=normalized.actor.value,
            exchange_id=exchange_id,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            owner=owner,
            run_id=run_id,
            retryable=retryable_raw,
            created_at=created_at,
            updated_at=updated_at,
            delivered_at=delivered_at,
            cancelled_at=cancelled_at,
        )


def inbox_payload(item: InboxItem) -> dict[str, object]:
    return {
        "id": item.message_id,
        "session_id": item.session_id,
        "message_id": item.message_id,
        "inbox_id": item.inbox_id,
        "status": item.status.value,
        "actor": item.actor,
        "text": item.text,
        "input": item.input,
        "attachments": [
            {
                "sha256": ref.sha256,
                "media_type": ref.media_type,
                "size": ref.size,
                "uri": f"blob://{ref.sha256}",
            }
            for ref in item.attachments
        ],
        "exchange_id": item.exchange_id,
        "owner": item.owner,
        "participant_id": item.participant_id,
        "target_participant_id": item.target_participant_id,
        "target": item.target_participant_id,
        "created_at": item.created_at.astimezone(UTC).isoformat(),
        "received_at": item.created_at.astimezone(UTC).isoformat(),
        "updated_at": item.updated_at.astimezone(UTC).isoformat(),
        "delivered_at": (
            item.delivered_at.astimezone(UTC).isoformat() if item.delivered_at is not None else None
        ),
        "cancelled_at": (
            item.cancelled_at.astimezone(UTC).isoformat() if item.cancelled_at is not None else None
        ),
    }


def item_to_user_input(item: InboxItem) -> UserInputStep:
    try:
        return UserInputStep(
            message_id=item.message_id,
            inbox_id=item.inbox_id,
            text=item.text,
            input=item.input,
            attachments=item.attachments,
            actor=Actor.USER,
            status=UserInputStatus.DELIVERED,
            session_id=SessionId(item.session_id),
            exchange_id=item.exchange_id,
        )
    except (TypeError, ValueError) as error:
        raise InboxError(f"cannot build user input step: {error}") from error


@dataclass(frozen=True, slots=True)
class InboxRunContext:
    """Active run context shared by inbox targeting and agent invocations."""

    run_id: str
    participant_id: str | None = None
    invocation_id: str | None = None
    hop: int = 0
    chain: tuple[str, ...] = ()
    parent_invocation_id: str | None = None
    root_invocation_id: str | None = None
    session_id: str | None = None


_CURRENT_RUN_CONTEXT: ContextVar[InboxRunContext | None] = ContextVar(
    "hellen_current_run_context",
    default=None,
)


class _CurrentRunContextApi:
    """ContextVar accessors for task-scoped active run context."""

    def bind(self, context: InboxRunContext) -> Token[InboxRunContext | None]:
        return _CURRENT_RUN_CONTEXT.set(context)

    def reset(self, token: Token[InboxRunContext | None]) -> None:
        _CURRENT_RUN_CONTEXT.reset(token)

    def get(self) -> InboxRunContext | None:
        return _CURRENT_RUN_CONTEXT.get()

    def __call__(self) -> InboxRunContext | None:
        return self.get()


current_run_context = _CurrentRunContextApi()


def bind_current_run_context(context: InboxRunContext) -> Token[InboxRunContext | None]:
    return current_run_context.bind(context)


def reset_current_run_context(token: Token[InboxRunContext | None]) -> None:
    current_run_context.reset(token)


def get_current_run_context() -> InboxRunContext | None:
    return current_run_context.get()


class InboxRunTracker:
    """Tracks active agent runs per session and optional participant lanes.

    ``participant_id=None`` is the default session-level lane. It conflicts
    with any active participant lane, while different explicit participant
    lanes may coexist. ``active(session_id)`` / no-arg ``active_context`` and
    ``active_participant`` preserve legacy default-lane behavior: the default
    lane wins when active, otherwise the lexicographically first active
    participant lane is selected deterministically.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, dict[str | None, InboxRunContext]] = {}

    def begin(
        self,
        session_id: str,
        participant_id: str | None = None,
        *,
        invocation_id: str | None = None,
        hop: int = 0,
        chain: tuple[str, ...] = (),
        parent_invocation_id: str | None = None,
        root_invocation_id: str | None = None,
    ) -> str:
        context = self._make_context(
            session_id=session_id,
            participant_id=participant_id,
            invocation_id=invocation_id,
            hop=hop,
            chain=chain,
            parent_invocation_id=parent_invocation_id,
            root_invocation_id=root_invocation_id,
        )
        with self._lock:
            lanes = self._active.setdefault(session_id, {})
            if participant_id is None:
                # Default lane replaces all lanes to keep default-vs-lane exclusivity.
                lanes.clear()
                lanes[None] = context
            else:
                # A participant lane replaces the conflicting default lane, but
                # preserves other participant lanes.
                lanes.pop(None, None)
                lanes[participant_id] = context
        return context.run_id

    def try_begin(
        self,
        session_id: str,
        participant_id: str | None = None,
        *,
        invocation_id: str | None = None,
        hop: int = 0,
        chain: tuple[str, ...] = (),
        parent_invocation_id: str | None = None,
        root_invocation_id: str | None = None,
    ) -> str | None:
        context = self._make_context(
            session_id=session_id,
            participant_id=participant_id,
            invocation_id=invocation_id,
            hop=hop,
            chain=chain,
            parent_invocation_id=parent_invocation_id,
            root_invocation_id=root_invocation_id,
        )
        with self._lock:
            lanes = self._active.get(session_id)
            if lanes:
                if participant_id is None:
                    # Default lane conflicts with any active lane.
                    return None
                if None in lanes or participant_id in lanes:
                    # Default lane or the same participant lane is busy.
                    return None
                lanes[participant_id] = context
            else:
                self._active[session_id] = {participant_id: context}
            return context.run_id

    @staticmethod
    def _make_context(
        *,
        session_id: str,
        participant_id: str | None,
        invocation_id: str | None,
        hop: int,
        chain: tuple[str, ...],
        parent_invocation_id: str | None,
        root_invocation_id: str | None,
    ) -> InboxRunContext:
        resolved_chain = tuple(chain)
        if not resolved_chain and participant_id is not None:
            resolved_chain = (participant_id,)
        return InboxRunContext(
            run_id=f"run-{uuid.uuid4().hex}",
            participant_id=participant_id,
            invocation_id=invocation_id,
            hop=hop,
            chain=resolved_chain,
            parent_invocation_id=parent_invocation_id,
            root_invocation_id=root_invocation_id,
            session_id=session_id,
        )

    def end(self, session_id: str, run_id: str) -> None:
        with self._lock:
            lanes = self._active.get(session_id)
            if not lanes:
                return
            for lane in list(lanes):
                if lanes[lane].run_id == run_id:
                    lanes.pop(lane, None)
                    break
            if not lanes:
                self._active.pop(session_id, None)

    def _selected_context_locked(self, session_id: str) -> InboxRunContext | None:
        lanes = self._active.get(session_id)
        if not lanes:
            return None
        default = lanes.get(None)
        if default is not None:
            return default
        participant_keys = sorted(key for key in lanes if key is not None)
        if not participant_keys:
            return None
        return lanes.get(participant_keys[0])

    def active(self, session_id: str) -> str | None:
        with self._lock:
            current = self._selected_context_locked(session_id)
            return None if current is None else current.run_id

    def active_for(
        self,
        session_id: str,
        participant_id: str | None,
    ) -> str | None:
        with self._lock:
            lanes = self._active.get(session_id)
            if not lanes:
                return None
            current = lanes.get(participant_id)
            return None if current is None else current.run_id

    def active_participant(
        self,
        session_id: str,
        participant_id: str | None = None,
    ) -> str | None:
        with self._lock:
            lanes = self._active.get(session_id)
            if not lanes:
                return None
            if participant_id is not None:
                current = lanes.get(participant_id)
                return None if current is None else current.participant_id
            current = self._selected_context_locked(session_id)
            return None if current is None else current.participant_id

    def active_context(
        self,
        session_id: str,
        participant_id: str | None = None,
    ) -> InboxRunContext | None:
        with self._lock:
            lanes = self._active.get(session_id)
            if not lanes:
                return None
            if participant_id is not None:
                return lanes.get(participant_id)
            return self._selected_context_locked(session_id)


class InboxStore:
    """Thread- and cross-process-safe atomic JSON inbox store."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        root = Path(data_dir).expanduser()
        self.path = root if root.suffix == ".json" else root / "inbox.json"
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._items: list[InboxItem] = []
        parent = self.path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        if self.path.exists() and self.path.is_dir():
            raise InboxStoreError("inbox storage path must not be a directory")
        with self._file_guard(reload=False):
            if not self.path.exists():
                self._save_locked([])
            self._items = self._load_locked()

    @contextmanager
    def _file_guard(self, *, reload: bool = True) -> Iterator[None]:
        self._lock.acquire()
        lock_fd: int | None = None
        try:
            parent = self.path.parent
            if parent and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
            if fcntl is not None:
                lock_fd = os.open(
                    self.lock_path,
                    os.O_RDWR | os.O_CREAT,
                    _FILE_MODE,
                )
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if reload:
                self._items = self._load_locked()
            yield
        finally:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
            self._lock.release()

    def _load_locked(self) -> list[InboxItem]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise InboxStoreError("cannot read durable inbox storage") from error
        if isinstance(raw, list):
            entries = raw
        elif isinstance(raw, Mapping) and isinstance(raw.get("items"), list):
            entries = raw["items"]
        else:
            raise InboxStoreError("inbox storage must contain a list of items")
        items: list[InboxItem] = []
        seen_messages: set[tuple[str, str]] = set()
        seen_inboxes: set[tuple[str, str]] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise InboxStoreError("inbox storage items must be objects")
            item = InboxItem.from_dict(entry)
            key = (item.session_id, item.message_id)
            if key in seen_messages:
                raise InboxStoreError("duplicate inbox message_id in storage")
            seen_messages.add(key)
            if item.inbox_id is not None:
                inbox_key = (item.session_id, item.inbox_id)
                if inbox_key in seen_inboxes:
                    raise InboxStoreError("duplicate inbox_id in storage")
                seen_inboxes.add(inbox_key)
            items.append(item)
        return items

    def _save_locked(self, items: Sequence[InboxItem]) -> None:
        parent = self.path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        payload = {
            "version": 1,
            "items": [item.to_dict() for item in items],
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _FILE_MODE)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, _FILE_MODE)
            os.replace(tmp, self.path)
            os.chmod(self.path, _FILE_MODE)
            self._fsync_parent()
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise

    def _fsync_parent(self) -> None:
        parent = self.path.parent
        if not parent:
            return
        try:
            fd = os.open(parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    @staticmethod
    def _validate_session(session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise InboxError("inbox session_id must be non-empty")
        return session_id.strip()

    def list(
        self,
        session_id: str,
        *,
        status: InboxStatus | str | None = None,
    ) -> tuple[InboxItem, ...]:
        sid = self._validate_session(session_id)
        parsed_status: InboxStatus | None = None
        if status is not None:
            try:
                parsed_status = (
                    status if isinstance(status, InboxStatus) else InboxStatus(str(status))
                )
            except ValueError as error:
                raise InboxError(
                    "inbox status must be queued|pending|delivered|cancelled"
                ) from error
        with self._file_guard():
            return tuple(
                item
                for item in self._items
                if item.session_id == sid
                and (parsed_status is None or item.status is parsed_status)
            )

    def enqueue(
        self,
        session_id: str,
        *,
        message_id: str,
        inbox_id: str | None = None,
        text: str | None = None,
        input: Any = None,
        attachments: Sequence[BlobRef] = (),
        actor: Actor | str = Actor.USER,
        exchange_id: str | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        owner: str = "shared",
        run_id: str | None = None,
    ) -> InboxItem:
        sid = self._validate_session(session_id)
        try:
            template = UserInputStep(
                message_id=message_id,
                inbox_id=inbox_id,
                text=text,
                input=input,
                attachments=tuple(attachments),
                actor=actor if isinstance(actor, Actor) else Actor(str(actor)),
                status=UserInputStatus.DELIVERED,
                session_id=SessionId(sid),
                exchange_id=exchange_id,
            )
        except (TypeError, ValueError) as error:
            raise InboxError(f"invalid inbox item: {error}") from error
        participant_id = _validate_participant_ref(participant_id, "participant_id")
        target_participant_id = _validate_participant_ref(
            target_participant_id,
            "target_participant_id",
        )
        if participant_id is not None and target_participant_id is not None:
            if participant_id != target_participant_id:
                raise InboxError("participant_id and target_participant_id differ")
        elif participant_id is not None:
            target_participant_id = participant_id
        elif target_participant_id is not None:
            participant_id = target_participant_id
        if not _valid_owner(owner):
            raise InboxError("owner must be shared or participant:<id>")
        with self._file_guard():
            for item in self._items:
                if item.session_id != sid:
                    continue
                if item.message_id == template.message_id:
                    raise InboxConflictError(f"duplicate inbox message_id {template.message_id!r}")
                if template.inbox_id is not None and item.inbox_id == template.inbox_id:
                    raise InboxConflictError(f"duplicate inbox inbox_id {template.inbox_id!r}")
            now = self._clock()
            item = InboxItem(
                session_id=sid,
                message_id=template.message_id,
                status=InboxStatus.QUEUED,
                inbox_id=template.inbox_id,
                text=template.text,
                input=template.input,
                attachments=template.attachments,
                actor=template.actor.value,
                exchange_id=template.exchange_id,
                participant_id=participant_id,
                target_participant_id=target_participant_id,
                owner=owner,
                run_id=run_id,
                created_at=now,
                updated_at=now,
            )
            updated = [*self._items, item]
            self._save_locked(updated)
            return item

    def get(self, session_id: str, message_id: str) -> InboxItem:
        sid = self._validate_session(session_id)
        with self._file_guard():
            for item in self._items:
                if item.session_id == sid and item.message_id == message_id:
                    return item
        raise InboxNotFoundError(f"inbox item {message_id!r} not found")

    def cancel(self, session_id: str, message_id: str) -> InboxItem:
        sid = self._validate_session(session_id)
        with self._file_guard():
            found: InboxItem | None = None
            updated: list[InboxItem] = []
            changed = False
            for item in self._items:
                if item.session_id == sid and item.message_id == message_id:
                    if item.status is InboxStatus.DELIVERED:
                        raise InboxConflictError("inbox item already delivered")
                    if item.status is InboxStatus.PENDING:
                        raise InboxConflictError("inbox item is pending delivery")
                    if item.status is InboxStatus.CANCELLED:
                        found = item
                    else:
                        now = self._clock()
                        found = replace(
                            item,
                            status=InboxStatus.CANCELLED,
                            updated_at=now,
                            cancelled_at=now,
                        )
                        changed = True
                    updated.append(found)
                else:
                    updated.append(item)
            if found is None:
                raise InboxNotFoundError(f"inbox item {message_id!r} not found")
            if changed:
                self._save_locked(updated)
            return found

    def claim_pending(
        self,
        session_id: str,
        *,
        run_id: str | None = None,
        claim_all: bool = False,
        active_participant_id: str | None = None,
    ) -> tuple[InboxItem, ...]:
        """Atomically move eligible queued items to pending (not delivered yet)."""
        sid = self._validate_session(session_id)
        with self._file_guard():
            eligible: list[InboxItem] = []
            for item in self._items:
                if item.session_id != sid or item.status is not InboxStatus.QUEUED:
                    continue
                if claim_all or run_id is None:
                    eligible.append(item)
                    continue
                if item.target_participant_id is not None:
                    # Targeted input waits for a matching active agent run.
                    if item.target_participant_id == active_participant_id:
                        eligible.append(item)
                    continue
                if item.run_id == run_id or item.retryable:
                    eligible.append(item)
            if not eligible:
                return ()
            now = self._clock()
            claimed_ids = {item.message_id for item in eligible}
            updated: list[InboxItem] = []
            claimed: list[InboxItem] = []
            for item in self._items:
                if item.session_id == sid and item.message_id in claimed_ids:
                    pending = replace(
                        item,
                        status=InboxStatus.PENDING,
                        updated_at=now,
                        run_id=run_id if run_id is not None else item.run_id,
                    )
                    updated.append(pending)
                    claimed.append(pending)
                else:
                    updated.append(item)
            self._save_locked(updated)
            return tuple(claimed)

    def claim_queued(self, session_id: str) -> tuple[InboxItem, ...]:
        """Compatibility helper: claim all queued items as pending."""
        return self.claim_pending(session_id, run_id=None, claim_all=True)

    def ack_delivered(
        self,
        session_id: str,
        message_ids: Sequence[str],
        *,
        run_id: str | None = None,
    ) -> tuple[InboxItem, ...]:
        """Mark pending items delivered only after their archive step exists."""
        sid = self._validate_session(session_id)
        wanted = {str(item) for item in message_ids}
        if not wanted:
            return ()
        with self._file_guard():
            now = self._clock()
            updated: list[InboxItem] = []
            acked: list[InboxItem] = []
            for item in self._items:
                if (
                    item.session_id == sid
                    and item.status is InboxStatus.PENDING
                    and item.message_id in wanted
                    and (run_id is None or item.run_id == run_id)
                ):
                    delivered = replace(
                        item,
                        status=InboxStatus.DELIVERED,
                        updated_at=now,
                        delivered_at=now,
                        retryable=False,
                    )
                    updated.append(delivered)
                    acked.append(delivered)
                else:
                    updated.append(item)
            if acked:
                self._save_locked(updated)
            return tuple(acked)

    def release_pending(
        self,
        session_id: str,
        *,
        run_id: str | None = None,
        retryable: bool = True,
    ) -> tuple[InboxItem, ...]:
        """Return pending items to queued (normally retryable after failure)."""
        sid = self._validate_session(session_id)
        with self._file_guard():
            now = self._clock()
            updated: list[InboxItem] = []
            released: list[InboxItem] = []
            for item in self._items:
                if (
                    item.session_id == sid
                    and item.status is InboxStatus.PENDING
                    and (run_id is None or item.run_id == run_id)
                ):
                    queued = replace(
                        item,
                        status=InboxStatus.QUEUED,
                        updated_at=now,
                        run_id=None,
                        retryable=retryable,
                    )
                    updated.append(queued)
                    released.append(queued)
                else:
                    updated.append(item)
            if released:
                self._save_locked(updated)
            return tuple(released)

    def mark_run_retryable(
        self,
        session_id: str,
        run_id: str,
    ) -> tuple[InboxItem, ...]:
        """Make queued items targeted to a failed run eligible on retry."""
        sid = self._validate_session(session_id)
        with self._file_guard():
            now = self._clock()
            updated: list[InboxItem] = []
            marked: list[InboxItem] = []
            for item in self._items:
                if (
                    item.session_id == sid
                    and item.status is InboxStatus.QUEUED
                    and item.run_id == run_id
                ):
                    retryable = replace(
                        item,
                        updated_at=now,
                        run_id=None,
                        retryable=True,
                    )
                    updated.append(retryable)
                    marked.append(retryable)
                else:
                    updated.append(item)
            if marked:
                self._save_locked(updated)
            return tuple(marked)

    def reconcile_pending(
        self,
        session_id: str,
        archived_message_ids: Sequence[str],
    ) -> tuple[tuple[InboxItem, ...], tuple[InboxItem, ...]]:
        """Ack archived pending items; release unarchived ones for retry."""
        sid = self._validate_session(session_id)
        archived = {str(item) for item in archived_message_ids}
        with self._file_guard():
            now = self._clock()
            updated: list[InboxItem] = []
            acked: list[InboxItem] = []
            released: list[InboxItem] = []
            for item in self._items:
                if item.session_id != sid or item.status is not InboxStatus.PENDING:
                    updated.append(item)
                    continue
                if item.message_id in archived:
                    delivered = replace(
                        item,
                        status=InboxStatus.DELIVERED,
                        updated_at=now,
                        delivered_at=now,
                        retryable=False,
                    )
                    updated.append(delivered)
                    acked.append(delivered)
                else:
                    queued = replace(
                        item,
                        status=InboxStatus.QUEUED,
                        updated_at=now,
                        run_id=None,
                        retryable=True,
                    )
                    updated.append(queued)
                    released.append(queued)
            if acked or released:
                self._save_locked(updated)
            return tuple(acked), tuple(released)

    def queued(self, session_id: str) -> tuple[InboxItem, ...]:
        return self.list(session_id, status=InboxStatus.QUEUED)


_DELIVERY_QUEUE: ContextVar[asyncio.Queue[tuple[InboxItem, ...]] | None] = ContextVar(
    "hellen_inbox_delivery_queue",
    default=None,
)


def bind_delivery_queue(queue: asyncio.Queue[tuple[InboxItem, ...]]) -> Any:
    return _DELIVERY_QUEUE.set(queue)


def reset_delivery_queue(token: Any) -> None:
    _DELIVERY_QUEUE.reset(token)


class InboxInputSource:
    """ToolLoop input_source provider for active-run safe-point delivery."""

    def __init__(
        self,
        store: InboxStore,
        *,
        tracker: InboxRunTracker | None = None,
        on_delivered: Callable[[str, tuple[InboxItem, ...]], Awaitable[None]] | None = None,
    ) -> None:
        self._store = store
        self._tracker = tracker or InboxRunTracker()
        self._on_delivered = on_delivered
        self._delivery_queues: dict[str, set[asyncio.Queue[tuple[InboxItem, ...]]]] = {}
        self._delivery_lock = threading.Lock()

    @staticmethod
    def _session_id(request: object, context: object | None) -> str | None:
        raw = getattr(getattr(request, "session", None), "id", None)
        if raw is None and context is not None:
            raw = getattr(context, "session_id", None)
        if raw is None:
            return None
        text = str(raw).strip()
        return text or None

    async def pending_inputs(
        self,
        request: object,
        context: object | None = None,
    ) -> tuple[UserInputStep, ...]:
        session_id = self._session_id(request, context)
        if session_id is None:
            return ()
        current_context = current_run_context.get()
        run_id: str | None
        if current_context is not None and current_context.session_id == session_id:
            run_id = current_context.run_id
            active_participant = current_context.participant_id
        else:
            run_id = self._tracker.active(session_id)
            if run_id is None:
                # No active run: queued items must wait for an explicit next
                # top-level user Turn/Exchange (ADR-0011), never a silent injection.
                return ()
            active_participant = self._tracker.active_participant(session_id)
        items = self._store.claim_pending(
            session_id,
            run_id=run_id,
            active_participant_id=active_participant,
        )
        if not items:
            return ()
        steps = tuple(item_to_user_input(item) for item in items)
        with self._delivery_lock:
            queues = tuple(self._delivery_queues.get(session_id, ()))
        for queue in queues:
            queue.put_nowait(items)
        context_queue = _DELIVERY_QUEUE.get()
        if context_queue is not None:
            context_queue.put_nowait(items)
        callback = self._on_delivered
        if callback is not None:
            with contextlib.suppress(Exception):
                await callback(session_id, items)
        return steps

    async def __call__(
        self,
        request: object,
        context: object | None = None,
    ) -> tuple[UserInputStep, ...]:
        return await self.pending_inputs(request, context)

    def bind_delivery_queue(
        self,
        session_id: str,
    ) -> asyncio.Queue[tuple[InboxItem, ...]]:
        queue: asyncio.Queue[tuple[InboxItem, ...]] = asyncio.Queue()
        with self._delivery_lock:
            self._delivery_queues.setdefault(session_id, set()).add(queue)
        return queue

    def unbind_delivery_queue(
        self,
        session_id: str,
        queue: asyncio.Queue[tuple[InboxItem, ...]],
    ) -> None:
        with self._delivery_lock:
            queues = self._delivery_queues.get(session_id)
            if queues is None:
                return
            queues.discard(queue)
            if not queues:
                self._delivery_queues.pop(session_id, None)


def _validate_participant_ref(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InboxStoreError(f"inbox item {name} must be non-empty string or null")
    if value != value.strip() or any(character.isspace() for character in value):
        raise InboxStoreError(f"inbox item {name} must not contain whitespace")
    return value


def _valid_owner(value: str) -> bool:
    if value == "shared":
        return True
    if value.startswith("participant:"):
        participant_id = value[len("participant:") :]
        return bool(
            participant_id
            and participant_id == participant_id.strip()
            and not any(character.isspace() for character in participant_id)
        )
    return False


def _parse_dt(value: object, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise InboxStoreError(f"inbox item {name} must be ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise InboxStoreError(f"inbox item {name} is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise InboxStoreError(f"inbox item {name} must be timezone-aware")
    return parsed.astimezone(UTC)


def _parse_optional_dt(value: object, name: str) -> datetime | None:
    if value is None:
        return None
    return _parse_dt(value, name)


__all__ = [
    "InboxConflictError",
    "InboxError",
    "InboxInputSource",
    "InboxItem",
    "InboxNotFoundError",
    "InboxRunContext",
    "InboxRunTracker",
    "InboxStatus",
    "InboxStore",
    "InboxStoreError",
    "bind_current_run_context",
    "bind_delivery_queue",
    "current_run_context",
    "get_current_run_context",
    "inbox_payload",
    "item_to_user_input",
    "reset_current_run_context",
    "reset_delivery_queue",
]
