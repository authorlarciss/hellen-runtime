"""Durable per-session inbox for ADR-0011 safe-point user input delivery."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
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

_FILE_MODE = 0o600
_DIR_MODE = 0o700


class InboxStatus(StrEnum):
    QUEUED = "queued"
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


class InboxStore:
    """Thread-safe atomic JSON inbox store scoped by owner session."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        root = Path(data_dir).expanduser()
        self.path = root if root.suffix == ".json" else root / "inbox.json"
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._items: list[InboxItem] = []
        self._ensure_file()
        self._items = self._load_locked()

    def _ensure_file(self) -> None:
        parent = self.path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        if self.path.exists() and self.path.is_dir():
            raise InboxStoreError("inbox storage path must not be a directory")
        if not self.path.exists():
            self._save_locked([])

    def _load_locked(self) -> list[InboxItem]:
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
                raise InboxError("inbox status must be queued|delivered|cancelled") from error
        with self._lock:
            result = [
                item
                for item in self._items
                if item.session_id == sid
                and (parsed_status is None or item.status is parsed_status)
            ]
        return tuple(result)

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
        with self._lock:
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
                created_at=now,
                updated_at=now,
            )
            updated = [*self._items, item]
            self._save_locked(updated)
            self._items = updated
            return item

    def get(self, session_id: str, message_id: str) -> InboxItem:
        sid = self._validate_session(session_id)
        with self._lock:
            for item in self._items:
                if item.session_id == sid and item.message_id == message_id:
                    return item
        raise InboxNotFoundError(f"inbox item {message_id!r} not found")

    def cancel(self, session_id: str, message_id: str) -> InboxItem:
        sid = self._validate_session(session_id)
        with self._lock:
            updated: list[InboxItem] = []
            found: InboxItem | None = None
            for item in self._items:
                if item.session_id == sid and item.message_id == message_id:
                    if item.status is InboxStatus.DELIVERED:
                        raise InboxConflictError("inbox item already delivered")
                    if item.status is InboxStatus.CANCELLED:
                        found = item
                        updated.append(item)
                        continue
                    now = self._clock()
                    found = replace(
                        item,
                        status=InboxStatus.CANCELLED,
                        updated_at=now,
                        cancelled_at=now,
                    )
                    updated.append(found)
                else:
                    updated.append(item)
            if found is None:
                raise InboxNotFoundError(f"inbox item {message_id!r} not found")
            if found.status is InboxStatus.CANCELLED and found.cancelled_at is not None:
                self._save_locked(updated)
                self._items = updated
            return found

    def claim_queued(self, session_id: str) -> tuple[InboxItem, ...]:
        """Atomically mark all currently queued items for session delivered."""
        sid = self._validate_session(session_id)
        with self._lock:
            queued = [
                item
                for item in self._items
                if item.session_id == sid and item.status is InboxStatus.QUEUED
            ]
            if not queued:
                return ()
            now = self._clock()
            claimed_ids = {item.message_id for item in queued}
            updated: list[InboxItem] = []
            claimed: list[InboxItem] = []
            for item in self._items:
                if item.session_id == sid and item.message_id in claimed_ids:
                    delivered = replace(
                        item,
                        status=InboxStatus.DELIVERED,
                        updated_at=now,
                        delivered_at=now,
                    )
                    updated.append(delivered)
                    claimed.append(delivered)
                else:
                    updated.append(item)
            self._save_locked(updated)
            self._items = updated
            return tuple(claimed)

    def queued(self, session_id: str) -> tuple[InboxItem, ...]:
        return self.list(session_id, status=InboxStatus.QUEUED)


_DELIVERY_QUEUE: ContextVar[asyncio.Queue[tuple[InboxItem, ...]] | None] = ContextVar(
    "hellen_inbox_delivery_queue",
    default=None,
)


def bind_delivery_queue(
    queue: asyncio.Queue[tuple[InboxItem, ...]],
) -> Any:
    return _DELIVERY_QUEUE.set(queue)


def reset_delivery_queue(token: Any) -> None:
    _DELIVERY_QUEUE.reset(token)


class InboxInputSource:
    """ToolLoop input_source provider delivering queued items at safe points."""

    def __init__(
        self,
        store: InboxStore,
        *,
        on_delivered: Callable[[str, tuple[InboxItem, ...]], Awaitable[None]] | None = None,
    ) -> None:
        self._store = store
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
        items = self._store.claim_queued(session_id)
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
    "InboxStatus",
    "InboxStore",
    "InboxStoreError",
    "bind_delivery_queue",
    "inbox_payload",
    "item_to_user_input",
    "reset_delivery_queue",
]
