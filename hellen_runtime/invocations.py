"""Durable agent.invoke queue and sequential scheduler (ADR-0011)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import uuid
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from hellen_harness.psi.contracts.alpha import (
    Participant,
    ParticipantDisabledError,
    ParticipantInvocation,
    ParticipantKind,
    ParticipantNotAgentError,
    ParticipantNotFoundError,
    SessionId,
    SessionNotFoundError,
    Turn,
    TurnAuthor,
    UnknownSessionError,
)
from hellen_harness.psi.core import AgentRuntime

from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.inbox import InboxRunContext, InboxRunTracker, current_run_context

try:  # POSIX advisory file lock for cross-process queue mutations.
    import fcntl
except ImportError:  # pragma: no cover - documented non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

_FILE_MODE = 0o600
_DIR_MODE = 0o700
DEFAULT_MAX_INVOCATION_HOPS = 4
_SCHEDULER_POLL_S = 0.05


class InvocationStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class InvocationRecord:
    invocation_id: str
    session_id: str
    target_participant_id: str
    from_participant_id: str | None
    message: str
    status: InvocationStatus = InvocationStatus.QUEUED
    hop: int = 1
    chain: tuple[str, ...] = ()
    parent_invocation_id: str | None = None
    root_invocation_id: str | None = None
    call_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    error_code: str | None = None
    user_turn_id: str | None = None
    agent_turn_id: str | None = None
    exchange_id: str | None = None
    response_text: str | None = None
    attempts: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "invocation_id": self.invocation_id,
            "session_id": self.session_id,
            "target_participant_id": self.target_participant_id,
            "from_participant_id": self.from_participant_id,
            "message": self.message,
            "status": self.status.value,
            "hop": self.hop,
            "chain": list(self.chain),
            "parent_invocation_id": self.parent_invocation_id,
            "root_invocation_id": self.root_invocation_id,
            "call_id": self.call_id,
            "metadata": self.metadata,
            "error": self.error,
            "error_code": self.error_code,
            "user_turn_id": self.user_turn_id,
            "agent_turn_id": self.agent_turn_id,
            "exchange_id": self.exchange_id,
            "response_text": self.response_text,
            "attempts": self.attempts,
            "created_at": self.created_at.astimezone(UTC).isoformat(),
            "updated_at": self.updated_at.astimezone(UTC).isoformat(),
            "started_at": (
                self.started_at.astimezone(UTC).isoformat() if self.started_at is not None else None
            ),
            "completed_at": (
                self.completed_at.astimezone(UTC).isoformat()
                if self.completed_at is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InvocationRecord:
        def req_str(name: str) -> str:
            value = raw.get(name)
            if not isinstance(value, str) or not value.strip():
                raise InvocationStoreError(f"invocation {name} must be non-empty string")
            return value

        def opt_str(name: str) -> str | None:
            value = raw.get(name)
            if value is None:
                return None
            if not isinstance(value, str):
                raise InvocationStoreError(f"invocation {name} must be string or null")
            return value

        try:
            status = InvocationStatus(str(raw.get("status", InvocationStatus.QUEUED.value)))
        except ValueError as error:
            raise InvocationStoreError(
                f"invalid invocation status: {raw.get('status')!r}"
            ) from error
        chain_raw = raw.get("chain", [])
        if not isinstance(chain_raw, list) or any(not isinstance(item, str) for item in chain_raw):
            raise InvocationStoreError("invocation chain must be a list of strings")
        metadata_raw = raw.get("metadata", {})
        if not isinstance(metadata_raw, Mapping):
            raise InvocationStoreError("invocation metadata must be an object")
        hop_raw = raw.get("hop", 1)
        attempts_raw = raw.get("attempts", 0)
        if isinstance(hop_raw, bool) or not isinstance(hop_raw, int) or hop_raw < 0:
            raise InvocationStoreError("invocation hop must be a non-negative integer")
        if isinstance(attempts_raw, bool) or not isinstance(attempts_raw, int) or attempts_raw < 0:
            raise InvocationStoreError("invocation attempts must be a non-negative integer")
        return cls(
            invocation_id=req_str("invocation_id"),
            session_id=req_str("session_id"),
            target_participant_id=req_str("target_participant_id"),
            from_participant_id=opt_str("from_participant_id"),
            message=req_str("message"),
            status=status,
            hop=hop_raw,
            chain=tuple(chain_raw),
            parent_invocation_id=opt_str("parent_invocation_id"),
            root_invocation_id=opt_str("root_invocation_id"),
            call_id=opt_str("call_id"),
            metadata=_safe_metadata(metadata_raw),
            error=opt_str("error"),
            error_code=opt_str("error_code"),
            user_turn_id=opt_str("user_turn_id"),
            agent_turn_id=opt_str("agent_turn_id"),
            exchange_id=opt_str("exchange_id"),
            response_text=opt_str("response_text"),
            attempts=attempts_raw,
            created_at=_parse_dt(raw.get("created_at"), "created_at"),
            updated_at=_parse_dt(raw.get("updated_at"), "updated_at"),
            started_at=_parse_optional_dt(raw.get("started_at"), "started_at"),
            completed_at=_parse_optional_dt(raw.get("completed_at"), "completed_at"),
        )


class InvocationStoreError(RuntimeError):
    """Corrupt or invalid durable invocation storage."""


class InvocationStore:
    """Durable atomic JSON invocation queue."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        clock: Any | None = None,
    ) -> None:
        root = Path(data_dir).expanduser()
        self.path = root if root.suffix == ".json" else root / "participant_invocations.json"
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._items: list[InvocationRecord] = []
        parent = self.path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        if self.path.exists() and self.path.is_dir():
            raise InvocationStoreError("invocation storage path must not be a directory")
        with self._file_guard(reload=False):
            if not self.path.exists():
                self._save_locked([])
            self._items = self._load_locked()

    @contextmanager
    def _file_guard(self, *, reload: bool = True) -> Any:
        self._lock.acquire()
        lock_fd: int | None = None
        try:
            parent = self.path.parent
            if parent and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
            if fcntl is not None:
                lock_fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, _FILE_MODE)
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

    def _load_locked(self) -> list[InvocationRecord]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise InvocationStoreError("cannot read invocation storage") from error
        if isinstance(raw, Mapping) and isinstance(raw.get("items"), list):
            entries = raw["items"]
        elif isinstance(raw, list):
            entries = raw
        else:
            raise InvocationStoreError("invocation storage must contain items")
        records: list[InvocationRecord] = []
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise InvocationStoreError("invocation entries must be objects")
            record = InvocationRecord.from_dict(entry)
            if record.invocation_id in seen:
                raise InvocationStoreError("duplicate invocation_id in storage")
            seen.add(record.invocation_id)
            records.append(record)
        return records

    def _save_locked(self, records: Sequence[InvocationRecord]) -> None:
        payload = {"version": 1, "items": [item.to_dict() for item in records]}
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
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise

    def enqueue(self, record: InvocationRecord) -> InvocationRecord:
        with self._file_guard():
            if any(item.invocation_id == record.invocation_id for item in self._items):
                raise InvocationStoreError(f"duplicate invocation_id {record.invocation_id!r}")
            self._items = [*self._items, record]
            self._save_locked(self._items)
            return record

    def get(self, invocation_id: str) -> InvocationRecord | None:
        with self._file_guard():
            for item in self._items:
                if item.invocation_id == invocation_id:
                    return item
        return None

    def list(
        self,
        *,
        session_id: str | None = None,
        status: InvocationStatus | str | None = None,
    ) -> tuple[InvocationRecord, ...]:
        parsed: InvocationStatus | None = None
        if status is not None:
            try:
                parsed = (
                    status
                    if isinstance(status, InvocationStatus)
                    else InvocationStatus(str(status))
                )
            except ValueError as error:
                raise ValueError("status must be queued|running|completed|failed") from error
        with self._file_guard():
            return tuple(
                item
                for item in self._items
                if (session_id is None or item.session_id == session_id)
                and (parsed is None or item.status is parsed)
            )

    def recover_running(self) -> tuple[InvocationRecord, ...]:
        with self._file_guard():
            now = self._clock()
            updated: list[InvocationRecord] = []
            changed: list[InvocationRecord] = []
            for item in self._items:
                if item.status is InvocationStatus.RUNNING:
                    recovered = replace(
                        item,
                        status=InvocationStatus.QUEUED,
                        updated_at=now,
                        started_at=None,
                    )
                    updated.append(recovered)
                    changed.append(recovered)
                else:
                    updated.append(item)
            if changed:
                self._items = updated
                self._save_locked(updated)
            return tuple(changed)

    def mark_running(self, invocation_id: str) -> InvocationRecord | None:
        with self._file_guard():
            now = self._clock()
            updated: list[InvocationRecord] = []
            found: InvocationRecord | None = None
            for item in self._items:
                if item.invocation_id == invocation_id and item.status is InvocationStatus.QUEUED:
                    found = replace(
                        item,
                        status=InvocationStatus.RUNNING,
                        updated_at=now,
                        started_at=now,
                        attempts=item.attempts + 1,
                        exchange_id=item.exchange_id or item.invocation_id,
                        error=None,
                        error_code=None,
                    )
                    updated.append(found)
                else:
                    updated.append(item)
            if found is not None:
                self._items = updated
                self._save_locked(updated)
            return found

    def mark_completed(
        self,
        invocation_id: str,
        *,
        user_turn_id: str,
        agent_turn_id: str,
        exchange_id: str | None,
        response_text: str,
    ) -> InvocationRecord | None:
        with self._file_guard():
            now = self._clock()
            updated: list[InvocationRecord] = []
            found: InvocationRecord | None = None
            for item in self._items:
                if item.invocation_id == invocation_id and item.status is InvocationStatus.RUNNING:
                    found = replace(
                        item,
                        status=InvocationStatus.COMPLETED,
                        updated_at=now,
                        completed_at=now,
                        user_turn_id=user_turn_id,
                        agent_turn_id=agent_turn_id,
                        exchange_id=exchange_id,
                        response_text=response_text,
                        error=None,
                        error_code=None,
                    )
                    updated.append(found)
                else:
                    updated.append(item)
            if found is not None:
                self._items = updated
                self._save_locked(updated)
            return found

    def mark_failed(
        self,
        invocation_id: str,
        *,
        error: str,
        error_code: str,
    ) -> InvocationRecord | None:
        with self._file_guard():
            now = self._clock()
            updated: list[InvocationRecord] = []
            found: InvocationRecord | None = None
            for item in self._items:
                if item.invocation_id == invocation_id and item.status is InvocationStatus.RUNNING:
                    found = replace(
                        item,
                        status=InvocationStatus.FAILED,
                        updated_at=now,
                        completed_at=now,
                        error=error,
                        error_code=error_code,
                    )
                    updated.append(found)
                else:
                    updated.append(item)
            if found is not None:
                self._items = updated
                self._save_locked(updated)
            return found


def invocation_payload(record: InvocationRecord) -> dict[str, object]:
    payload = record.to_dict()
    payload.update(
        {
            "id": record.invocation_id,
            "participant_id": record.target_participant_id,
            "queued": record.status is InvocationStatus.QUEUED,
            "ok": record.status is InvocationStatus.COMPLETED,
        }
    )
    return payload


_SENSITIVE_INVOCATION_PARTS = (
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
)


def _json_safe(value: object, *, depth: int = 0) -> object:
    if depth > 8:
        return "<truncated>"
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            key_text = str(key)
            lowered = key_text.lower()
            if lowered == "key" or any(part in lowered for part in _SENSITIVE_INVOCATION_PARTS):
                result[key_text] = "<redacted>"
            else:
                result[key_text] = _json_safe(item, depth=depth + 1)
        return result
    if isinstance(value, list | tuple):
        return [_json_safe(item, depth=depth + 1) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return "<redacted>"


class ParticipantInvocationService:
    """Runtime ParticipantInvoker + parallel participant-lane scheduler."""

    def __init__(
        self,
        store: InvocationStore,
        *,
        tracker: InboxRunTracker,
        events: RuntimeEventBus,
        max_hops: int | None = DEFAULT_MAX_INVOCATION_HOPS,
        clock: Any | None = None,
    ) -> None:
        self._store = store
        self._tracker = tracker
        self._events = events
        self._max_hops = max_hops if max_hops is not None else DEFAULT_MAX_INVOCATION_HOPS
        self._clock = clock or (lambda: datetime.now(UTC))
        self._agent: AgentRuntime | None = None
        self._task: asyncio.Task[None] | None = None
        self._tasks: dict[asyncio.Task[None], tuple[str, str, str]] = {}
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing = False

    @property
    def store(self) -> InvocationStore:
        return self._store

    def attach(self, agent: AgentRuntime) -> None:
        self._agent = agent

    def detach(self) -> None:
        self._agent = None

    async def start(self) -> None:
        self._closing = False
        self._store.recover_running()
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="participant-invocation-scheduler")

    async def stop(self) -> None:
        self._closing = True
        if self._wake is not None:
            self._wake.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        active = tuple(self._tasks.items())
        for active_task, _ in active:
            if not active_task.done():
                active_task.cancel()
        if active:
            await asyncio.gather(
                *(active_task for active_task, _ in active),
                return_exceptions=True,
            )
        for active_task, (session_id, run_id, invocation_id) in active:
            self._tasks.pop(active_task, None)
            self._tracker.end(session_id, run_id)
            with contextlib.suppress(Exception):
                failed = self._store.mark_failed(
                    invocation_id,
                    error="invocation cancelled during shutdown",
                    error_code="invocation_cancelled",
                )
                if failed is not None:
                    await self._emit(
                        "session.participant.invocation.failed",
                        invocation_payload(failed),
                    )
        self._tasks.clear()

    async def list_invocations(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, object]:
        items = [
            invocation_payload(record)
            for record in self._store.list(session_id=session_id, status=status)
        ]
        result: dict[str, object] = {"invocations": items, "items": items}
        if session_id is not None:
            result["session_id"] = session_id
        return result

    async def get_invocation(self, invocation_id: str) -> dict[str, object] | None:
        record = self._store.get(invocation_id)
        return None if record is None else invocation_payload(record)

    async def invoke(self, invocation: ParticipantInvocation) -> dict[str, object]:
        """Validate + durably queue immediately; never starts a send inline."""
        agent = self._agent
        if agent is None:
            return self._reject(
                invocation,
                "invoker_unavailable",
                "participant invoker is unavailable",
            )
        if invocation.session_id is None:
            return self._reject(invocation, "session_required", "invocation session_id is required")
        session_id = str(invocation.session_id)
        try:
            await agent.sessions.session(SessionId(session_id))
        except (SessionNotFoundError, UnknownSessionError) as error:
            return self._reject(invocation, "session_not_found", str(error))
        context = current_run_context.get()
        if context is not None and context.session_id not in {None, session_id}:
            context = None
        from_id = invocation.from_participant_id or (
            context.participant_id if context is not None else None
        )
        target_id = invocation.target_participant_id
        target = await agent.get_participant(SessionId(session_id), target_id)
        if target is None:
            return self._reject(
                invocation,
                "participant_not_found",
                f"participant {target_id!r} not found",
                from_id=from_id,
            )
        target_error = _participant_validation_error(target)
        if target_error is not None:
            code, message = target_error
            return self._reject(invocation, code, message, from_id=from_id)
        if from_id is not None:
            from_participant = await agent.get_participant(SessionId(session_id), from_id)
            if from_participant is None:
                return self._reject(
                    invocation,
                    "from_participant_not_found",
                    f"from participant {from_id!r} not found",
                    from_id=from_id,
                )
            from_error = _participant_validation_error(from_participant)
            if from_error is not None:
                code, message = from_error
                return self._reject(
                    invocation,
                    f"from_{code}",
                    message,
                    from_id=from_id,
                )
        chain = list(context.chain if context is not None else ())
        if from_id is not None and from_id not in chain:
            chain.append(from_id)
        if (from_id is not None and target_id == from_id) or target_id in chain:
            return self._reject(
                invocation,
                "invocation_loop",
                f"participant invocation loop detected for {target_id!r}",
                from_id=from_id,
            )
        hop = (context.hop if context is not None else 0) + 1
        if hop > self._max_hops:
            return self._reject(
                invocation,
                "invocation_max_hops",
                f"participant invocation hop {hop} exceeds max_hops {self._max_hops}",
                from_id=from_id,
            )
        chain.append(target_id)
        invocation_id = f"inv-{uuid.uuid4().hex}"
        parent_id = context.invocation_id if context is not None else None
        root_id = (
            context.root_invocation_id
            if context is not None and context.root_invocation_id is not None
            else (parent_id if parent_id is not None else invocation_id)
        )
        now = self._clock()
        record = InvocationRecord(
            invocation_id=invocation_id,
            session_id=session_id,
            target_participant_id=target_id,
            from_participant_id=from_id,
            message=invocation.message or invocation.text or "",
            hop=hop,
            chain=tuple(chain),
            parent_invocation_id=parent_id,
            root_invocation_id=root_id,
            call_id=invocation.call_id,
            exchange_id=invocation_id,
            metadata=_safe_metadata(invocation.metadata),
            created_at=now,
            updated_at=now,
        )
        self._store.enqueue(record)
        await self._events.publish(
            "session.participant.invocation.queued",
            {**invocation_payload(record), "type": "session.participant.invocation.queued"},
        )
        self._notify()
        return {**invocation_payload(record), "ok": True, "queued": True, "status": "queued"}

    def _reject(
        self,
        invocation: ParticipantInvocation,
        code: str,
        message: str,
        *,
        from_id: str | None = None,
    ) -> dict[str, object]:
        return {
            "ok": False,
            "queued": False,
            "status": "rejected",
            "error": message,
            "error_code": code,
            "session_id": (None if invocation.session_id is None else str(invocation.session_id)),
            "target_participant_id": invocation.target_participant_id,
            "from_participant_id": from_id or invocation.from_participant_id,
        }

    def _notify(self) -> None:
        wake = self._wake
        if wake is None:
            return
        loop = self._loop
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if loop is not None and current is not loop and loop.is_running():
            loop.call_soon_threadsafe(wake.set)
        else:
            wake.set()

    async def _run(self) -> None:
        try:
            while not self._closing:
                try:
                    worked = await self._run_next()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(_SCHEDULER_POLL_S)
                    continue
                if worked:
                    continue
                wake = self._wake
                if wake is None:
                    await asyncio.sleep(_SCHEDULER_POLL_S)
                    continue
                with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
                    await asyncio.wait_for(wake.wait(), timeout=_SCHEDULER_POLL_S)
                wake.clear()
        except asyncio.CancelledError:
            pass

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.pop(task, None)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            task.exception()
        self._notify()

    async def _run_next(self) -> bool:
        agent = self._agent
        if agent is None:
            return False
        scheduled = False
        for queued in self._store.list(status=InvocationStatus.QUEUED):
            run_id = self._tracker.try_begin(
                queued.session_id,
                queued.target_participant_id,
                invocation_id=queued.invocation_id,
                hop=queued.hop,
                chain=queued.chain,
                parent_invocation_id=queued.parent_invocation_id,
                root_invocation_id=queued.root_invocation_id,
            )
            if run_id is None:
                continue
            marked = self._store.mark_running(queued.invocation_id)
            if marked is None:
                self._tracker.end(queued.session_id, run_id)
                continue
            try:
                task = asyncio.create_task(
                    self._run_invocation(agent, marked, run_id),
                    name=f"participant-invocation-{marked.invocation_id}",
                )
            except Exception:
                await self._fail(
                    marked.invocation_id,
                    "cannot start invocation task",
                    "invocation_failed",
                )
                self._tracker.end(marked.session_id, run_id)
                continue
            self._tasks[task] = (
                marked.session_id,
                run_id,
                marked.invocation_id,
            )
            task.add_done_callback(self._on_task_done)
            scheduled = True
        return scheduled

    async def _run_invocation(
        self,
        agent: AgentRuntime,
        marked: InvocationRecord,
        run_id: str,
    ) -> None:
        task_context = InboxRunContext(
            run_id=run_id,
            participant_id=marked.target_participant_id,
            invocation_id=marked.invocation_id,
            hop=marked.hop,
            chain=marked.chain,
            parent_invocation_id=marked.parent_invocation_id,
            root_invocation_id=marked.root_invocation_id,
            session_id=marked.session_id,
        )
        context_token = current_run_context.bind(task_context)
        try:
            await self._emit(
                "session.participant.invocation.started",
                invocation_payload(marked),
            )
            exchange_key = marked.exchange_id or marked.invocation_id
            existing_user, existing_agent = await self._exchange_existing(
                agent,
                marked.session_id,
                exchange_key,
            )
            if existing_agent is not None:
                completed = self._store.mark_completed(
                    marked.invocation_id,
                    user_turn_id=(str(existing_user.id) if existing_user is not None else ""),
                    agent_turn_id=str(existing_agent.id),
                    exchange_id=exchange_key,
                    response_text=existing_agent.text,
                )
                if completed is not None:
                    await self._emit(
                        "session.participant.invocation.completed",
                        invocation_payload(completed),
                    )
                return
            if existing_user is not None:
                await self._fail(
                    marked.invocation_id,
                    "invocation exchange exists with user turn but no agent turn",
                    "invocation_partial_exchange",
                )
                return
            result = await agent.send(
                SessionId(marked.session_id),
                marked.message,
                participant_id=marked.target_participant_id,
                exchange_id=exchange_key,
            )
            completed = self._store.mark_completed(
                marked.invocation_id,
                user_turn_id=str(result.user_turn.id),
                agent_turn_id=str(result.agent_turn.id),
                exchange_id=exchange_key,
                response_text=result.agent_turn.text,
            )
            if completed is not None:
                await self._emit(
                    "session.participant.invocation.completed",
                    invocation_payload(completed),
                )
        except asyncio.CancelledError:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._fail(
                    marked.invocation_id,
                    "invocation cancelled during shutdown",
                    "invocation_cancelled",
                )
            raise
        except ParticipantDisabledError as error:
            await self._fail(marked.invocation_id, str(error), "participant_disabled")
        except ParticipantNotAgentError as error:
            await self._fail(marked.invocation_id, str(error), "participant_not_agent")
        except ParticipantNotFoundError as error:
            await self._fail(marked.invocation_id, str(error), "participant_not_found")
        except SessionNotFoundError as error:
            await self._fail(marked.invocation_id, str(error), "session_not_found")
        except Exception as error:
            code = getattr(error, "code", None)
            await self._fail(
                marked.invocation_id,
                str(error),
                str(code) if isinstance(code, str) and code else "invocation_failed",
            )
        finally:
            current_run_context.reset(context_token)
            self._tracker.end(marked.session_id, run_id)
            self._notify()

    @staticmethod
    async def _exchange_existing(
        agent: AgentRuntime,
        session_id: str,
        exchange_id: str,
    ) -> tuple[Turn | None, Turn | None]:
        try:
            turns = await agent.history(SessionId(session_id))
        except (SessionNotFoundError, UnknownSessionError):
            return None, None
        matching = [turn for turn in turns if getattr(turn, "exchange_id", None) == exchange_id]
        user_turn = next(
            (turn for turn in matching if turn.author is TurnAuthor.USER),
            None,
        )
        agent_turn = next(
            (turn for turn in matching if turn.author is TurnAuthor.AGENT),
            None,
        )
        return user_turn, agent_turn

    async def _fail(self, invocation_id: str, error: str, error_code: str) -> None:
        failed = self._store.mark_failed(
            invocation_id,
            error=error,
            error_code=error_code,
        )
        if failed is not None:
            await self._emit(
                "session.participant.invocation.failed",
                invocation_payload(failed),
            )

    async def _emit(self, event_type: str, payload: Mapping[str, object]) -> None:
        await self._events.publish(event_type, {**payload, "type": event_type})


def _participant_validation_error(participant: Participant) -> tuple[str, str] | None:
    if participant.kind is not ParticipantKind.AGENT:
        return (
            "participant_not_agent",
            f"participant {participant.participant_id!r} is not an agent",
        )
    if not participant.is_active:
        return (
            "participant_disabled",
            f"participant {participant.participant_id!r} is disabled",
        )
    return None


def _safe_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    safe = _json_safe(dict(metadata))
    assert isinstance(safe, dict)
    return safe


def _parse_dt(value: object, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise InvocationStoreError(f"invocation {name} must be ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise InvocationStoreError(f"invocation {name} is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise InvocationStoreError(f"invocation {name} must be timezone-aware")
    return parsed.astimezone(UTC)


def _parse_optional_dt(value: object, name: str) -> datetime | None:
    if value is None:
        return None
    return _parse_dt(value, name)


ParticipantInvoker = ParticipantInvocationService
ParticipantInvocationStore = InvocationStore

__all__ = [
    "DEFAULT_MAX_INVOCATION_HOPS",
    "InvocationRecord",
    "InvocationStatus",
    "InvocationStore",
    "InvocationStoreError",
    "ParticipantInvocationService",
    "ParticipantInvocationStore",
    "ParticipantInvoker",
    "invocation_payload",
]
