"""Durable append-only JSONL sink for tool audit events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_harness.psi.contracts.alpha import ToolAuditEvent

DEFAULT_MAX_AUDIT_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_AUDIT_FILES = 5
_FILE_MODE = 0o600
_DIR_MODE = 0o700


class _CompletedAwaitable:
    """Awaitable completion wrapper so a sync write works for sync and async callers."""

    def __await__(self) -> Any:
        if False:  # pragma: no cover - makes this a generator-based awaitable
            yield None
        return None


class JsonlToolAuditSink:
    """Thread-safe append-only JSONL audit sink with bounded rotation.

    Each event is serialized to one compact JSON line and written in a single
    append operation under a lock, followed by ``fsync`` by default. When the
    current file would exceed ``max_bytes`` it is rotated to ``<name>.1`` and
    older generations are shifted/removed up to ``max_files`` backups.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        max_bytes: int = DEFAULT_MAX_AUDIT_BYTES,
        max_files: int = DEFAULT_MAX_AUDIT_FILES,
        fsync: bool = True,
        clock: Callable[[], datetime] | None = None,
        backup_count: int | None = None,
        max_file_bytes: int | None = None,
    ) -> None:
        resolved_path = Path(path).expanduser()
        if str(path).strip() == "":
            raise ValueError("audit log path must be non-empty")
        if resolved_path.exists() and resolved_path.is_dir():
            raise ValueError("audit log path must not be a directory")
        if max_file_bytes is not None:
            max_bytes = max_file_bytes
        if backup_count is not None:
            max_files = backup_count
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
            raise ValueError("max_files must be a positive integer")
        if not isinstance(fsync, bool):
            raise ValueError("fsync must be bool")
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable or None")
        self.path = resolved_path
        self.max_bytes = max_bytes
        self.max_files = max_files
        self.fsync = fsync
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._ensure_parent()
        fd = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            _FILE_MODE,
        )
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, _FILE_MODE)
        finally:
            os.close(fd)

    def __call__(self, event: ToolAuditEvent) -> _CompletedAwaitable:
        self.record(event)
        return _CompletedAwaitable()

    def record(self, event: ToolAuditEvent) -> _CompletedAwaitable:
        """Write one audit event synchronously; returnable object is awaitable."""
        self._write_event(event)
        return _CompletedAwaitable()

    async def arecord(self, event: ToolAuditEvent) -> None:
        await asyncio.to_thread(self._write_event, event)

    async_record = arecord

    async def aclose(self) -> None:
        return None

    def close(self) -> None:
        return None

    def _write_event(self, event: ToolAuditEvent) -> None:
        entry = _event_entry(event, clock=self._clock)
        try:
            raw = json.dumps(
                entry,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("audit event cannot be serialized as JSON") from error
        line = (raw + "\n").encode("utf-8")
        with self._lock:
            self._ensure_parent()
            self._rotate_if_needed(len(line))
            self._append_line(line)

    def _ensure_parent(self) -> None:
        parent = self.path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        if self.path.exists() and self.path.is_dir():
            raise ValueError("audit log path must not be a directory")

    def _rotate_if_needed(self, line_length: int) -> None:
        if not self.path.exists():
            return
        try:
            current_size = self.path.stat().st_size
        except OSError:
            return
        if current_size > 0 and current_size + line_length > self.max_bytes:
            self._rotate()

    def _rotate(self) -> None:
        for index in range(self.max_files, 0, -1):
            source = self.path if index == 1 else self._backup_path(index - 1)
            target = self._backup_path(index)
            if index == self.max_files and target.exists():
                with contextlib.suppress(OSError):
                    target.unlink()
            if source.exists():
                os.replace(source, target)
        self._fsync_parent()

    def _backup_path(self, index: int) -> Path:
        return self.path.with_name(f"{self.path.name}.{index}")

    def _append_line(self, line: bytes) -> None:
        fd = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            _FILE_MODE,
        )
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, _FILE_MODE)
            written = 0
            while written < len(line):
                count = os.write(fd, line[written:])
                if count <= 0:
                    raise OSError("short write to audit log")
                written += count
            if self.fsync:
                os.fsync(fd)
        finally:
            os.close(fd)

    def _fsync_parent(self) -> None:
        parent = self.path.parent
        if not parent:
            return
        try:
            fd = os.open(parent, os.O_RDONLY)
        except OSError:
            return
        try:
            if self.fsync:
                os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


def _enum_value(value: object) -> object:
    raw = getattr(value, "value", None)
    return raw if raw is not None else value


def _iso_utc(value: object, name: str) -> str:
    if not isinstance(value, datetime):
        raise ValueError(f"audit event {name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"audit event {name} must be timezone-aware")
    return value.astimezone(UTC).isoformat()


def _event_entry(
    event: ToolAuditEvent,
    *,
    clock: Callable[[], datetime],
) -> dict[str, object]:
    required = ("call_id", "tool", "actor", "decision", "at")
    missing = [name for name in required if not hasattr(event, name)]
    if missing:
        raise TypeError(f"audit event missing fields: {missing}")
    recorded = clock()
    if not isinstance(recorded, datetime) or recorded.tzinfo is None:
        recorded = datetime.now(UTC)
    at_iso = _iso_utc(event.at, "at")
    recorded_iso = recorded.astimezone(UTC).isoformat()
    input_redacted = getattr(event, "input_redacted", None)
    if input_redacted is not None and not isinstance(input_redacted, str):
        raise ValueError("audit event input_redacted must be a string or None")
    status = getattr(event, "status", None)
    error_code = getattr(event, "error_code", None)
    if error_code is not None and not isinstance(error_code, str):
        raise ValueError("audit event error_code must be a string or None")
    return {
        "at": at_iso,
        "timestamp": at_iso,
        "recorded_at": recorded_iso,
        "call_id": str(event.call_id),
        "tool": str(event.tool),
        "actor": str(_enum_value(event.actor)),
        "decision": str(_enum_value(event.decision)),
        "reason": str(getattr(event, "reason", "") or ""),
        "input_hash": str(getattr(event, "input_hash", "") or ""),
        "input_redacted": input_redacted,
        "status": None if status is None else str(_enum_value(status)),
        "error_code": error_code,
        "output_hash": getattr(event, "output_hash", None),
        "grant_id": getattr(event, "grant_id", None),
        "grant_used": bool(getattr(event, "grant_used", False)),
        "auto_approved_by": getattr(event, "auto_approved_by", None),
    }


__all__ = [
    "DEFAULT_MAX_AUDIT_BYTES",
    "DEFAULT_MAX_AUDIT_FILES",
    "JsonlToolAuditSink",
]
