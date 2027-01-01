"""Runtime HTTP service over harness JobManager for shell jobs."""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping, Sequence
from typing import Any

from hellen_harness.psi.contracts.alpha import DynOwner
from hellen_harness.psi.contracts.beta import (
    MAX_STDIN_BYTES,
    JobManager,
    ShellJobStatus,
    validate_sandbox_stdin,
)

SHELL_JOB_STATUSES = tuple(item.value for item in ShellJobStatus)
MAX_SHELL_JOB_INPUT_BYTES = MAX_STDIN_BYTES
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_.:-]+")


class ShellJobApiError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


def shell_jobs_api_metadata(*, enabled: bool) -> dict[str, object]:
    """Safe metadata for shell jobs HTTP API."""
    return {
        "enabled": enabled,
        "base_path": "/api/v1/sessions/{session_id}/shell-jobs",
        "endpoints": {
            "list": "GET /api/v1/sessions/{session_id}/shell-jobs?status=&owner=&participant_id=",
            "get": "GET /api/v1/sessions/{session_id}/shell-jobs/{job_id}",
            "output": (
                "GET /api/v1/sessions/{session_id}/shell-jobs/{job_id}/output?offset=&limit="
            ),
            "kill": "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/kill",
            "input": "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/input",
            "resize": "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/resize",
            "termios": "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/termios",
        },
        "scopes": {
            "read": "sessions.read",
            "kill": "sessions.write",
            "input": "sessions.write",
            "resize": "sessions.write",
            "termios": "sessions.write",
        },
        "owner_default": "shared",
        "owner_queries": ["owner", "participant_id"],
        "payload_fields": [
            "id",
            "job_id",
            "session_id",
            "owner",
            "status",
            "command",
            "cwd",
            "exit_code",
            "has_stdin",
            "stdin_open",
            "pty",
            "pty_rows",
            "pty_cols",
            "pty_raw",
            "pty_backend",
            "timed_out",
            "truncated",
            "error",
            "error_code",
            "timeout_s",
            "max_output_bytes",
            "created_at",
            "started_at",
            "finished_at",
        ],
    }


class ShellJobService:
    """Owner/session isolated shell jobs facade with bounded output."""

    def __init__(self, manager: JobManager) -> None:
        self._manager = manager

    @staticmethod
    def parse_owner(query: Mapping[str, Sequence[str]]) -> DynOwner:
        owner_values = query.get("owner") or []
        participant_values = query.get("participant_id") or []
        owner_raw = owner_values[0] if owner_values else None
        participant_raw = participant_values[0] if participant_values else None
        if owner_raw is not None and not isinstance(owner_raw, str):
            raise ShellJobApiError("owner must be shared or participant:<id>")
        if participant_raw is not None and not isinstance(participant_raw, str):
            raise ShellJobApiError("participant_id must be a non-empty id")
        if owner_raw is not None:
            owner_raw = owner_raw.strip()
            if not owner_raw:
                raise ShellJobApiError("owner must be shared or participant:<id>")
        if participant_raw is not None:
            participant_raw = participant_raw.strip()
            if not participant_raw or any(ch.isspace() for ch in participant_raw):
                raise ShellJobApiError("participant_id must be a non-empty id")
        if owner_raw is not None and participant_raw is not None:
            expected = f"participant:{participant_raw}"
            if owner_raw != expected:
                raise ShellJobApiError("owner and participant_id differ")
        if participant_raw is not None:
            try:
                return DynOwner.participant(participant_raw)
            except ValueError as error:
                raise ShellJobApiError(str(error)) from error
        if owner_raw is None:
            return DynOwner.SHARED
        try:
            return DynOwner(owner_raw)
        except ValueError as error:
            raise ShellJobApiError(str(error)) from error

    def list(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        status: str | None = None,
    ) -> dict[str, object]:
        owner = self.parse_owner(query)
        status_filter = self._parse_status(status)
        jobs = self._manager.list(
            session_id,
            owner,
            status_filter=status_filter,
        )
        payloads = [_safe_job_payload(job, session_id=session_id, owner=owner) for job in jobs]
        return {
            "session_id": session_id,
            "owner": str(owner),
            "jobs": payloads,
            "count": len(payloads),
        }

    def get(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
    ) -> dict[str, object]:
        owner = self.parse_owner(query)
        key = _validate_job_id(job_id)
        job = self._manager.get(session_id, owner, key)
        if job is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return _safe_job_payload(job, session_id=session_id, owner=owner)

    def output(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        offset_raw: str | None,
        limit_raw: str | None,
    ) -> dict[str, object]:
        owner = self.parse_owner(query)
        key = _validate_job_id(job_id)
        job = self._manager.get(session_id, owner, key)
        if job is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        offset = _parse_offset(offset_raw)
        limit = _parse_limit(limit_raw)
        stdout_full = _text_field(job, "stdout")
        stderr_full = _text_field(job, "stderr")
        end = None if limit is None else offset + limit
        stdout = stdout_full[offset:end]
        stderr = stderr_full[offset:end]
        truncated = bool(_field(job, "truncated", False)) or (
            end is not None and (len(stdout_full) > end or len(stderr_full) > end)
        )
        payload = _safe_job_payload(job, session_id=session_id, owner=owner)
        payload.update(
            {
                "stdout": stdout,
                "stderr": stderr,
                "offset": offset,
                "limit": limit,
                "truncated": truncated,
            }
        )
        return payload

    async def input(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        owner = self.parse_owner(query)
        key = _validate_job_id(job_id)
        body = payload if payload is not None else {}
        if not isinstance(body, Mapping):
            raise ShellJobApiError("request body must be a JSON object")
        unknown = set(body) - {"data", "eof"}
        if unknown:
            raise ShellJobApiError(f"unknown shell job input fields: {sorted(unknown)}")
        if "data" not in body and "eof" not in body:
            raise ShellJobApiError("data or eof is required")
        data_value = ""
        if "data" in body:
            raw_data = body["data"]
            if not isinstance(raw_data, str):
                raise ShellJobApiError("data must be a UTF-8 string")
            try:
                validated = validate_sandbox_stdin(raw_data)
            except ValueError as error:
                raise ShellJobApiError(str(error)) from error
            data_value = validated if validated is not None else ""
        raw_eof = body.get("eof", False)
        if not isinstance(raw_eof, bool):
            raise ShellJobApiError("eof must be a boolean")
        eof = raw_eof
        current = self._manager.get(session_id, owner, key)
        if current is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        status = _status_value(_field(current, "status", "running"))
        if status != ShellJobStatus.RUNNING.value:
            raise ShellJobApiError(
                f"shell job {key!r} is not running (status={status})",
                code="shell_job_not_running",
                status=409,
            )
        if not bool(_field(current, "has_stdin", False)) or not bool(
            _field(current, "stdin_open", False)
        ):
            raise ShellJobApiError(
                f"shell job {key!r} stdin is closed",
                code="shell_job_stdin_closed",
                status=409,
            )
        try:
            raw_result = self._manager.input(
                session_id,
                owner,
                key,
                data_value,
                eof=eof,
            )
            result = await raw_result if inspect.isawaitable(raw_result) else raw_result
        except ValueError as error:
            message = str(error)
            if "not running" in message:
                raise ShellJobApiError(
                    message,
                    code="shell_job_not_running",
                    status=409,
                ) from error
            if "stdin is not open" in message:
                raise ShellJobApiError(
                    message,
                    code="shell_job_stdin_closed",
                    status=409,
                ) from error
            raise ShellJobApiError(message) from error
        if result is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return _safe_job_payload(result, session_id=session_id, owner=owner)

    async def input_by_job_id(
        self,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        key = _validate_job_id(job_id)
        self.parse_owner(query)
        match: Any | None = None
        for job in self._manager.jobs:
            raw_id = _field(job, "id", _field(job, "job_id", ""))
            if str(raw_id) == key:
                match = job
                break
        if match is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        session_id = str(_field(match, "session_id", ""))
        if not session_id:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return await self.input(
            session_id,
            query,
            job_id=key,
            payload=payload,
        )

    def _session_for_job_id(
        self,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
    ) -> str:
        key = _validate_job_id(job_id)
        self.parse_owner(query)
        match: Any | None = None
        for job in self._manager.jobs:
            raw_id = _field(job, "id", _field(job, "job_id", ""))
            if str(raw_id) == key:
                match = job
                break
        if match is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        session_id = str(_field(match, "session_id", ""))
        if not session_id:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return session_id

    def _control_current(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
    ) -> tuple[DynOwner, str, Any]:
        owner = self.parse_owner(query)
        key = _validate_job_id(job_id)
        current = self._manager.get(session_id, owner, key)
        if current is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        status = _status_value(_field(current, "status", "running"))
        if status != ShellJobStatus.RUNNING.value:
            raise ShellJobApiError(
                f"shell job {key!r} is not running (status={status})",
                code="shell_job_not_running",
                status=409,
            )
        if not bool(_field(current, "pty", False)):
            raise ShellJobApiError(
                f"shell job {key!r} is not a PTY job",
                code="shell_job_not_pty",
                status=409,
            )
        pty_backend = _field(current, "pty_backend", None)
        if pty_backend in {"none", "script"}:
            raise ShellJobApiError(
                f"PTY control is not available for shell job {key!r}",
                code="shell_job_pty_control_unavailable",
                status=409,
            )
        return owner, key, current

    @staticmethod
    def _map_control_error(error: ValueError) -> ShellJobApiError:
        message = str(error)
        lower = message.lower()
        if "not running" in lower:
            return ShellJobApiError(
                message,
                code="shell_job_not_running",
                status=409,
            )
        if "not a pty" in lower:
            return ShellJobApiError(
                message,
                code="shell_job_not_pty",
                status=409,
            )
        if "pty control" in lower or "control" in lower:
            return ShellJobApiError(
                message,
                code="shell_job_pty_control_unavailable",
                status=409,
            )
        return ShellJobApiError(message)

    async def resize(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        body = payload if payload is not None else {}
        if not isinstance(body, Mapping):
            raise ShellJobApiError("request body must be a JSON object")
        unknown = set(body) - {"rows", "cols"}
        if unknown:
            raise ShellJobApiError(f"unknown shell job resize fields: {sorted(unknown)}")
        if "rows" not in body or "cols" not in body:
            raise ShellJobApiError("rows and cols are required")
        rows = body["rows"]
        cols = body["cols"]
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1 or rows > 1000:
            raise ShellJobApiError("rows must be an integer between 1 and 1000")
        if isinstance(cols, bool) or not isinstance(cols, int) or cols < 1 or cols > 1000:
            raise ShellJobApiError("cols must be an integer between 1 and 1000")
        owner, key, _current = self._control_current(
            session_id,
            query,
            job_id=job_id,
        )
        try:
            raw_result = self._manager.resize(
                session_id,
                owner,
                key,
                rows,
                cols,
            )
            result = await raw_result if inspect.isawaitable(raw_result) else raw_result
        except ValueError as error:
            raise self._map_control_error(error) from error
        if result is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return _safe_job_payload(result, session_id=session_id, owner=owner)

    async def resize_by_job_id(
        self,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        session_id = self._session_for_job_id(query, job_id=job_id)
        return await self.resize(
            session_id,
            query,
            job_id=job_id,
            payload=payload,
        )

    async def termios(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        body = payload if payload is not None else {}
        if not isinstance(body, Mapping):
            raise ShellJobApiError("request body must be a JSON object")
        unknown = set(body) - {"raw", "echo", "canonical"}
        if unknown:
            raise ShellJobApiError(f"unknown shell job termios fields: {sorted(unknown)}")
        if not body:
            raise ShellJobApiError("raw, echo or canonical is required")
        flags: dict[str, bool | None] = {}
        for field_name in ("raw", "echo", "canonical"):
            if field_name not in body:
                flags[field_name] = None
                continue
            value = body[field_name]
            if value is not None and not isinstance(value, bool):
                raise ShellJobApiError(f"{field_name} must be a boolean or null")
            flags[field_name] = value
        if all(value is None for value in flags.values()):
            raise ShellJobApiError("raw, echo or canonical is required")
        owner, key, _current = self._control_current(
            session_id,
            query,
            job_id=job_id,
        )
        try:
            raw_result = self._manager.termios(
                session_id,
                owner,
                key,
                flags["raw"],
                flags["echo"],
                flags["canonical"],
            )
            result = await raw_result if inspect.isawaitable(raw_result) else raw_result
        except ValueError as error:
            raise self._map_control_error(error) from error
        if result is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return _safe_job_payload(result, session_id=session_id, owner=owner)

    async def termios_by_job_id(
        self,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        session_id = self._session_for_job_id(query, job_id=job_id)
        return await self.termios(
            session_id,
            query,
            job_id=job_id,
            payload=payload,
        )

    async def kill(
        self,
        session_id: str,
        query: Mapping[str, Sequence[str]],
        *,
        job_id: str,
    ) -> dict[str, object]:
        owner = self.parse_owner(query)
        key = _validate_job_id(job_id)
        current = self._manager.get(session_id, owner, key)
        if current is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        status = _status_value(_field(current, "status", "running"))
        if status != ShellJobStatus.RUNNING.value:
            raise ShellJobApiError(
                f"shell job {key!r} is not running (status={status})",
                code="shell_job_not_running",
                status=409,
            )
        raw_killed = self._manager.kill(session_id, owner, key)
        killed = await raw_killed if inspect.isawaitable(raw_killed) else raw_killed
        if killed is None:
            raise ShellJobApiError(
                f"shell job {key!r} not found",
                code="not_found",
                status=404,
            )
        return _safe_job_payload(killed, session_id=session_id, owner=owner)

    @staticmethod
    def _parse_status(raw: str | None) -> ShellJobStatus | None:
        if raw is None:
            return None
        if not isinstance(raw, str) or not raw.strip():
            raise ShellJobApiError("status must be running|completed|failed|killed")
        try:
            return ShellJobStatus(raw.strip())
        except ValueError as error:
            raise ShellJobApiError("status must be running|completed|failed|killed") from error


def _field(job: Any, name: str, default: Any = None) -> Any:
    if isinstance(job, Mapping):
        return job.get(name, default)
    return getattr(job, name, default)


def _text_field(job: Any, name: str) -> str:
    raw = _field(job, name, "")
    if raw is None:
        return ""
    return raw if isinstance(raw, str) else str(raw)


def _status_value(raw: object) -> str:
    value = getattr(raw, "value", raw)
    return str(value)


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str):
        raise ShellJobApiError("job_id must be a non-empty string")
    key = job_id.strip()
    if not key or key != job_id or len(key) > 200 or _JOB_ID_RE.fullmatch(key) is None:
        raise ShellJobApiError("job_id is invalid")
    return key


def _parse_offset(raw: str | None) -> int:
    if raw is None:
        return 0
    text = raw.strip()
    if not text or not text.isdigit():
        raise ShellJobApiError("offset must be a non-negative integer")
    value = int(text)
    if value < 0:
        raise ShellJobApiError("offset must be a non-negative integer")
    return value


def _parse_limit(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or not text.isdigit():
        raise ShellJobApiError("limit must be a positive integer")
    value = int(text)
    if value < 1:
        raise ShellJobApiError("limit must be a positive integer")
    return value


def _timestamp(value: object) -> object:
    if value is None:
        return None
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:  # noqa: BLE001
            pass
    return value if isinstance(value, str) else str(value)


def _safe_job_payload(
    job: Any,
    *,
    session_id: str,
    owner: DynOwner,
) -> dict[str, object]:
    raw_id = _field(job, "id", _field(job, "job_id", ""))
    job_id = str(raw_id) if raw_id is not None else ""
    raw_session = _field(job, "session_id", session_id)
    raw_owner = _field(job, "owner", owner)
    status = _status_value(_field(job, "status", "unknown"))
    timeout_s = _field(job, "timeout_s", None)
    max_output_bytes = _field(job, "max_output_bytes", None)
    return {
        "id": job_id,
        "job_id": job_id,
        "session_id": str(raw_session),
        "owner": str(raw_owner),
        "status": status,
        "command": str(_field(job, "command", "")),
        "cwd": str(_field(job, "cwd", "")),
        "exit_code": _field(job, "exit_code", None),
        "has_stdin": bool(_field(job, "has_stdin", False)),
        "stdin_open": bool(_field(job, "stdin_open", False)),
        "pty": bool(_field(job, "pty", False)),
        "pty_rows": _field(job, "pty_rows", None),
        "pty_cols": _field(job, "pty_cols", None),
        "pty_raw": bool(_field(job, "pty_raw", False)),
        "pty_backend": _field(job, "pty_backend", None),
        "timed_out": bool(_field(job, "timed_out", False)),
        "truncated": bool(_field(job, "truncated", False)),
        "error": _field(job, "error", None),
        "error_code": _field(job, "error_code", None),
        "timeout_s": timeout_s,
        "max_output_bytes": max_output_bytes,
        "created_at": _timestamp(_field(job, "created_at", None)),
        "started_at": _timestamp(_field(job, "started_at", None)),
        "finished_at": _timestamp(_field(job, "finished_at", None)),
    }


__all__ = [
    "MAX_SHELL_JOB_INPUT_BYTES",
    "SHELL_JOB_STATUSES",
    "ShellJobApiError",
    "ShellJobService",
    "shell_jobs_api_metadata",
]
