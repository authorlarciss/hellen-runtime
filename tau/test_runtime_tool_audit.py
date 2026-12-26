"""tau: durable JSONL tool audit sink and runtime audit configuration."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    ToolAuditDecision,
    ToolAuditEvent,
    ToolCall,
    ToolResultStatus,
)

from hellen_runtime.audit_log import JsonlToolAuditSink
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _event(
    *,
    call_id: str = "call-1",
    decision: ToolAuditDecision = ToolAuditDecision.OK,
    status: ToolResultStatus | None = ToolResultStatus.OK,
    error_code: str | None = None,
    input_redacted: str | None = '{"text":"hello"}',
) -> ToolAuditEvent:
    return ToolAuditEvent(
        call_id=call_id,
        tool="echo",
        actor=Actor.AGENT,
        decision=decision,
        reason="ok",
        input_hash="sha256:abc",
        input_redacted=input_redacted,
        status=status,
        error_code=error_code,
        at=NOW,
    )


class AuditProvider:
    manifest = ModelManifest(
        provider_id="audit",
        model="audit-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.round = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if request.tool_results:
            return ResponderReply(text="done")
        self.round += 1
        if self.round == 1:
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="ok-1",
                        name="echo",
                        arguments={
                            "text": "hello",
                            "api_key": "runtime-audit-secret",
                        },
                    ),
                    ToolCall(id="bad-1", name="echo", arguments={}),
                ),
            )
        return ResponderReply(
            text="",
            tool_calls=(ToolCall(id="ok-2", name="echo", arguments={"text": "again"}),),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_TOOL_AUDIT_LOG",
        "HELLEN_TOOL_AUDIT_MAX_BYTES",
        "HELLEN_TOOL_AUDIT_MAX_FILES",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_BROWSER_ALLOWED_DOMAINS",
        "HELLEN_MCP_SERVERS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_jsonl_sink_success_error_reopen_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "audit" / "tool-audit.jsonl"
    sink = JsonlToolAuditSink(path, max_bytes=100_000, max_files=2)
    result = sink(_event())
    # Sync call is immediately durable; returned object is also awaitable.
    assert path.exists()
    assert os.stat(path).st_mode & 0o777 == 0o600
    lines = _lines(path)
    assert len(lines) == 1
    entry = lines[0]
    assert entry["call_id"] == "call-1"
    assert entry["tool"] == "echo"
    assert entry["actor"] == "agent"
    assert entry["decision"] == "ok"
    assert entry["reason"] == "ok"
    assert entry["input_hash"] == "sha256:abc"
    assert entry["input_redacted"] == '{"text":"hello"}'
    assert entry["status"] == "ok"
    assert entry["error_code"] is None
    assert entry["at"] == NOW.isoformat()
    assert entry["recorded_at"]
    assert entry["timestamp"] == entry["at"]
    assert result is not None

    reopened = JsonlToolAuditSink(path)
    reopened(
        _event(
            call_id="call-2",
            decision=ToolAuditDecision.ERROR,
            status=ToolResultStatus.UNKNOWN,
            error_code="handler_error",
            input_redacted='{"token":"<redacted>"}',
        )
    )
    lines = _lines(path)
    assert [line["call_id"] for line in lines] == ["call-1", "call-2"]
    assert lines[1]["decision"] == "error"
    assert lines[1]["status"] == "unknown"
    assert lines[1]["error_code"] == "handler_error"
    assert "secret" not in path.read_text(encoding="utf-8")

    invalid: list[dict[str, Any]] = [
        {"max_bytes": 0},
        {"max_bytes": -1},
        {"max_bytes": True},
        {"max_files": 0},
        {"max_files": False},
        {"fsync": "yes"},
        {"clock": 123},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            JsonlToolAuditSink(tmp_path / "bad.jsonl", **kwargs)
    with pytest.raises(ValueError):
        JsonlToolAuditSink(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        sink.record(object())  # type: ignore[arg-type]


async def test_jsonl_sink_async_and_thread_safe_reopen(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    sink = JsonlToolAuditSink(path, fsync=True)
    await sink.record(_event(call_id="await-record"))
    await sink.arecord(_event(call_id="await-arecord"))
    await sink(_event(call_id="await-call"))
    assert [line["call_id"] for line in _lines(path)] == [
        "await-record",
        "await-arecord",
        "await-call",
    ]

    def write(index: int) -> None:
        sink(_event(call_id=f"thread-{index}"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, range(24)))
    entries = _lines(path)
    assert len(entries) == 27
    assert len({line["call_id"] for line in entries}) == 27


def test_jsonl_sink_rotation_max_bytes_and_bounds(tmp_path: Path) -> None:
    path = tmp_path / "rotating.jsonl"
    sink = JsonlToolAuditSink(path, max_bytes=1000, max_files=2)
    for index in range(12):
        sink(_event(call_id=f"rotate-{index}", input_redacted='{"text":"' + "x" * 80 + '"}'))
    files = sorted(tmp_path.glob("rotating.jsonl*"))
    names = {item.name for item in files}
    assert "rotating.jsonl" in names
    assert "rotating.jsonl.1" in names
    assert "rotating.jsonl.2" in names
    assert "rotating.jsonl.3" not in names
    entries: list[dict[str, Any]] = []
    for item in files:
        entries.extend(_lines(item))
    assert len(entries) >= 6
    # oldest generations are evicted, but all retained lines are valid JSON.
    assert all("call_id" in entry for entry in entries)

    JsonlToolAuditSink(path, max_bytes=420, max_files=2)(_event(call_id="after-rotation"))
    current = _lines(path)
    assert current[-1]["call_id"] == "after-rotation"


def test_jsonl_sink_calls_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    real_fsync = os.fsync

    def counting_fsync(fd: int) -> None:
        nonlocal calls
        calls += 1
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)
    sink = JsonlToolAuditSink(tmp_path / "fsync.jsonl", fsync=True)
    sink(_event())
    assert calls >= 1


async def test_runtime_audit_off_env_arg_override_and_capabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    off = Runtime(tmp_path / "off")
    off_info = await off.start()
    try:
        assert off.tool_audit_sink is None
        assert off_info.tool_audit_enabled is False
        assert off_info.tool_audit["enabled"] is False
        assert off_info.tool_audit_log is None
        assert "tool.audit" not in off_info.capabilities
        status, caps = _request(off_info.api_url + "/api/v1/capabilities", token=off_info.token)
        assert status == 200
        assert caps["tool_audit"]["enabled"] is False
        assert caps["audit"]["enabled"] is False
        assert caps["tool_audit_log"] is None
        assert "tool.audit" not in caps["capabilities"]
        off_ready = ready_payload(off_info)
        assert isinstance(off_ready["tool_audit"], dict)
        assert off_ready["tool_audit"]["enabled"] is False
    finally:
        off.stop()

    env_path = tmp_path / "env-audit.jsonl"
    arg_path = tmp_path / "arg-audit.jsonl"
    monkeypatch.setenv("HELLEN_TOOL_AUDIT_LOG", str(env_path))
    env_runtime = Runtime(tmp_path / "env")
    env_info = await env_runtime.start()
    try:
        assert env_runtime.tool_audit_sink is not None
        assert env_runtime.tool_audit_log == env_path.resolve()
        assert env_info.tool_audit_log == str(env_path.resolve())
        assert env_info.tool_audit_enabled is True
        assert "tool.audit" in env_info.capabilities
        assert env_path.exists()
        status, caps = _request(
            env_info.api_url + "/api/v1/capabilities",
            token=env_info.token,
        )
        assert status == 200
        assert caps["tool_audit"]["enabled"] is True
        assert caps["tool_audit_log"] == str(env_path.resolve())
        assert caps["config"]["tool_audit"]["enabled"] is True
        assert "tool.audit" in caps["capabilities"]
    finally:
        env_runtime.stop()

    override = Runtime(tmp_path / "arg", tool_audit_log=arg_path)
    override_info = await override.start()
    try:
        assert override.tool_audit_log == arg_path.resolve()
        assert override_info.tool_audit_log == str(arg_path.resolve())
        assert not env_path.exists() or override.tool_audit_log != env_path.resolve()
    finally:
        override.stop()


async def test_runtime_audit_records_redacted_success_and_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    log_path = tmp_path / "runtime-audit.jsonl"
    provider = AuditProvider()
    runtime = Runtime(
        tmp_path / "data",
        model_provider=provider,
        tool_audit_log=log_path,
    )
    info = await runtime.start()
    try:
        assert info.tool_audit_enabled is True
        assert info.tool_audit["path"] == str(log_path.resolve())
        assert info.tool_audit["source"] == "jsonl"
        assert "tool.audit" in info.capabilities
        assert runtime.tool_audit_sink is not None
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        status, _ = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "run audited tools"},
        )
        assert status == 200
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
    finally:
        runtime.stop()

    entries = _lines(log_path)
    assert entries
    assert any(entry["decision"] == "ok" for entry in entries)
    assert any(entry["decision"] == "error" for entry in entries)
    assert any(entry["error_code"] == "invalid_arguments" for entry in entries)
    assert all("input_redacted" in entry for entry in entries)
    assert all("input_hash" in entry for entry in entries)
    assert all("status" in entry for entry in entries)
    assert all("error_code" in entry for entry in entries)
    raw = log_path.read_text(encoding="utf-8")
    assert "runtime-audit-secret" not in raw
    assert "api_key" not in raw
    assert "runtime-audit-secret" not in json.dumps(
        ready_payload(info),
    )
    assert "runtime-audit-secret" not in json.dumps(caps)

    # Reopen/restart appends to existing log without rewriting history.
    before = len(entries)
    provider2 = AuditProvider()
    reopened = Runtime(
        tmp_path / "data",
        model_provider=provider2,
        tool_audit_log=log_path,
    )
    reopened_info = await reopened.start()
    try:
        status, created = _request(
            reopened_info.api_url + "/api/v1/sessions",
            method="POST",
            token=reopened_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        status, _ = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=reopened_info.token,
            payload={"text": "run after reopen"},
        )
        assert status == 200
    finally:
        reopened.stop()
    after_entries = _lines(log_path)
    assert len(after_entries) > before
    assert after_entries[:before] == entries


async def test_runtime_audit_config_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    directory = tmp_path / "is-dir"
    directory.mkdir()
    with pytest.raises(ValueError):
        Runtime(tmp_path / "dir-invalid", tool_audit_log=directory)

    monkeypatch.setenv("HELLEN_TOOL_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("HELLEN_TOOL_AUDIT_MAX_BYTES", "0")
    with pytest.raises(ValueError, match="tool_audit_max_bytes"):
        Runtime(tmp_path / "max-invalid")

    monkeypatch.setenv("HELLEN_TOOL_AUDIT_MAX_BYTES", "1000")
    monkeypatch.setenv("HELLEN_TOOL_AUDIT_MAX_FILES", "bad")
    with pytest.raises(ValueError, match="tool_audit_max_files"):
        Runtime(tmp_path / "files-invalid")

    monkeypatch.delenv("HELLEN_TOOL_AUDIT_MAX_BYTES", raising=False)
    monkeypatch.delenv("HELLEN_TOOL_AUDIT_MAX_FILES", raising=False)
    with pytest.raises(ValueError):
        Runtime(tmp_path / "arg-invalid", tool_audit_log=123)  # type: ignore[arg-type]
