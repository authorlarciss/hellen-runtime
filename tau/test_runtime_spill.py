"""tau: runtime blob-backed spill sink for truncated tool results."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    ToolDispatcher,
    ToolRegistry,
)
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime, RuntimeSpillSink

ENV_KEYS = (
    "HELLEN_TOOL_MAX_RESULT_TOKENS",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_TOOL_AUDIT_LOG",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


class BigSpillTool:
    manifest = ToolSpec(
        name="big_spill_tool",
        description="Returns big output for spill tests",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.output = {"payload": "x" * 5000, "small": "ok"}
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        return ToolResult(
            call_id="c1",
            name="big_spill_tool",
            ok=True,
            output=self.output,
        )


class SmallSpillTool:
    manifest = ToolSpec(
        name="small_spill_tool",
        description="Returns small output for spill tests",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(
            call_id="c1",
            name="small_spill_tool",
            ok=True,
            output={"small": "ok"},
        )


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, tool_name: str = "big_spill_tool") -> None:
        self.tool_name = tool_name
        self.requests: list[ChatRequest] = []
        self.replies = [
            ResponderReply(tool_calls=(ToolCall(id="c1", name=tool_name, arguments={}),)),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(
                text=reply.text,
                usage=reply.usage,
                tool_calls=reply.tool_calls,
            )

        return gen()

    def count_tokens(self, text: str) -> int | None:
        del text
        return None


class CaptureResponder:
    def __init__(self, reply: str = "answer") -> None:
        self.reply = reply

    async def respond(self, request: ChatRequest) -> ResponderReply:
        del request
        return ResponderReply(text=self.reply)


def _dispatcher(tool: Any) -> ToolDispatcher:
    return ToolDispatcher(ToolRegistry(builtins=[tool]))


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


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


def _send(info: Any, session_id: str, text: str = "run tool") -> dict[str, Any]:
    status, sent = _request(
        info.api_url + f"/api/v1/sessions/{session_id}/messages",
        method="POST",
        token=info.token,
        payload={"text": text},
    )
    assert status == 200
    return sent


async def test_runtime_spill_ref_blob_full_archive_step_metadata_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "spill-api-secret"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    tool = BigSpillTool()
    provider = ScriptedProvider("big_spill_tool")
    runtime = Runtime(
        tmp_path,
        model_provider=provider,
        tool_dispatcher=_dispatcher(tool),
        max_result_tokens=120,
    )
    info = await runtime.start()
    try:
        assert isinstance(runtime.spill_sink, RuntimeSpillSink)
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        assert runtime._agent.tool_loop.spill_sink is runtime.spill_sink
        expected_spill = {
            "enabled": True,
            "storage": "blob_store",
            "private": True,
            "media_type": "application/json",
            "max_result_tokens": 120,
            "error_fallback": "spill_failed",
            "content_addressed": True,
        }
        assert info.spill == expected_spill
        assert info.spill_enabled is True
        for cap in ("spill", "tool.spill", "tool_result.spill"):
            assert cap in info.capabilities
        ready = ready_payload(info)
        assert ready["spill"] == expected_spill
        assert ready["spill_enabled"] is True
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["spill"] == expected_spill
        assert capabilities["spill_enabled"] is True
        assert capabilities["config"]["spill"] == expected_spill
        for surface in (
            json.dumps(info.spill),
            json.dumps(ready),
            json.dumps(capabilities),
        ):
            assert secret not in surface

        session_id = await _create_session(info, tmp_path)
        sent = _send(info, session_id)
        assert tool.calls == 1
        assert len(provider.requests) == 2
        model_copy = provider.requests[1].tool_results[0]
        assert isinstance(model_copy.output, dict)
        output = model_copy.output
        assert output["truncated"] is True
        assert "preview" in output
        assert "spill_failed" not in output
        assert "spill_error" not in output
        spill_ref = output["spill_ref"]
        assert isinstance(spill_ref, dict)
        assert output["spill"] == spill_ref
        assert spill_ref["media_type"] == "application/json"
        sha256 = str(spill_ref["sha256"])
        assert len(sha256) == 64
        size = int(spill_ref["size"])
        assert size > 0
        assert set(spill_ref) == {"sha256", "media_type", "size"}

        # Blob exists in private storage and contains full ToolResult JSON.
        ref = await runtime.blob_store.stat(sha256)
        assert ref is not None
        assert ref.media_type == "application/json"
        assert ref.size == size
        raw = await runtime.blob_store.get(sha256)
        assert raw is not None
        assert len(raw) == size
        artifact = json.loads(raw.decode("utf-8"))
        assert artifact["call_id"] == "c1"
        assert artifact["name"] == "big_spill_tool"
        assert artifact["ok"] is True
        assert artifact["status"] == "ok"
        assert artifact["error"] is None
        assert artifact["error_code"] is None
        assert artifact["output"]["payload"] == "x" * 5000
        assert artifact["output"]["small"] == "ok"
        assert (tmp_path / "blobs" / f"{sha256}.bin").is_file()

        # Full output remains in archive/API step (only model copy is truncated).
        step = sent["tool_steps"][0]
        assert step["tool_result"]["output"]["payload"] == "x" * 5000
        assert step["tool_result"]["output"]["small"] == "ok"
        history_status, history = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert history_status == 200
        agent_turn = next(turn for turn in history["turns"] if turn["author"] == "agent")
        archived_output = agent_turn["steps"][0]["tool_result"]["output"]
        assert archived_output["payload"] == "x" * 5000
        assert archived_output.get("truncated") is not True
    finally:
        runtime.stop()

    reopened = Runtime(
        tmp_path,
        model_provider=ScriptedProvider("big_spill_tool"),
        tool_dispatcher=_dispatcher(BigSpillTool()),
        max_result_tokens=120,
    )
    reopened_info = await reopened.start()
    try:
        assert isinstance(reopened.spill_sink, RuntimeSpillSink)
        assert reopened_info.spill["enabled"] is True
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=reopened_info.token,
        )
        assert status == 200
        agent_turn = next(turn for turn in history["turns"] if turn["author"] == "agent")
        archived_output = agent_turn["steps"][0]["tool_result"]["output"]
        assert archived_output["payload"] == "x" * 5000
        blob_ref = await reopened.blob_store.stat(sha256)
        assert blob_ref is not None
        assert blob_ref.size == size
        reopened_raw = await reopened.blob_store.get(sha256)
        assert reopened_raw is not None
        assert json.loads(reopened_raw.decode("utf-8"))["output"]["payload"] == "x" * 5000
    finally:
        reopened.stop()


async def test_runtime_spill_not_called_when_fits_or_max_tokens_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    small_provider = ScriptedProvider("small_spill_tool")
    small_runtime = Runtime(
        tmp_path / "fits",
        model_provider=small_provider,
        tool_dispatcher=_dispatcher(SmallSpillTool()),
        max_result_tokens=400,
    )
    info = await small_runtime.start()
    try:
        assert isinstance(small_runtime.spill_sink, RuntimeSpillSink)
        session_id = await _create_session(info, tmp_path)
        sent = _send(info, session_id)
        assert sent["tool_steps"][0]["tool_result"]["output"] == {"small": "ok"}
        model_copy = small_provider.requests[1].tool_results[0]
        assert model_copy.output == {"small": "ok"}
        stats = await small_runtime.blob_store.stats()
        assert stats.count == 0
    finally:
        small_runtime.stop()

    off_tool = BigSpillTool()
    off_provider = ScriptedProvider("big_spill_tool")
    off_runtime = Runtime(
        tmp_path / "off",
        model_provider=off_provider,
        tool_dispatcher=_dispatcher(off_tool),
        max_result_tokens=None,
    )
    off_info = await off_runtime.start()
    try:
        assert off_runtime.spill_sink is None
        assert off_info.spill["enabled"] is False
        assert off_info.spill["max_result_tokens"] is None
        assert "spill" not in off_info.capabilities
        assert off_runtime._agent is not None
        assert off_runtime._agent.tool_loop is not None
        assert off_runtime._agent.tool_loop.spill_sink is None
        session_id = await _create_session(off_info, tmp_path)
        _send(off_info, session_id)
        model_copy = off_provider.requests[1].tool_results[0]
        assert model_copy.output["payload"] == "x" * 5000
        assert "spill_ref" not in model_copy.output
        stats = await off_runtime.blob_store.stats()
        assert stats.count == 0
    finally:
        off_runtime.stop()

    # env HELLEN_TOOL_MAX_RESULT_TOKENS=off also disables spill sink.
    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "off")
    env_provider = ScriptedProvider("big_spill_tool")
    env_runtime = Runtime(
        tmp_path / "env-off",
        model_provider=env_provider,
        tool_dispatcher=_dispatcher(BigSpillTool()),
    )
    env_info = await env_runtime.start()
    try:
        assert env_runtime.max_result_tokens is None
        assert env_runtime.spill_sink is None
        assert env_info.spill_enabled is False
        assert env_runtime._agent is not None
        assert env_runtime._agent.tool_loop is not None
        assert env_runtime._agent.tool_loop.spill_sink is None
        session_id = await _create_session(env_info, tmp_path)
        _send(env_info, session_id)
        model_copy = env_provider.requests[1].tool_results[0]
        assert model_copy.output["payload"] == "x" * 5000
        assert "spill_ref" not in model_copy.output
        stats = await env_runtime.blob_store.stats()
        assert stats.count == 0
    finally:
        env_runtime.stop()


async def test_runtime_spill_error_fallback_and_legacy_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    store = MemoryBlobStore(max_blob_size=32)
    provider = ScriptedProvider("big_spill_tool")
    tool = BigSpillTool()
    runtime = Runtime(
        tmp_path / "error",
        model_provider=provider,
        tool_dispatcher=_dispatcher(tool),
        blob_store=store,
        max_result_tokens=80,
    )
    info = await runtime.start()
    try:
        assert isinstance(runtime.spill_sink, RuntimeSpillSink)
        session_id = await _create_session(info, tmp_path)
        sent = _send(info, session_id)
        model_copy = provider.requests[1].tool_results[0]
        assert model_copy.output["truncated"] is True
        assert model_copy.output["spill_failed"] is True
        assert "spill_error" in model_copy.output
        assert "max_blob_size" in model_copy.output["spill_error"]
        assert "spill_ref" not in model_copy.output
        assert "spill" not in model_copy.output
        # Full result still archived and turn completes.
        assert sent["tool_steps"][0]["tool_result"]["output"]["payload"] == "x" * 5000
        stats = await store.stats()
        assert stats.count == 0
    finally:
        runtime.stop()

    # Guard: legacy responder runtime without runtime blob store gets no sink.
    legacy = Runtime(
        tmp_path / "legacy",
        responder=CaptureResponder("legacy answer"),
        max_result_tokens=80,
    )
    legacy_info = await legacy.start()
    try:
        assert legacy.spill_sink is None
        assert legacy_info.spill_enabled is False
        assert legacy_info.spill["enabled"] is False
        assert "spill" not in legacy_info.capabilities
        assert legacy._agent is not None
        assert legacy._agent.tool_loop is None
    finally:
        legacy.stop()
