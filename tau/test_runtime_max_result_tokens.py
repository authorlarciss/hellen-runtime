"""tau: runtime max_result_tokens config, metadata and truncation wiring."""

from __future__ import annotations

import json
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
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

DEFAULT_TOKENS = 4000


class BigResultTool:
    manifest = ToolSpec(
        name="big_result",
        description="Returns a big result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(
            ok=False,
            error="big failure",
            status=ToolResultStatus.UNKNOWN,
            error_code="handler_error",
            output={"payload": "x" * 5000, "small": "ok"},
        )


def _dispatcher() -> ToolDispatcher:
    return ToolDispatcher(ToolRegistry(builtins=[BigResultTool()]))


class RecordingProvider:
    manifest = ModelManifest(
        provider_id="record",
        model="record-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if request.tool_results:
            return ResponderReply(text="done")
        return ResponderReply(
            text="",
            tool_calls=(ToolCall(id="c1", name="big_result", arguments={}),),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_TOOL_MAX_RESULT_TOKENS",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_DESCRIPTION_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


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


async def test_max_result_tokens_default_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime.max_result_tokens == DEFAULT_TOKENS
        assert info.max_result_tokens == DEFAULT_TOKENS
        assert ready_payload(info)["max_result_tokens"] == DEFAULT_TOKENS
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        assert runtime._agent.tool_loop.max_result_tokens == DEFAULT_TOKENS
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["max_result_tokens"] == DEFAULT_TOKENS
        assert capabilities["config"]["max_result_tokens"] == DEFAULT_TOKENS
    finally:
        runtime.stop()


async def test_max_result_tokens_env_arg_off_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "123")
    env_runtime = Runtime(tmp_path / "env")
    env_info = await env_runtime.start()
    try:
        assert env_runtime.max_result_tokens == 123
        assert env_info.max_result_tokens == 123
        assert env_runtime._agent is not None
        assert env_runtime._agent.tool_loop is not None
        assert env_runtime._agent.tool_loop.max_result_tokens == 123
        status, capabilities = _request(
            env_info.api_url + "/api/v1/capabilities",
            token=env_info.token,
        )
        assert status == 200
        assert capabilities["max_result_tokens"] == 123
        assert capabilities["config"]["max_result_tokens"] == 123
    finally:
        env_runtime.stop()

    # Explicit argument overrides env.
    arg_runtime = Runtime(tmp_path / "arg", max_result_tokens=77)
    arg_info = await arg_runtime.start()
    try:
        assert arg_runtime.max_result_tokens == 77
        assert arg_info.max_result_tokens == 77
        assert arg_runtime._agent is not None
        assert arg_runtime._agent.tool_loop is not None
        assert arg_runtime._agent.tool_loop.max_result_tokens == 77
    finally:
        arg_runtime.stop()

    # Explicit None disables even when env is set.
    off_runtime = Runtime(tmp_path / "off", max_result_tokens=None)
    off_info = await off_runtime.start()
    try:
        assert off_runtime.max_result_tokens is None
        assert off_info.max_result_tokens is None
        assert off_runtime._agent is not None
        assert off_runtime._agent.tool_loop is not None
        assert off_runtime._agent.tool_loop.max_result_tokens is None
        assert ready_payload(off_info)["max_result_tokens"] is None
        status, capabilities = _request(
            off_info.api_url + "/api/v1/capabilities",
            token=off_info.token,
        )
        assert status == 200
        assert capabilities["max_result_tokens"] is None
        assert capabilities["config"]["max_result_tokens"] is None
    finally:
        off_runtime.stop()

    # Env none/off also disables when no explicit argument is passed.
    for raw in ("none", "off", "null"):
        monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", raw)
        disabled = Runtime(tmp_path / f"off-{raw}")
        disabled_info = await disabled.start()
        try:
            assert disabled.max_result_tokens is None
            assert disabled_info.max_result_tokens is None
        finally:
            disabled.stop()

    for invalid in (0, -1, True):
        monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "123")
        with pytest.raises(ValueError, match="max_result_tokens"):
            Runtime(tmp_path / f"invalid-{invalid}", max_result_tokens=invalid)

    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "0")
    with pytest.raises(ValueError, match="max_result_tokens"):
        Runtime(tmp_path / "invalid-env")

    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "bad")
    with pytest.raises(ValueError, match="max_result_tokens"):
        Runtime(tmp_path / "invalid-env-text")


async def test_max_result_tokens_secret_not_in_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "max-result-secret-do-not-leak"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "222")
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        ready = json.dumps(ready_payload(info))
        caps = json.dumps(capabilities)
        for surface in (
            ready,
            json.dumps(info.description_generator),
            json.dumps(info.models),
            caps,
        ):
            assert secret not in surface
        assert "max_result_tokens" in ready
        assert "max_result_tokens" in caps
    finally:
        runtime.stop()


async def test_runtime_tool_loop_receives_truncated_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = RecordingProvider()
    runtime = Runtime(
        tmp_path,
        model_provider=provider,
        tool_dispatcher=_dispatcher(),
        max_result_tokens=80,
    )
    info = await runtime.start()
    try:
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "run big tool"},
        )
        assert status == 200
        assert len(provider.requests) >= 2
        forwarded = provider.requests[1].tool_results[0]
        assert isinstance(forwarded.output, dict)
        assert forwarded.output["truncated"] is True
        assert "preview" in forwarded.output
        assert forwarded.status is ToolResultStatus.UNKNOWN
        assert forwarded.error_code == "handler_error"
        # Persisted full step remains untruncated.
        step = sent["tool_steps"][0]
        assert step["status"] == "unknown"
        assert step["error_code"] == "handler_error"
        assert len(step["tool_result"]["output"]["payload"]) == 5000
    finally:
        runtime.stop()

    # Off: model receives full output.
    unlimited_provider = RecordingProvider()
    unlimited = Runtime(
        tmp_path / "unlimited",
        model_provider=unlimited_provider,
        tool_dispatcher=_dispatcher(),
        max_result_tokens=None,
    )
    unlimited_info = await unlimited.start()
    try:
        status, created = _request(
            unlimited_info.api_url + "/api/v1/sessions",
            method="POST",
            token=unlimited_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        status, _ = _request(
            unlimited_info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=unlimited_info.token,
            payload={"text": "run big tool"},
        )
        assert status == 200
        forwarded = unlimited_provider.requests[1].tool_results[0]
        assert isinstance(forwarded.output, dict)
        assert len(forwarded.output["payload"]) == 5000
        assert "truncated" not in forwarded.output
    finally:
        unlimited.stop()
