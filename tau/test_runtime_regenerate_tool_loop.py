"""tau: regenerated turns use ToolLoop when configured, legacy responder otherwise."""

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
    TokenUsage,
    ToolCall,
)

from hellen_runtime.runtime import Runtime


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG"):
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, Any] | None = None,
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


async def _create_session(tmp_path: Path, info: Any) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


class ToolCallingProvider:
    manifest = ModelManifest(
        provider_id="regenerate-tools",
        model="regenerate-tools-1",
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
            return ResponderReply(
                text="tool final answer",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        return ResponderReply(
            text="",
            tool_calls=(
                ToolCall(
                    id="call-echo",
                    name="echo",
                    arguments={"text": "hello tool"},
                ),
            ),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


class LegacyResponder:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"legacy responder {len(self.requests)}")


async def test_regenerate_runs_tool_loop_with_steps_usage_and_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = ToolCallingProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "seed message"},
        )
        assert status == 200
        user_turn_id = sent["user_turn"]["id"]
        initial_agent_id = sent["agent_turn"]["id"]
        assert [step["kind"] for step in sent["steps"]] == ["tool_call"]
        assert sent["steps"][0]["tool_call"]["name"] == "echo"
        assert sent["steps"][0]["tool_result"]["output"] == "echo: hello tool"
        assert sent["usage"]["total_tokens"] == 15
        assert sent["tool_loop"]["iterations"] >= 2

        requests_before = len(provider.requests)
        status, regenerated = _request(
            base + f"/turns/{initial_agent_id}/regenerate",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert len(provider.requests) > requests_before
        assert regenerated["user_turn"]["id"] == user_turn_id
        assert regenerated["agent_turn"]["id"] != initial_agent_id
        assert regenerated["agent_turn"]["text"] == "tool final answer"
        step_kinds = [step["kind"] for step in regenerated["steps"]]
        assert step_kinds == ["tool_call"]
        assert regenerated["steps"][0]["tool_call"]["name"] == "echo"
        assert regenerated["steps"][0]["tool_result"]["output"] == "echo: hello tool"
        assert regenerated["tool_steps"]
        assert regenerated["tool_steps"][0]["kind"] == "tool_call"
        assert regenerated["usage"] is not None
        assert regenerated["usage"]["total_tokens"] == 15
        assert regenerated["tool_loop"] is not None
        assert regenerated["tool_loop"]["iterations"] >= 2
        assert regenerated["tool_loop"]["text"] == "tool final answer"
        assert [step["kind"] for step in regenerated["agent_turn"]["steps"]] == ["tool_call"]

        # Persisted steps are visible via the session steps endpoint.
        status, archived = _request(
            base + "/steps?turn_id=" + str(regenerated["agent_turn"]["id"]),
            token=info.token,
        )
        assert status == 200
        assert [step["kind"] for step in archived["steps"]] == ["tool_call"]
    finally:
        runtime.stop()


async def test_regenerate_legacy_responder_path_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    responder = LegacyResponder()
    runtime = Runtime(tmp_path / "data", responder=responder)
    info = await runtime.start()
    try:
        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "legacy seed"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "legacy responder 1"
        assert sent["steps"] == []
        assert sent["tool_loop"] is None
        initial_agent_id = sent["agent_turn"]["id"]

        status, regenerated = _request(
            base + f"/turns/{initial_agent_id}/regenerate",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert len(responder.requests) == 2
        assert regenerated["agent_turn"]["text"] == "legacy responder 2"
        assert regenerated["agent_turn"]["id"] != initial_agent_id
        assert regenerated["steps"] == []
        assert regenerated["tool_steps"] == []
        assert regenerated["usage"] is None
        assert regenerated["tool_loop"] is None
    finally:
        runtime.stop()
