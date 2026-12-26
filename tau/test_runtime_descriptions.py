"""tau: tool step descriptions, runtime generator config and streaming fields."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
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

from hellen_runtime.dsh_import import import_dsh_session
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

FIXTURE = Path(__file__).parent / "fixtures" / "dsh" / "session.v4.jsonl.zstd"


class DescriptionProvider:
    manifest = ModelManifest(
        provider_id="desc",
        model="desc-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, *, call_arguments: dict[str, Any] | None = None) -> None:
        self.call_arguments = dict(call_arguments or {"text": "hi"})
        self.desc_calls = 0
        self.tool_calls = 0

    def _call(self) -> ToolCall:
        self.tool_calls += 1
        return ToolCall(id=f"call-{self.tool_calls}", name="echo", arguments=self.call_arguments)

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if "Write a short description of this tool call" in request.prompt:
            self.desc_calls += 1
            return ResponderReply(
                text="Generated description",
                usage=TokenUsage(prompt_tokens=4, completion_tokens=3, total_tokens=7),
            )
        if request.tool_results:
            return ResponderReply(
                text="done",
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        return ResponderReply(text="", tool_calls=(self._call(),))

    async def stream(self, request: ChatRequest) -> Any:
        if request.tool_results:
            yield StreamChunk(
                text="done",
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
            return
        yield StreamChunk(tool_calls=(self._call(),))

    def count_tokens(self, text: str) -> int | None:
        return len(text.split())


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


async def _open_stream(
    api_url: str,
    session_id: str,
    token: str,
    payload: dict[str, object],
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    parsed = urlsplit(api_url)
    assert parsed.hostname is not None and parsed.port is not None
    body = json.dumps(payload).encode("utf-8")
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    headers = [
        f"POST /api/v1/sessions/{session_id}/messages/stream HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        f"Authorization: Bearer {token}",
        "X-Hellen-Api: 1",
    ]
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
    return reader, writer, head


def _parse_frame(frame: bytes) -> tuple[str, dict[str, Any]]:
    lines = frame.decode("utf-8").strip().split("\n")
    event_type = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    data_line = next(line for line in lines if line.startswith("data: "))
    return event_type, json.loads(data_line.removeprefix("data: "))


async def _collect_stream(
    info: Any,
    session_id: str,
    payload: dict[str, object],
) -> list[tuple[str, dict[str, Any]]]:
    reader, writer, head = await _open_stream(
        info.api_url,
        session_id,
        info.token,
        payload,
    )
    try:
        assert b"200 OK" in head
        frames: list[tuple[str, dict[str, Any]]] = []
        while True:
            frame = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=3)
            event_type, data = _parse_frame(frame)
            frames.append((event_type, data))
            if event_type in {"message.done", "message.error"}:
                return frames
    finally:
        writer.close()
        await writer.wait_closed()


async def test_generator_on_steps_history_cache_and_usage(tmp_path: Path) -> None:
    provider = DescriptionProvider()
    runtime = Runtime(
        tmp_path,
        model_provider=provider,
        description_model="desc/desc-1",
    )
    info = await runtime.start()
    try:
        assert runtime.description_generator is not None
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        assert runtime._agent.tool_loop.description_generator is runtime.description_generator
        assert info.description_generator == {
            "enabled": True,
            "model": "desc/desc-1",
            "max_chars": 120,
            "timeout": 5.0,
        }
        assert ready_payload(info)["description_generator"] == info.description_generator
        session_id = await _create_session(info, tmp_path)

        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello"},
        )
        assert status == 200
        step = sent["tool_steps"][0]
        assert step["description"] == "Generated description"
        assert step["description_source"] == "generator"
        agent_turn = sent["agent_turn"]
        assert isinstance(agent_turn, dict)
        turn_id = str(agent_turn["id"])
        assert agent_turn["steps"][0]["description"] == "Generated description"

        generator = runtime.description_generator
        assert generator.cache_size == 1
        assert provider.desc_calls == 1
        assert generator.usage_total is not None
        assert generator.usage_total.total_tokens == 7

        status, steps = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/steps?turn_id={turn_id}",
            token=info.token,
        )
        assert status == 200
        assert steps["steps"][0]["description"] == "Generated description"
        assert steps["steps"][0]["description_source"] == "generator"

        status, history = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        agent_history = next(turn for turn in turns if turn["author"] == "agent")
        assert agent_history["steps"][0]["description"] == "Generated description"
        assert agent_history["steps"][0]["description_source"] == "generator"

        # Same tool call args hits generator cache and doesn't call provider again.
        status, second = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "second"},
        )
        assert status == 200
        assert second["tool_steps"][0]["description"] == "Generated description"
        assert provider.desc_calls == 1
        assert generator.cache_size == 1
        assert generator.usage_total.total_tokens == 7

        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        metadata = capabilities["description_generator"]
        assert isinstance(metadata, dict)
        assert metadata["enabled"] is True
        assert metadata["model"] == "desc/desc-1"
        assert capabilities["config"]["description_generator"]["enabled"] is True
        assert "description.generator" in capabilities["capabilities"]
    finally:
        runtime.stop()


async def test_generator_off_and_missing_model_config(tmp_path: Path) -> None:
    provider = DescriptionProvider()
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        assert runtime.description_generator is None
        assert info.description_generator["enabled"] is False
        assert info.description_generator["model"] is None
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello"},
        )
        assert status == 200
        step = sent["tool_steps"][0]
        assert step["description_source"] == "tool"
        assert step["description"] != "Generated description"
        assert provider.desc_calls == 0
    finally:
        runtime.stop()

    with pytest.raises(ValueError, match="not found"):
        Runtime(
            tmp_path / "missing",
            model_provider=DescriptionProvider(),
            description_model="missing/model",
        )


async def test_generator_env_config_and_no_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "hidden-model-secret"
    for name in (
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_TIMEOUT",
        "HELLEN_DESCRIPTION_MODEL",
        "HELLEN_DESCRIPTION_MAX_CHARS",
        "HELLEN_DESCRIPTION_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HELLEN_DESCRIPTION_MODEL", "desc/desc-1")
    monkeypatch.setenv("HELLEN_DESCRIPTION_MAX_CHARS", "80")
    monkeypatch.setenv("HELLEN_DESCRIPTION_TIMEOUT", "2.5")
    provider = DescriptionProvider()
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        assert runtime.description_generator is not None
        assert runtime.description_generator.max_chars == 80
        assert runtime.description_generator.timeout == 2.5
        assert info.description_generator == {
            "enabled": True,
            "model": "desc/desc-1",
            "max_chars": 80,
            "timeout": 2.5,
        }
        # Ensure arbitrary secret-env value cannot leak into metadata/ready.
        monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
        for surface in (
            json.dumps(ready_payload(info)),
            json.dumps(info.description_generator),
            json.dumps(info.models),
        ):
            assert secret not in surface
    finally:
        runtime.stop()


async def test_streaming_tool_descriptions_agent_and_generator(tmp_path: Path) -> None:
    agent_provider = DescriptionProvider(
        call_arguments={"text": "hi", "description": "Agent echo description"}
    )
    runtime = Runtime(tmp_path / "agent", model_provider=agent_provider)
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        frames = await _collect_stream(info, session_id, {"text": "hello"})
        tool_call = next(data for kind, data in frames if kind == "message.tool_call")
        tool_result = next(data for kind, data in frames if kind == "message.tool_result")
        assert tool_call["description"] == "Agent echo description"
        assert tool_call["description_source"] == "agent"
        assert tool_result["description"] == "Agent echo description"
        assert tool_result["description_source"] == "agent"
        assert tool_call["tool_call"]["description"] == "Agent echo description"
    finally:
        runtime.stop()

    gen_provider = DescriptionProvider()
    gen_runtime = Runtime(
        tmp_path / "gen",
        model_provider=gen_provider,
        description_model="desc/desc-1",
    )
    gen_info = await gen_runtime.start()
    try:
        session_id = await _create_session(gen_info, tmp_path)
        frames = await _collect_stream(gen_info, session_id, {"text": "hello"})
        tool_call = next(data for kind, data in frames if kind == "message.tool_call")
        tool_result = next(data for kind, data in frames if kind == "message.tool_result")
        assert tool_call["description"] == "Generated description"
        assert tool_call["description_source"] == "generator"
        assert tool_result["description"] == "Generated description"
        assert tool_result["description_source"] == "generator"
    finally:
        gen_runtime.stop()


async def test_imported_dsh_steps_expose_description_in_history_and_steps(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "imported"
    result = await import_dsh_session(FIXTURE, data_dir)
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        status, history = _request(
            info.api_url + f"/api/v1/sessions/{result.session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        agent = next(turn for turn in turns if turn["author"] == "agent")
        step = agent["steps"][0]
        assert step["description"] == "Run echo"
        assert step["description_source"] == "agent"
        status, steps = _request(
            info.api_url + f"/api/v1/sessions/{result.session_id}/steps",
            token=info.token,
        )
        assert status == 200
        assert steps["steps"][0]["description"] == "Run echo"
        assert steps["steps"][0]["description_source"] == "agent"
    finally:
        runtime.stop()
