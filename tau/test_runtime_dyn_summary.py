"""tau: runtime model-backed auto DynSummary generator."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    DynStatus,
    FinishReason,
    ModelManifest,
    ResponderReply,
    SessionId,
    StreamChunk,
    TokenUsage,
    ToolCall,
    Turn,
    TurnAuthor,
    TurnId,
    TurnStatus,
)
from hellen_harness.psi.contracts.beta import DynSummaryGeneratorError

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import ModelDynSummaryGenerator, Runtime

ENV_KEYS = (
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_DYN_SUMMARY_MODEL",
    "HELLEN_DYN_SUMMARY_MAX_CHARS",
    "HELLEN_DYN_SUMMARY_TIMEOUT",
    "HELLEN_DYN_SUMMARY_TIMEOUT_S",
    "HELLEN_TOOL_AUDIT_LOG",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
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


class SyncProvider:
    manifest = ModelManifest(
        provider_id="sync",
        model="sync-1",
        capabilities=("chat", "usage"),
        usage=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(
            text="sync summary",
            usage=TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
        )


class CaptureResponder:
    def __init__(self, reply: str = "answer") -> None:
        self.reply = reply

    async def respond(self, request: ChatRequest) -> ResponderReply:
        del request
        return ResponderReply(text=self.reply)


class FakeDynProvider:
    manifest = ModelManifest(
        provider_id="fake",
        model="dyn-1",
        capabilities=("chat", "stream", "usage", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
        usage=True,
    )

    def __init__(
        self,
        *,
        summary_text: str = "model summary",
        summary_usage: TokenUsage | None = None,
        turn_text: str = "answer",
        turn_usage: TokenUsage | None = None,
        error: Exception | None = None,
        delay: float = 0.0,
        with_tools: bool = False,
    ) -> None:
        self.summary_text = summary_text
        self.summary_usage = TokenUsage(4, 2, 6) if summary_usage is None else summary_usage
        self.turn_text = turn_text
        self.turn_usage = TokenUsage(1, 1, 2) if turn_usage is None else turn_usage
        self.error = error
        self.delay = delay
        self.with_tools = with_tools
        self.requests: list[ChatRequest] = []
        self.summary_requests: list[ChatRequest] = []
        self.turn_requests: list[ChatRequest] = []
        self.summary_calls = 0

    @staticmethod
    def _is_summary(request: ChatRequest) -> bool:
        return "dynamic context summary" in request.prompt

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if self._is_summary(request):
            self.summary_requests.append(request)
            self.summary_calls += 1
            if self.delay > 0:
                await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return ResponderReply(text=self.summary_text, usage=self.summary_usage)
        self.turn_requests.append(request)
        if self.with_tools and not request.tool_results:
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-echo",
                        name="echo",
                        arguments={"text": "tool-arg"},
                    ),
                ),
            )
        return ResponderReply(text=self.turn_text, usage=self.turn_usage)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return len(text.split())


class StreamOnlyProvider:
    manifest = ModelManifest(
        provider_id="stream",
        model="stream-1",
        capabilities=("stream", "usage"),
        usage=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)

        async def gen() -> AsyncIterator[StreamChunk]:
            yield StreamChunk(
                text="stream ",
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
            yield StreamChunk(
                text="summary",
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return len(text.split())


async def test_dyn_summary_provider_prompt_steps_usage_metadata_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "dyn-secret-api-key"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    provider = FakeDynProvider(
        summary_text="model summary",
        summary_usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        with_tools=True,
    )
    runtime = Runtime(
        tmp_path,
        model_provider=provider,
        dyn_summary_model="on",
        dyn_summary_max_chars=80,
        dyn_summary_timeout=5,
    )
    info = await runtime.start()
    session_id: str | None = None
    try:
        assert isinstance(runtime.dyn_generator, ModelDynSummaryGenerator)
        assert runtime.dyn_summary_generator is runtime.dyn_generator
        expected = {
            "enabled": True,
            "model": "fake/dyn-1",
            "max_chars": 80,
            "timeout": 5.0,
        }
        assert info.dyn_generator == expected
        assert info.dyn_summary_generator == expected
        assert info.dyn_summary == expected
        ready = ready_payload(info)
        assert ready["dyn_generator"] == expected
        assert ready["dyn_summary_generator"] == expected
        assert ready["dyn_summary"] == expected
        assert "dyn_summary.generator" in info.capabilities
        assert "dyn_summary" in info.capabilities
        assert "dyn_generator" in info.capabilities
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["dyn_generator"] == expected
        assert capabilities["dyn_summary_generator"] == expected
        assert capabilities["dyn_summary"] == expected
        assert capabilities["config"]["dyn_generator"] == expected
        assert capabilities["config"]["dyn_summary_generator"] == expected
        assert capabilities["config"]["dyn_summary"] == expected
        assert "dyn_summary.generator" in capabilities["capabilities"]
        assert "dyn_summary" in capabilities["capabilities"]
        for surface in (
            json.dumps(info.dyn_generator),
            json.dumps(info.dyn_summary),
            json.dumps(ready),
            json.dumps(capabilities),
            repr(info),
        ):
            assert secret not in surface

        assert runtime._agent is not None
        session = await runtime._agent.create_session("role-assistant", cwd=str(tmp_path))
        session_id = str(session.id)
        result = await runtime._agent.send(session.id, "hello raw turn")
        assert result.agent_turn.text == "answer"
        assert provider.summary_calls == 1
        assert len(provider.summary_requests) == 1
        prompt = provider.summary_requests[0].prompt
        assert "hello raw turn" in prompt
        assert "answer" in prompt
        assert "tool=echo" in prompt
        assert "tool-arg" in prompt
        summaries = await runtime._agent.summaries(session.id)
        assert len(summaries) == 1
        summary = summaries[0]
        assert summary.text == "model summary"
        assert summary.status is DynStatus.ACTIVE
        assert summary.source == "model"
        assert summary.usage == TokenUsage(4, 2, 6)
        assert summary.start_turn == result.user_turn.id
        assert summary.end_turn == result.agent_turn.id
        assert await runtime._agent.total_usage(session.id) >= 6
        # Raw turns remain in history alongside the persisted summary.
        history = await runtime._agent.history(session.id)
        assert [turn.id for turn in history] == [
            result.user_turn.id,
            result.agent_turn.id,
        ]
    finally:
        runtime.stop()

    assert session_id is not None
    reopened = Runtime(
        tmp_path,
        model_provider=FakeDynProvider(),
        dyn_summary_model="off",
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_info.dyn_generator["enabled"] is False
        assert reopened_info.dyn_generator["model"] is None
        assert reopened._agent is not None
        persisted = await reopened._agent.summaries(SessionId(session_id))
        assert len(persisted) == 1
        assert persisted[0].text == "model summary"
        assert persisted[0].source == "model"
        assert persisted[0].usage == TokenUsage(4, 2, 6)
    finally:
        reopened.stop()


async def test_dyn_summary_env_config_partial_raw_fallback_and_stream_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_MODEL", "fake/dyn-1")
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_MAX_CHARS", "12")
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_TIMEOUT", "1.5")
    provider = FakeDynProvider(
        summary_text="0123456789ABCDEF",
        summary_usage=TokenUsage(3, 2, 5),
    )
    runtime = Runtime(tmp_path / "env", model_provider=provider)
    info = await runtime.start()
    try:
        assert info.dyn_generator == {
            "enabled": True,
            "model": "fake/dyn-1",
            "max_chars": 12,
            "timeout": 1.5,
        }
        assert isinstance(runtime.dyn_generator, ModelDynSummaryGenerator)
        assert runtime.dyn_generator.max_chars == 12
        assert runtime.dyn_generator.timeout_s == 1.5
        assert runtime._agent is not None
        session = await runtime._agent.create_session("role-assistant", cwd=str(tmp_path))
        first = await runtime._agent.send(session.id, "first raw text")
        assert first.agent_turn.text == "answer"
        summaries = await runtime._agent.summaries(session.id)
        assert len(summaries) == 1
        summary = summaries[0]
        assert summary.text == "0123456789AB"
        assert summary.status is DynStatus.PARTIAL
        assert summary.source == "model"
        assert summary.usage == TokenUsage(3, 2, 5)
        # Partial DynSummary is not applicable -> next turn uses raw context.
        await runtime._agent.send(session.id, "second raw text")
        assert len(provider.turn_requests) >= 2
        last_turn_prompt = provider.turn_requests[-1].prompt
        assert "first raw text" in last_turn_prompt
        assert "answer" in last_turn_prompt
        assert "0123456789AB" not in last_turn_prompt
    finally:
        runtime.stop()

    stream_provider = StreamOnlyProvider()
    stream_generator = ModelDynSummaryGenerator(
        stream_provider,  # type: ignore[arg-type]
        max_chars=50,
        timeout_s=2,
    )
    stream_runtime = Runtime(
        tmp_path / "stream",
        responder=CaptureResponder("stream answer"),
        dyn_generator=stream_generator,
    )
    stream_info = await stream_runtime.start()
    try:
        assert stream_info.dyn_generator == {
            "enabled": True,
            "model": "stream/stream-1",
            "max_chars": 50,
            "timeout": 2.0,
        }
        assert stream_runtime.dyn_generator is stream_generator
        assert stream_runtime._agent is not None
        session = await stream_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        result = await stream_runtime._agent.send(session.id, "stream raw")
        assert result.agent_turn.text == "stream answer"
        assert len(stream_provider.requests) == 1
        summaries = await stream_runtime._agent.summaries(session.id)
        assert len(summaries) == 1
        assert summaries[0].text == "stream summary"
        assert summaries[0].usage == TokenUsage(2, 2, 4)
        assert summaries[0].source == "model"
    finally:
        stream_runtime.stop()

    sync_provider = SyncProvider()
    sync_generator = ModelDynSummaryGenerator(
        sync_provider,  # type: ignore[arg-type]
        max_chars=40,
        timeout_s=2,
    )
    sync_runtime = Runtime(
        tmp_path / "sync",
        responder=CaptureResponder("sync answer"),
        dyn_generator=sync_generator,
    )
    await sync_runtime.start()
    try:
        assert sync_runtime._agent is not None
        session = await sync_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        result = await sync_runtime._agent.send(session.id, "sync raw")
        assert result.agent_turn.text == "sync answer"
        summaries = await sync_runtime._agent.summaries(session.id)
        assert len(summaries) == 1
        assert summaries[0].text == "sync summary"
        assert summaries[0].usage == TokenUsage(2, 1, 3)
        assert len(sync_provider.requests) == 1
    finally:
        sync_runtime.stop()


async def test_dyn_summary_error_timeout_disabled_config_and_static_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    failing = FakeDynProvider(error=RuntimeError("summary provider boom"))
    error_runtime = Runtime(
        tmp_path / "error",
        model_provider=failing,
        dyn_summary_model="on",
        dyn_summary_timeout=1,
    )
    await error_runtime.start()
    try:
        assert error_runtime._agent is not None
        session = await error_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        first = await error_runtime._agent.send(session.id, "error first")
        assert first.agent_turn.text == "answer"
        assert first.agent_turn.status is TurnStatus.COMPLETE
        assert await error_runtime._agent.summaries(session.id) == ()
        assert failing.summary_calls == 1
        second = await error_runtime._agent.send(session.id, "error second")
        assert second.agent_turn.text == "answer"
        assert await error_runtime._agent.summaries(session.id) == ()
        assert "error first" in failing.turn_requests[-1].prompt
        assert failing.summary_calls == 2
    finally:
        error_runtime.stop()

    slow = FakeDynProvider(delay=1.0)
    timeout_runtime = Runtime(
        tmp_path / "timeout",
        model_provider=slow,
        dyn_summary_model="on",
        dyn_generator_timeout_s=0.02,
    )
    timeout_info = await timeout_runtime.start()
    try:
        assert timeout_info.dyn_generator["timeout"] == 0.02
        assert timeout_runtime._agent is not None
        session = await timeout_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        result = await timeout_runtime._agent.send(session.id, "slow summary")
        assert result.agent_turn.text == "answer"
        assert result.agent_turn.status is TurnStatus.COMPLETE
        assert await timeout_runtime._agent.summaries(session.id) == ()
        assert slow.summary_calls == 1
        assert "slow summary" in slow.turn_requests[-1].prompt
    finally:
        timeout_runtime.stop()

    disabled_provider = FakeDynProvider()
    disabled = Runtime(
        tmp_path / "disabled",
        model_provider=disabled_provider,
    )
    disabled_info = await disabled.start()
    try:
        assert disabled_info.dyn_generator == {
            "enabled": False,
            "model": None,
            "max_chars": 800,
            "timeout": 30.0,
        }
        assert "dyn_summary.generator" in disabled_info.capabilities
        assert "dyn_summary" not in disabled_info.capabilities
        assert disabled.dyn_generator is None
        assert disabled._agent is not None
        session = await disabled._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        await disabled._agent.send(session.id, "disabled raw")
        assert await disabled._agent.summaries(session.id) == ()
        assert disabled_provider.summary_calls == 0
    finally:
        disabled.stop()

    for config in (
        {"dyn_summary_model": "missing/model"},
        {"dyn_summary_model": "on", "dyn_summary_max_chars": 0},
        {"dyn_summary_model": "on", "dyn_summary_timeout": 0},
        {"dyn_summary_model": "on", "dyn_summary_timeout": True},
        {"dyn_summary_model": "on", "dyn_summary_timeout": 1, "dyn_generator_timeout_s": 2},
    ):
        with pytest.raises(ValueError):
            Runtime(tmp_path / "invalid", model_provider=FakeDynProvider(), **config)
    with pytest.raises(ValueError, match="not found"):
        Runtime(
            tmp_path / "missing-model",
            model_provider=FakeDynProvider(),
            dyn_summary_model="missing/model",
        )
    with pytest.raises(ValueError):
        Runtime(
            tmp_path / "conflicting-generators",
            dyn_generator=lambda *args: "one",
            dyn_summary_generator=lambda *args: "two",
        )
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_MAX_CHARS", "0")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "invalid-env", model_provider=FakeDynProvider())
    monkeypatch.delenv("HELLEN_DYN_SUMMARY_MAX_CHARS")

    static_provider = FakeDynProvider()
    static_runtime = Runtime(
        tmp_path / "static",
        model_provider=static_provider,
        dyn_summary_model="on",
    )
    await static_runtime.start()
    try:
        assert static_runtime._agent is not None
        static_session = await static_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
            context_mode=ContextMode.STATIC,
        )
        result = await static_runtime._agent.send(static_session.id, "static raw")
        assert result.agent_turn.text == "answer"
        assert await static_runtime._agent.summaries(static_session.id) == ()
        assert static_provider.summary_calls == 0
    finally:
        static_runtime.stop()

    from datetime import UTC, datetime

    now = datetime.now(UTC)
    user_turn = Turn(
        id=TurnId("u1"),
        session_id=SessionId("interrupted-session"),
        author=TurnAuthor.USER,
        text="user raw",
        created_at=now,
    )
    agent_turn = Turn(
        id=TurnId("a1"),
        session_id=SessionId("interrupted-session"),
        author=TurnAuthor.AGENT,
        text="agent raw",
        created_at=now,
        parent_id=user_turn.id,
        frame_id="frame-interrupted",
        status=TurnStatus.INTERRUPTED,
        finish_reason=FinishReason.INTERRUPTED,
    )
    interrupted_provider = FakeDynProvider()
    interrupted_generator = ModelDynSummaryGenerator(
        interrupted_provider,
        history_loader=lambda session_id: (user_turn, agent_turn),
        steps_loader=lambda session_id, turn_id: (),
        timeout_s=1,
    )
    fake_session = SimpleNamespace(
        id=SessionId("interrupted-session"),
        role="role-assistant",
        cwd="/work",
        context_mode=ContextMode.DYNAMIC,
    )
    with pytest.raises(DynSummaryGeneratorError, match="interrupted"):
        await interrupted_generator.generate(
            fake_session,  # type: ignore[arg-type]
            (user_turn.id, agent_turn.id),
        )
    assert interrupted_provider.summary_calls == 0

    structured = FakeDynProvider(
        summary_text='{"text":"structured partial","status":"partial"}',
        summary_usage=TokenUsage(1, 1, 2),
    )
    structured_runtime = Runtime(
        tmp_path / "structured",
        model_provider=structured,
        dyn_summary_model="on",
    )
    await structured_runtime.start()
    try:
        assert structured_runtime._agent is not None
        session = await structured_runtime._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        await structured_runtime._agent.send(session.id, "structured raw")
        summaries = await structured_runtime._agent.summaries(session.id)
        assert len(summaries) == 1
        assert summaries[0].text == "structured partial"
        assert summaries[0].status is DynStatus.PARTIAL
    finally:
        structured_runtime.stop()
