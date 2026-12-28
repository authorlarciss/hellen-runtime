"""tau: ToolResult status/error_code through runtime API, stream and reopen."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_agora.beta.public.archive_engine import ArchiveEngine
from hellen_agora.beta.public.archive_registry import ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    DateValue,
    Entity,
    EntityId,
    MeasurableValue,
    ReferenceValue,
    TextValue,
)
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import _AGENT_CONTEXT, ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime.runtime import Runtime

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class PartialTool:
    manifest = ToolSpec(
        name="partial_tool",
        description="Returns partial result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(
            ok=False,
            error="partial failure",
            status=ToolResultStatus.PARTIAL,
            error_code="handler_error",
        )


class TimeoutTool:
    manifest = ToolSpec(
        name="timeout_tool",
        description="Times out",
        risk=ToolRisk.READ,
        timeout_s=0.02,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        await asyncio.sleep(0.3)
        return ToolResult(ok=True, output="late")


class FailTool:
    manifest = ToolSpec(
        name="fail_tool",
        description="Fails in handler",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        raise RuntimeError("handler exploded")


class StatusProvider:
    manifest = ModelManifest(
        provider_id="status",
        model="status-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if request.tool_results:
            return ResponderReply(text="done")
        return ResponderReply(
            text="",
            tool_calls=(
                ToolCall(id="c1", name="partial_tool", arguments={}),
                ToolCall(id="c2", name="timeout_tool", arguments={}),
                ToolCall(id="c3", name="fail_tool", arguments={}),
            ),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(
            text=reply.text,
            tool_calls=reply.tool_calls,
        )

    def count_tokens(self, text: str) -> int | None:
        return None


def _dispatcher() -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[PartialTool(), TimeoutTool(), FailTool()]),
    )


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


def _status(step: dict[str, Any]) -> tuple[object, object]:
    assert step["status"] == step["tool_result"]["status"]
    assert step["error_code"] == step["tool_result"]["error_code"]
    return step["status"], step["error_code"]


async def _create_session(info: Any, cwd: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(cwd)},
    )
    assert status == 201
    return str(created["id"])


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
    parsed = urlsplit(info.api_url)
    assert parsed.hostname is not None and parsed.port is not None
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    body = json.dumps(payload).encode("utf-8")
    headers = [
        f"POST /api/v1/sessions/{session_id}/messages/stream HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        f"Authorization: Bearer {info.token}",
        "X-Hellen-Api: 1",
    ]
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
    await writer.drain()
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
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


async def test_tool_status_in_chat_steps_history_line_and_reopen(tmp_path: Path) -> None:
    runtime = Runtime(
        tmp_path,
        model_provider=StatusProvider(),
        tool_dispatcher=_dispatcher(),
    )
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "run tools"},
        )
        assert status == 200
        tool_steps = sent["tool_steps"]
        assert isinstance(tool_steps, list)
        assert [_status(step) for step in tool_steps] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        agent_turn = sent["agent_turn"]
        assert isinstance(agent_turn, dict)
        assert [_status(step) for step in agent_turn["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        turn_id = str(agent_turn["id"])

        status, steps = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/steps?turn_id={turn_id}",
            token=info.token,
        )
        assert status == 200
        assert [_status(step) for step in steps["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        status, history = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert status == 200
        history_agent = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert [_status(step) for step in history_agent["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        status, line = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/line",
            token=info.token,
        )
        assert status == 200
        line_agent = next(turn for turn in line["turns"] if turn["author"] == "agent")
        assert [_status(step) for step in line_agent["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
    finally:
        runtime.stop()

    reopened = Runtime(
        tmp_path,
        model_provider=StatusProvider(),
        tool_dispatcher=_dispatcher(),
    )
    reopened_info = await reopened.start()
    try:
        status, steps = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/steps",
            token=reopened_info.token,
        )
        assert status == 200
        assert [_status(step) for step in steps["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=reopened_info.token,
        )
        assert status == 200
        history_agent = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert [_status(step) for step in history_agent["steps"]] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
    finally:
        reopened.stop()


async def test_streaming_tool_call_result_status_and_error_code(tmp_path: Path) -> None:
    runtime = Runtime(
        tmp_path,
        model_provider=StatusProvider(),
        tool_dispatcher=_dispatcher(),
    )
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        frames = await _collect_stream(info, session_id, {"text": "stream tools"})
        tool_calls = [data for kind, data in frames if kind == "message.tool_call"]
        tool_results = [data for kind, data in frames if kind == "message.tool_result"]
        assert len(tool_calls) == 3
        assert len(tool_results) == 3
        for call in tool_calls:
            assert call["status"] == "unknown"
            assert call["error_code"] is None
        assert [(event["status"], event["error_code"]) for event in tool_results] == [
            ("partial", "handler_error"),
            ("unknown", "timeout"),
            ("unknown", "handler_error"),
        ]
        for event in tool_results:
            nested = event["tool_result"]
            assert event["status"] == nested["status"]
            assert event["error_code"] == nested["error_code"]
    finally:
        runtime.stop()


async def test_legacy_step_without_status_axes_reads_defaults_in_runtime(
    tmp_path: Path,
) -> None:
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(StorageResolver().make_json_storage(tmp_path / "ledger")),
    )
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    await store.ensure_schema()
    session = Session(
        id=SessionId("s-legacy"),
        role="role-assistant",
        cwd="/work",
        created_at=NOW,
    )
    await store.create_session(session)
    user_turn = Turn(
        id=TurnId("t-legacy-user"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    agent_turn = Turn(
        id=TurnId("t-legacy-agent"),
        session_id=session.id,
        author=TurnAuthor.AGENT,
        text="legacy answer",
        created_at=NOW,
        parent_id=user_turn.id,
        frame_id="legacy-frame",
    )
    await store.append_turn(user_turn)
    await store.append_turn(agent_turn)
    legacy = Entity(
        id=EntityId("step_legacy"),
        kind=Kind("hellen.session.step"),
        provenance=Provenance(actor=Actor.AGENT, source="test", at=NOW),
        capabilities=frozenset({Capability.EDITABLE}),
        facets={
            "hellen.session.step_session": (ReferenceValue(target=EntityId(str(session.id))),),
            "hellen.session.step_turn": (ReferenceValue(target=EntityId(str(agent_turn.id))),),
            "hellen.session.step_index": (MeasurableValue(value=1.0),),
            "hellen.session.step_iteration": (MeasurableValue(value=1.0),),
            "hellen.session.step_kind": (CategoricalValue(value="tool_call"),),
            "hellen.session.step_call_id": (TextValue(value="call-legacy"),),
            "hellen.session.step_tool": (TextValue(value="echo"),),
            "hellen.session.step_input": (TextValue(value="{}"),),
            "hellen.session.step_ok": (CategoricalValue(value="true"),),
            "hellen.session.step_output": (TextValue(value='"ok"'),),
            "hellen.session.step_created_at": (DateValue(value=int(NOW.timestamp() * 1000)),),
        },
    )
    errors = await engine.append(legacy, _AGENT_CONTEXT)
    assert errors == []

    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        status, steps = _request(
            info.api_url + "/api/v1/sessions/s-legacy/steps",
            token=info.token,
        )
        assert status == 200
        step = steps["steps"][0]
        assert _status(step) == ("ok", None)
        assert step["description"] is None
        assert step["description_source"] == "none"
        status, history = _request(
            info.api_url + "/api/v1/sessions/s-legacy/history",
            token=info.token,
        )
        assert status == 200
        agent = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert _status(agent["steps"][0]) == ("ok", None)
    finally:
        runtime.stop()
