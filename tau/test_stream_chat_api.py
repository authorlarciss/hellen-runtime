"""tau: streaming chat endpoint (POST messages/stream)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    ToolCall,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


class ScriptedStreamingProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self._turns = list(turns)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        if not self._turns:
            raise AssertionError("scripted provider ran out of turns")
        for chunk in self._turns.pop(0):
            yield chunk

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text="sync fallback")

    def count_tokens(self, text: str) -> int | None:
        return None


class FailingStreamingProvider(ScriptedStreamingProvider):
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        raise RuntimeError("stream failed")
        yield StreamChunk(text="unreachable")  # pragma: no cover


class BlockingStreamResponder:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.started.set()
        await self.release.wait()
        yield StreamChunk(text="ok")


def _blocking_request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, object] | None = None,
    api_header: bool = True,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if api_header:
        headers["X-Hellen-Api"] = "1"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _open_stream(
    api_url: str,
    session_id: str,
    token: str | None,
    payload: dict[str, object],
    *,
    api_header: bool = True,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    parsed = urlsplit(api_url)
    assert parsed.hostname is not None and parsed.port is not None
    body = json.dumps(payload).encode("utf-8")
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    lines = [
        f"POST /api/v1/sessions/{session_id}/messages/stream HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
    ]
    if token is not None:
        lines.append(f"Authorization: Bearer {token}")
    if api_header:
        lines.append("X-Hellen-Api: 1")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body)
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
    return reader, writer, head


async def _read_frame(reader: asyncio.StreamReader, timeout: float = 3.0) -> bytes:
    return await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=timeout)


def _parse_frame(frame: bytes) -> tuple[str, dict[str, object]]:
    lines = frame.decode("utf-8").strip().split("\n")
    event_type = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    data_line = next(line for line in lines if line.startswith("data: "))
    return event_type, json.loads(data_line.removeprefix("data: "))


async def test_stream_echo_events(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    try:
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "hello stream"},
        )
        assert b"200 OK" in head
        assert b"text/event-stream" in head

        events: list[tuple[str, dict[str, object]]] = []
        while True:
            event_type, payload = _parse_frame(await _read_frame(reader))
            events.append((event_type, payload))
            assert payload["type"] == event_type
            if event_type == "message.done":
                break
        assert events[0][0] == "message.start"
        assert events[0][1]["session_id"] == session_id
        assert events[0][1]["turn"]["text"] == "hello stream"  # type: ignore[index]
        assert any(event_type == "message.delta" for event_type, _ in events)
        assert (
            "".join(
                str(payload.get("text", ""))
                for event_type, payload in events
                if event_type == "message.delta"
            )
            == "echo: hello stream"
        )
        assert events[-1][0] == "message.done"
        assert events[-1][1]["frame_id"]
        assert events[-1][1]["turn"]["text"] == "echo: hello stream"  # type: ignore[index]

        status, history = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        assert [turn["text"] for turn in turns] == ["hello stream", "echo: hello stream"]
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()
        runtime.stop()


async def test_stream_auth_and_scope(tmp_path: Path) -> None:
    writer_token = "stream-writer"
    reader_token = "stream-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            writer_token: ClientToken(
                "writer",
                "user:writer",
                frozenset({SCOPE_SESSIONS_WRITE}),
            ),
            reader_token: ClientToken(
                "reader",
                "user:reader",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=writer_token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        status, forbidden = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/sessions/{session_id}/messages/stream",
            method="POST",
            token=reader_token,
            payload={"text": "hi"},
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, unauthorized = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/sessions/{session_id}/messages/stream",
            method="POST",
            token="wrong",
            payload={"text": "hi"},
        )
        assert status == 401

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            writer_token,
            {"text": "hi"},
        )
        try:
            assert b"200 OK" in head
            event_type, payload = _parse_frame(await _read_frame(reader))
            assert event_type == "message.start"
            assert payload["session_id"] == session_id
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        runtime.stop()


async def _collect_until_terminal(
    reader: asyncio.StreamReader,
) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    while True:
        event_type, payload = _parse_frame(await _read_frame(reader))
        events.append((event_type, payload))
        if event_type in {"message.done", "message.error"}:
            return events


async def test_stream_tool_loop_with_echo_tool(tmp_path: Path) -> None:
    provider = ScriptedStreamingProvider(
        [
            [
                StreamChunk(text="pre "),
                StreamChunk(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),)),
            ],
            [StreamChunk(text="final "), StreamChunk(text="answer")],
        ]
    )
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "hello"},
        )
        try:
            assert b"200 OK" in head
            events = await _collect_until_terminal(reader)
        finally:
            writer.close()
            await writer.wait_closed()

        types = [event_type for event_type, _ in events]
        assert types[0] == "message.start"
        assert "message.tool_call" in types
        assert "message.tool_result" in types
        assert types[-1] == "message.done"
        tool_call_payload = next(
            payload for event_type, payload in events if event_type == "message.tool_call"
        )
        tool_call = tool_call_payload["tool_call"]
        assert isinstance(tool_call, dict)
        assert tool_call["name"] == "echo"
        tool_result_payload = next(
            payload for event_type, payload in events if event_type == "message.tool_result"
        )
        tool_result = tool_result_payload["tool_result"]
        assert isinstance(tool_result, dict)
        assert tool_result["ok"] is True
        assert tool_result["output"] == "echo: hi"
        done = events[-1][1]
        done_turn = done["turn"]
        assert isinstance(done_turn, dict)
        assert done_turn["text"] == "final answer"

        status, steps = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/sessions/{session_id}/steps",
            token=info.token,
        )
        assert status == 200
        step_items = steps["steps"]
        assert isinstance(step_items, list)
        assert len(step_items) == 1
        assert step_items[0]["tool_call"]["name"] == "echo"
    finally:
        runtime.stop()


async def test_stream_approval_flow(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    call = ToolCall(
        id="c1",
        name="workspace.write",
        arguments={"path": "stream.txt", "content": "stream"},
    )
    provider = ScriptedStreamingProvider(
        [
            [StreamChunk(tool_calls=(call,))],
            [
                StreamChunk(
                    tool_calls=(
                        ToolCall(
                            id="c2",
                            name="workspace.write",
                            arguments=call.arguments,
                        ),
                    )
                )
            ],
            [StreamChunk(text="written")],
        ]
    )
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(id="role-dev", model="echo", tools=("workspace.write",))
        )
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-dev", "cwd": str(root), "project": "p"},
        )
        assert status == 201
        session_id = str(created["id"])

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "write"},
        )
        try:
            assert b"200 OK" in head
            first_events = await _collect_until_terminal(reader)
        finally:
            writer.close()
            await writer.wait_closed()
        error = first_events[-1][1]
        assert first_events[-1][0] == "message.error"
        assert error["code"] == "approval_required"
        assert error["stop_reason"] == "approval_required"
        approval_id = error["approval_id"]
        assert isinstance(approval_id, str)
        assert not (root / "stream.txt").exists()

        status, approved = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/approvals/{approval_id}/approve",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert approved["status"] == "approved"

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "write", "approval_id": approval_id},
        )
        try:
            assert b"200 OK" in head
            retried = await _collect_until_terminal(reader)
        finally:
            writer.close()
            await writer.wait_closed()
        retried_types = [event_type for event_type, _ in retried]
        assert "message.tool_call" in retried_types
        assert "message.tool_result" in retried_types
        assert retried[-1][0] == "message.done"
        assert (root / "stream.txt").read_text(encoding="utf-8") == "stream"

        status, consumed = await asyncio.to_thread(
            _blocking_request,
            info.api_url + f"/api/v1/approvals/{approval_id}",
            token=info.token,
        )
        assert status == 200
        assert consumed["status"] == "consumed"
    finally:
        runtime.stop()


async def test_stream_tool_loop_error_and_request_errors(tmp_path: Path) -> None:
    provider = FailingStreamingProvider([])
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "fail"},
        )
        try:
            assert b"200 OK" in head
            events = await _collect_until_terminal(reader)
        finally:
            writer.close()
            await writer.wait_closed()
        assert events[0][0] == "message.start"
        error = events[-1][1]
        assert events[-1][0] == "message.error"
        assert error["code"] == "error"
        assert error["stop_reason"] == "error"
        assert "stream failed" in str(error["message"])

        reader, writer, head = await _open_stream(
            info.api_url,
            "missing-session",
            info.token,
            {"text": "hi"},
        )
        try:
            assert b"200 OK" in head
            event_type, payload = _parse_frame(await _read_frame(reader))
            assert event_type == "message.error"
            assert payload["code"] == "session_not_found"
        finally:
            writer.close()
            await writer.wait_closed()

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {},
        )
        try:
            assert b"200 OK" in head
            event_type, payload = _parse_frame(await _read_frame(reader))
            assert event_type == "message.error"
            assert payload["code"] == "bad_request"
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        runtime.stop()


async def test_stream_timeout_and_disconnect(tmp_path: Path) -> None:
    responder = BlockingStreamResponder()
    runtime = Runtime(tmp_path, responder=responder, chat_stream_timeout_s=0.05)
    info = await runtime.start()
    try:
        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "slow"},
        )
        try:
            assert b"200 OK" in head
            event_type, payload = _parse_frame(await _read_frame(reader))
            assert event_type == "message.start"
            event_type, payload = _parse_frame(await _read_frame(reader, timeout=2))
            assert event_type == "message.error"
            assert payload["code"] == "stream_timeout"
        finally:
            writer.close()
            await writer.wait_closed()

        # Disconnect after message.start must not break the runtime.
        responder.release.clear()
        reader, writer, head = await _open_stream(
            info.api_url,
            session_id,
            info.token,
            {"text": "disconnect"},
        )
        assert b"200 OK" in head
        event_type, _ = _parse_frame(await _read_frame(reader))
        assert event_type == "message.start"
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.05)

        status, health = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/health",
            api_header=False,
        )
        assert status == 200
        assert health["status"] == "ok"
        responder.release.set()
    finally:
        responder.release.set()
        runtime.stop()
