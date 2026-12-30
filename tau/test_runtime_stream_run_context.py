"""tau: session stream binds current_run_context per iteration."""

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
    ParticipantInvocation,
    ResponderReply,
    RoleSpec,
    SessionId,
    StreamChunk,
    ToolCall,
)

from hellen_runtime.inbox import InboxRunContext, current_run_context
from hellen_runtime.invocations import InvocationStatus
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
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _stream_frames(
    info: Any,
    sid: str,
    payload: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    parsed = urlsplit(info.api_url)
    assert parsed.hostname is not None and parsed.port is not None
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    body = json.dumps(payload).encode("utf-8")
    headers = [
        f"POST /api/v1/sessions/{sid}/messages/stream HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        f"Authorization: Bearer {info.token}",
        "X-Hellen-Api: 1",
    ]
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
    await writer.drain()
    frames: list[tuple[str, dict[str, Any]]] = []
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
        assert b"200 OK" in head
        while True:
            raw = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=5)
            lines = raw.decode("utf-8").strip().split("\n")
            event_type = next(
                line.removeprefix("event: ") for line in lines if line.startswith("event: ")
            )
            data = json.loads(
                next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
            )
            frames.append((event_type, data))
            if event_type in {"message.done", "message.error"}:
                break
    finally:
        writer.close()
        await writer.wait_closed()
    return frames


class StreamContextProvider:
    manifest = ModelManifest(
        provider_id="stream-run-context",
        model="stream-run-context-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.contexts: list[InboxRunContext | None] = []
        self.requests: list[ChatRequest] = []
        self.alice_started = asyncio.Event()
        self.alice_release = asyncio.Event()

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        text = request.user_turn.text
        if text == "alice-hold":
            self.alice_started.set()
            await self.alice_release.wait()
            return ResponderReply(text="done: alice-hold")
        if text == "from-bob-stream":
            return ResponderReply(text="done: from-bob-stream")
        return ResponderReply(text=f"echo: {text}")

    async def stream(self, request: ChatRequest) -> Any:
        self.contexts.append(current_run_context.get())
        self.requests.append(request)
        text = request.user_turn.text
        if text == "bob-stream":
            if request.tool_results:
                yield StreamChunk(text="done: bob-stream")
            else:
                yield StreamChunk(
                    tool_calls=(
                        ToolCall(
                            id="call-carol-stream",
                            name="agent.invoke",
                            arguments={
                                "participant_id": "carol",
                                "message": "from-bob-stream",
                            },
                        ),
                    )
                )
            return
        if text == "from-bob-stream":
            yield StreamChunk(text="done: from-bob-stream")
            return
        if text == "bob-stream-inbox":
            yield StreamChunk(text="done: bob-stream-inbox")
            return
        yield StreamChunk(text=f"echo: {text}")

    def count_tokens(self, text: str) -> int | None:
        return None


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-invoker", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _add_participant(info: Any, sid: str, participant_id: str) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": participant_id,
            "kind": "agent",
            "display_name": participant_id.title(),
            "role_id": "role-invoker",
        },
    )
    assert status == 201


async def _setup_runtime(
    tmp_path: Path,
    provider: StreamContextProvider,
) -> tuple[Runtime, Any, str]:
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    assert runtime._agent is not None
    await runtime._agent.put_role(
        RoleSpec(
            id="role-invoker",
            model="echo",
            tools=("agent.invoke",),
            max_depth=0,
            persona="invoker",
            cwd="",
            role_version="1",
        )
    )
    sid = await _create_session(info, tmp_path)
    for participant in ("alice", "bob", "carol"):
        await _add_participant(info, sid, participant)
    return runtime, info, sid


async def _queue(runtime: Runtime, sid: str, target: str, message: str) -> str:
    result = await runtime._call_on_loop(
        runtime.participant_invoker.invoke(
            ParticipantInvocation(
                target_participant_id=target,
                message=message,
                session_id=SessionId(sid),
            )
        )
    )
    assert result["ok"] is True, result
    return str(result["invocation_id"])


async def _wait_invocation(
    runtime: Runtime,
    invocation_id: str,
    status: InvocationStatus,
    *,
    timeout_s: float = 5.0,
) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        record = runtime.invocation_store.get(invocation_id)
        if record is not None and record.status is status:
            return record
        await asyncio.sleep(0.02)
    raise AssertionError(f"invocation {invocation_id} did not reach {status}")


async def test_stream_nested_invoke_uses_bob_run_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = StreamContextProvider()
    runtime, info, sid = await _setup_runtime(tmp_path, provider)
    try:
        frames = await _stream_frames(
            info,
            sid,
            {"text": "bob-stream", "participant_id": "bob"},
        )
        assert frames[-1][0] == "message.done", frames
        # Provider stream saw task context for bob/session.
        assert any(
            ctx is not None and ctx.session_id == sid and ctx.participant_id == "bob" and ctx.run_id
            for ctx in provider.contexts
        )
        deadline = asyncio.get_running_loop().time() + 5.0
        carol_record = None
        while asyncio.get_running_loop().time() < deadline:
            carol_records = [
                record
                for record in runtime.invocation_store.list(session_id=sid)
                if record.target_participant_id == "carol"
            ]
            if carol_records and carol_records[0].status is InvocationStatus.COMPLETED:
                carol_record = carol_records[0]
                break
            await asyncio.sleep(0.02)
        assert carol_record is not None
        assert carol_record.from_participant_id == "bob"
        assert carol_record.chain == ("bob", "carol")
        assert "alice" not in carol_record.chain
        assert carol_record.hop == 1
        assert carol_record.response_text == "done: from-bob-stream"
    finally:
        runtime.stop()


async def test_stream_participant_targeted_inbox_uses_stream_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = StreamContextProvider()
    runtime, info, sid = await _setup_runtime(tmp_path, provider)
    try:
        # Hold alice lane active while bob streams; without stream context the
        # inbox fallback would select lexicographically first alice lane and
        # miss bob-targeted input.
        alice_id = await _queue(runtime, sid, "alice", "alice-hold")
        await asyncio.wait_for(
            runtime._call_on_loop(provider.alice_started.wait()),
            timeout=3.0,
        )
        assert runtime._inbox_tracker.active_for(sid, "alice") is not None
        status, _ = _request(
            info.api_url + f"/api/v1/sessions/{sid}/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-bob-stream",
                "text": "for bob stream",
                "participant_id": "bob",
            },
        )
        assert status == 201
        frames = await _stream_frames(
            info,
            sid,
            {"text": "bob-stream-inbox", "participant_id": "bob"},
        )
        assert frames[-1][0] == "message.done", frames
        user_events = [data for kind, data in frames if kind == "message.user_input"]
        assert [event["message_id"] for event in user_events] == ["m-bob-stream"]
        assert user_events[0]["participant_id"] == "bob"
        assert user_events[0]["target_participant_id"] == "bob"
        assert any(
            req.user_turn.text == "bob-stream-inbox" and "for bob stream" in req.prompt
            for req in provider.requests
        )
        assert not any(
            req.user_turn.text == "alice-hold" and "for bob stream" in req.prompt
            for req in provider.requests
        )
        status, item = _request(
            info.api_url + f"/api/v1/sessions/{sid}/inbox/m-bob-stream",
            token=info.token,
        )
        assert status == 200
        assert item["status"] == "delivered"
        assert runtime._inbox_tracker.active_for(sid, "alice") is not None

        async def release_alice() -> None:
            provider.alice_release.set()

        await runtime._call_on_loop(release_alice())
        alice_record = await _wait_invocation(
            runtime,
            alice_id,
            InvocationStatus.COMPLETED,
        )
        assert alice_record.response_text == "done: alice-hold"
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
    finally:
        runtime.stop()
