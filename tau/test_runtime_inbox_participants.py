"""tau: ADR-0011 targeted inbox items for agent participants."""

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


class RecordingProvider:
    manifest = ModelManifest(
        provider_id="recording-inbox",
        model="recording-inbox-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> Any:
        self.requests.append(request)
        yield StreamChunk(text=f"echo: {request.user_turn.text}")

    def count_tokens(self, text: str) -> int | None:
        return None


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _add_participant(info: Any, sid: str, payload: dict[str, Any]) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload=payload,
    )
    assert status == 201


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


async def test_targeted_inbox_routing_validation_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    provider = RecordingProvider()
    runtime = Runtime(data_dir, model_provider=provider)
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    sid = ""
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        await _add_participant(
            info, sid, {"participant_id": "bob", "kind": "agent", "display_name": "Bob"}
        )
        await _add_participant(
            info, sid, {"participant_id": "human", "kind": "user", "display_name": "Human"}
        )

        status, alice_item = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-alice",
                "inbox_id": "i-alice",
                "text": "for alice",
                "participant_id": "alice",
            },
        )
        assert status == 201
        assert alice_item["owner"] == "shared"
        assert alice_item["participant_id"] == "alice"
        assert alice_item["target_participant_id"] == "alice"
        assert alice_item["target"] == "alice"

        status, bob_item = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-bob",
                "inbox_id": "i-bob",
                "text": "for bob",
                "target_participant_id": "bob",
            },
        )
        assert status == 201
        assert bob_item["owner"] == "shared"
        assert bob_item["participant_id"] == "bob"
        assert bob_item["target_participant_id"] == "bob"

        status, legacy_item = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-legacy", "text": "legacy input"},
        )
        assert status == 201
        assert legacy_item["owner"] == "shared"
        assert legacy_item["participant_id"] is None
        assert legacy_item["target_participant_id"] is None
        assert legacy_item["target"] is None

        # Targeted alice item is NOT delivered to bob run; bob item is.
        status, bob_sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run bob", "participant_id": "bob"},
        )
        assert status == 200
        bob_steps = bob_sent["agent_turn"]["steps"]
        bob_user_inputs = [
            step for step in bob_steps if isinstance(step, dict) and step["kind"] == "user_input"
        ]
        assert [step["message_id"] for step in bob_user_inputs] == ["m-bob"]
        assert "for bob" in provider.requests[-1].prompt
        assert "for alice" not in provider.requests[-1].prompt
        assert "legacy input" not in provider.requests[-1].prompt

        status, item = _request(base + "/inbox/m-bob", token=info.token)
        assert item["status"] == "delivered"
        assert item["participant_id"] == "bob"
        status, item = _request(base + "/inbox/m-alice", token=info.token)
        assert item["status"] == "queued"
        status, item = _request(base + "/inbox/m-legacy", token=info.token)
        assert item["status"] == "queued"

        # Targeted alice item is delivered only to alice's active run.
        status, alice_sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run alice", "participant_id": "alice"},
        )
        assert status == 200
        alice_steps = alice_sent["agent_turn"]["steps"]
        alice_user_inputs = [
            step for step in alice_steps if isinstance(step, dict) and step["kind"] == "user_input"
        ]
        assert [step["message_id"] for step in alice_user_inputs] == ["m-alice"]
        assert "for alice" in provider.requests[-1].prompt
        assert "for bob" not in provider.requests[-1].prompt
        assert "legacy input" not in provider.requests[-1].prompt
        status, item = _request(base + "/inbox/m-alice", token=info.token)
        assert item["status"] == "delivered"
        status, item = _request(base + "/inbox/m-legacy", token=info.token)
        assert item["status"] == "queued"

        queued_events: list[dict[str, Any]] = []
        delivered_events: list[dict[str, Any]] = []
        for _ in range(32):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is None:
                continue
            if event.type == "session.user_input.queued":
                queued_events.append(dict(event.data))
            elif event.type == "session.user_input.delivered":
                delivered_events.append(dict(event.data))
            if len(queued_events) >= 3 and len(delivered_events) >= 2:
                break
        queued_alice = next(
            event for event in queued_events if event.get("message_id") == "m-alice"
        )
        assert queued_alice["participant_id"] == "alice"
        assert queued_alice["target_participant_id"] == "alice"
        assert queued_alice["owner"] == "shared"
        delivered_bob = next(
            event for event in delivered_events if "m-bob" in event.get("message_ids", [])
        )
        delivered_item = delivered_bob["items"][0]
        assert delivered_item["participant_id"] == "bob"
        assert delivered_item["target_participant_id"] == "bob"
        assert delivered_item["owner"] == "shared"

        # Queue validation for disabled/unknown/non-agent/mismatch targets.
        status, _ = _request(
            base + "/participants/bob",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200
        status, denied = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-disabled",
                "text": "disabled",
                "participant_id": "bob",
            },
        )
        assert status == 403
        assert denied["code"] == "participant_disabled"
        status, missing = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-missing",
                "text": "missing",
                "participant_id": "nobody",
            },
        )
        assert status == 404
        assert missing["code"] == "participant_not_found"
        status, not_agent = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-human",
                "text": "human",
                "participant_id": "human",
            },
        )
        assert status == 400
        assert not_agent["code"] == "participant_not_agent"
        status, mismatch = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-mismatch",
                "text": "mismatch",
                "participant_id": "alice",
                "target_participant_id": "bob",
            },
        )
        assert status == 400
        status, listed = _request(base + "/inbox", token=info.token)
        assert status == 200
        assert {item["message_id"] for item in listed["items"]} == {
            "m-alice",
            "m-bob",
            "m-legacy",
        }
    finally:
        await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
        runtime.stop()

    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}"
        status, listed = _request(base + "/inbox", token=reopened_info.token)
        assert status == 200
        by_id = {item["message_id"]: item for item in listed["items"]}
        assert by_id["m-alice"]["status"] == "delivered"
        assert by_id["m-alice"]["participant_id"] == "alice"
        assert by_id["m-alice"]["target_participant_id"] == "alice"
        assert by_id["m-alice"]["owner"] == "shared"
        assert by_id["m-bob"]["status"] == "delivered"
        assert by_id["m-bob"]["participant_id"] == "bob"
        assert by_id["m-legacy"]["status"] == "queued"
        assert by_id["m-legacy"]["participant_id"] is None
        assert by_id["m-legacy"]["target_participant_id"] is None
        assert by_id["m-legacy"]["owner"] == "shared"

        status, denied = _request(
            base + "/inbox",
            method="POST",
            token=reopened_info.token,
            payload={
                "message_id": "m-disabled-after-reopen",
                "text": "still disabled",
                "participant_id": "bob",
            },
        )
        assert status == 403
        assert denied["code"] == "participant_disabled"
    finally:
        reopened.stop()


async def test_targeted_inbox_stream_sse_and_legacy_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = RecordingProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-stream",
                "text": "stream target input",
                "participant_id": "alice",
            },
        )
        assert status == 201
        frames = await _stream_frames(
            info,
            sid,
            {"text": "stream run", "participant_id": "alice"},
        )
        user_events = [data for kind, data in frames if kind == "message.user_input"]
        assert len(user_events) == 1
        user_event = user_events[0]
        assert user_event["message_id"] == "m-stream"
        assert user_event["participant_id"] == "alice"
        assert user_event["target_participant_id"] == "alice"
        assert user_event["owner"] == "shared"
        assert user_event["target"] == "alice"
        assert user_event["step"]["message_id"] == "m-stream"
        assert "stream target input" in provider.requests[-1].prompt
    finally:
        runtime.stop()
