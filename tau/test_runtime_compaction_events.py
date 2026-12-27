"""tau: runtime session.compaction.created SSE/event-bus emission."""

from __future__ import annotations

import asyncio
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
)

from hellen_runtime.events import RuntimeEvent, Subscription
from hellen_runtime.runtime import Runtime


class RecordingProvider:
    manifest = ModelManifest(
        provider_id="compaction-events",
        model="compaction-events-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text=f"echo: {request.user_turn.text}")

    def count_tokens(self, text: str) -> int | None:
        del text
        return None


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


async def _add_participant(info: Any, sid: str, participant_id: str) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": participant_id,
            "kind": "agent",
            "display_name": participant_id.title(),
        },
    )
    assert status == 201


async def _seed_two_exchanges(info: Any, base: str) -> list[str]:
    turn_ids: list[str] = []
    for text in ("one", "two"):
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": text},
        )
        assert status == 200
        turn_ids.append(str(sent["user_turn"]["id"]))
        turn_ids.append(str(sent["agent_turn"]["id"]))
    return turn_ids


async def _subscribe(runtime: Runtime) -> Subscription:
    async def subscribe() -> Subscription:
        return await runtime._events.subscribe()

    return await runtime._call_on_loop(subscribe())


async def _unsubscribe(runtime: Runtime, subscription: Subscription) -> None:
    async def unsubscribe() -> None:
        await runtime._events.unsubscribe(subscription)

    await runtime._call_on_loop(unsubscribe())


async def _next_compaction_event(runtime: Runtime, subscription: Subscription) -> RuntimeEvent:
    for _ in range(20):

        async def get() -> RuntimeEvent | None:
            return await subscription.get()

        event = await asyncio.wait_for(
            runtime._call_on_loop(get()),
            timeout=2.0,
        )
        if event is None:
            raise AssertionError("event subscription closed")
        if event.type == "session.compaction.created":
            return event
    raise AssertionError("session.compaction.created event not received")


async def test_compaction_created_event_shared_participant_safe_payload_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=RecordingProvider())
    info = await runtime.start()
    sid = ""
    shared_id = ""
    alice_id = ""
    try:
        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(info, sid, "alice")
        turn_ids = await _seed_two_exchanges(info, base)
        subscription = await _subscribe(runtime)
        try:
            # Shared compaction event after successful POST.
            status, created = _request(
                base + "/compactions",
                method="POST",
                token=info.token,
                payload={"prefix": 2, "text": "shared secret text"},
            )
            assert status == 201
            checkpoint = created["checkpoint"]
            shared_id = str(created["id"])
            event = await _next_compaction_event(runtime, subscription)
            assert event.type == "session.compaction.created"
            assert set(event.data) == {
                "session_id",
                "id",
                "owner",
                "status",
                "sealed",
                "turn_ids",
                "tip",
                "source_hash",
            }
            assert event.data == {
                "session_id": sid,
                "id": shared_id,
                "owner": "shared",
                "status": checkpoint["status"],
                "sealed": checkpoint["sealed"],
                "turn_ids": turn_ids[:2],
                "tip": turn_ids[1],
                "source_hash": checkpoint["source_hash"],
            }
            assert "shared secret text" not in json.dumps(event.data)
            assert "text" not in event.data
            # API response shape is unchanged.
            assert created["id"] == checkpoint["id"]
            assert created["compaction"] == checkpoint

            # Participant-owned compaction event carries owner isolation.
            status, alice_created = _request(
                base + "/compactions",
                method="POST",
                token=info.token,
                payload={
                    "prefix": 2,
                    "text": "alice secret text",
                    "owner": "participant:alice",
                },
            )
            assert status == 201
            alice_id = str(alice_created["id"])
            alice_checkpoint = alice_created["checkpoint"]
            alice_event = await _next_compaction_event(runtime, subscription)
            assert alice_event.data["session_id"] == sid
            assert alice_event.data["id"] == alice_id
            assert alice_event.data["owner"] == "participant:alice"
            assert alice_event.data["status"] == alice_checkpoint["status"]
            assert alice_event.data["sealed"] == alice_checkpoint["sealed"]
            assert alice_event.data["turn_ids"] == turn_ids[:2]
            assert alice_event.data["tip"] == turn_ids[1]
            assert alice_event.data["source_hash"] == alice_checkpoint["source_hash"]
            assert "alice secret text" not in json.dumps(alice_event.data)

            # Failed POST emits no event; next event belongs to valid POST.
            status, failed = _request(
                base + "/compactions",
                method="POST",
                token=info.token,
                payload={"prefix": 99, "text": "invalid prefix"},
            )
            assert status == 400
            assert failed["code"] == "bad_request"
            status, valid_after_fail = _request(
                base + "/compactions",
                method="POST",
                token=info.token,
                payload={
                    "prefix": [turn_ids[0], turn_ids[1]],
                    "text": "valid after failure",
                    "supersedes": shared_id,
                    "status": "superseded",
                },
            )
            assert status == 201
            after_fail_event = await _next_compaction_event(runtime, subscription)
            assert after_fail_event.data["id"] == valid_after_fail["id"]
            assert after_fail_event.data["owner"] == "shared"
            assert "invalid prefix" not in json.dumps(after_fail_event.data)
            assert "valid after failure" not in json.dumps(after_fail_event.data)

            status, listed = _request(base + "/compactions", token=info.token)
            assert status == 200
            ids = {item["id"] for item in listed["compactions"]}
            assert {shared_id, alice_id, valid_after_fail["id"]} <= ids

            # GET response for an existing checkpoint remains unchanged.
            status, detail = _request(
                base + f"/compactions/{shared_id}",
                token=info.token,
            )
            assert status == 200
            assert detail["compaction"]["id"] == shared_id
        finally:
            await _unsubscribe(runtime, subscription)
    finally:
        runtime.stop()

    # Reopen: new event bus emits events for new compactions; history persists.
    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}"
        subscription = await _subscribe(reopened)
        try:
            status, created = _request(
                base + "/compactions",
                method="POST",
                token=reopened_info.token,
                payload={"prefix": 2, "text": "reopened compaction"},
            )
            assert status == 201
            event = await _next_compaction_event(reopened, subscription)
            assert event.data["session_id"] == sid
            assert event.data["id"] == created["id"]
            assert event.data["owner"] == "shared"
            assert event.data["source_hash"] == created["checkpoint"]["source_hash"]
            assert "reopened compaction" not in json.dumps(event.data)
        finally:
            await _unsubscribe(reopened, subscription)
        status, listed = _request(base + "/compactions", token=reopened_info.token)
        assert status == 200
        ids = {item["id"] for item in listed["compactions"]}
        assert {shared_id, alice_id, created["id"]} <= ids
    finally:
        reopened.stop()
