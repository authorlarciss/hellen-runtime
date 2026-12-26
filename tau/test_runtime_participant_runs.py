"""tau: ADR-0011 participant-selected agent send/stream runs."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DynOwner,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    SessionId,
    StreamChunk,
    Turn,
    TurnAuthor,
    TurnId,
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
        provider_id="recording",
        model="recording-1",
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


async def _add_participant(
    info: Any,
    sid: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    status, added = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload=payload,
    )
    assert status == 201
    return added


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


async def test_participant_send_context_owner_role_reopen_and_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    provider = RecordingProvider()
    runtime = Runtime(data_dir, model_provider=provider)
    info = await runtime.start()
    sid = ""
    try:
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(
                id="role-alice",
                model="echo",
                tools=("echo",),
                max_depth=2,
                persona="AlicePersona",
                cwd="",
                role_version="1",
            )
        )
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        alice = await _add_participant(
            info,
            sid,
            {
                "participant_id": "alice",
                "kind": "agent",
                "display_name": "Alice",
                "role_id": "role-alice",
            },
        )
        assert alice["role_id"] == "role-alice"
        await _add_participant(
            info,
            sid,
            {"participant_id": "bob", "kind": "agent", "display_name": "Bob"},
        )

        now = datetime.now(UTC)
        assert runtime._archive_engine is not None
        store = ArchiveSessionStore(runtime._archive_engine)
        shared_turn = Turn(
            id=TurnId("t-shared"),
            session_id=SessionId(sid),
            author=TurnAuthor.USER,
            text="shared note",
            created_at=now,
        )
        alice_private = Turn(
            id=TurnId("t-alice"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="alice private secret",
            created_at=now,
            parent_id=TurnId("t-shared"),
            frame_id="frame-alice-private",
            owner=DynOwner.participant("alice"),
            sender_participant_id="alice",
        )
        bob_private = Turn(
            id=TurnId("t-bob"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="bob private secret",
            created_at=now,
            parent_id=TurnId("t-alice"),
            frame_id="frame-bob-private",
            owner=DynOwner.participant("bob"),
            sender_participant_id="bob",
        )
        for turn in (shared_turn, alice_private, bob_private):
            await runtime._call_on_loop(store.append_turn(turn))
        status, tip = _request(
            base + "/line",
            method="POST",
            token=info.token,
            payload={"tip": "t-bob"},
        )
        assert status == 200 and tip["tip"] == "t-bob"

        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello alice", "participant_id": "alice"},
        )
        assert status == 200
        user_turn = sent["user_turn"]
        agent_turn = sent["agent_turn"]
        assert user_turn["author"] == "user"
        assert user_turn["sender_participant_id"] == "user"
        assert user_turn["target_participant_id"] == "alice"
        assert user_turn["owner"] == "shared"
        assert user_turn["kind"] == "user_message"
        assert user_turn["exchange_id"]
        assert agent_turn["author"] == "agent"
        assert agent_turn["sender_participant_id"] == "alice"
        assert agent_turn["target_participant_id"] == "user"
        assert agent_turn["owner"] == "shared"
        assert agent_turn["kind"] == "agent_run"
        assert agent_turn["exchange_id"] == user_turn["exchange_id"]
        assert agent_turn["text"] == "echo: hello alice"

        request = provider.requests[-1]
        assert request.role.id == "role-alice"
        assert request.profile is not None
        assert request.profile.tools == ("echo",)
        assert request.profile.max_depth == 2
        assert [turn.id for turn in request.history] == ["t-shared", "t-alice"]
        assert "AlicePersona" in request.prompt
        assert "shared note" in request.prompt
        assert "alice private secret" in request.prompt
        assert "bob private secret" not in request.prompt
        assert request.user_turn.target_participant_id == "alice"
        assert request.user_turn.exchange_id == user_turn["exchange_id"]

        status, alice_history = _request(
            base + "/history?participant_id=alice",
            token=info.token,
        )
        assert status == 200
        alice_ids = [turn["id"] for turn in alice_history["turns"]]
        assert "t-shared" in alice_ids
        assert "t-alice" in alice_ids
        assert "t-bob" not in alice_ids
        assert user_turn["id"] in alice_ids
        assert agent_turn["id"] in alice_ids
        by_id = {turn["id"]: turn for turn in alice_history["turns"]}
        assert by_id[agent_turn["id"]]["sender_participant_id"] == "alice"
        assert by_id[agent_turn["id"]]["exchange_id"] == user_turn["exchange_id"]

        # target_participant_id alias selects the same participant.
        status, alias_sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello target alias", "target_participant_id": "alice"},
        )
        assert status == 200
        assert alias_sent["agent_turn"]["sender_participant_id"] == "alice"
        assert alias_sent["user_turn"]["target_participant_id"] == "alice"

        # Legacy path without selection keeps default role/turn fields.
        status, legacy = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "default path"},
        )
        assert status == 200
        assert legacy["user_turn"]["sender_participant_id"] == "user"
        assert legacy["user_turn"]["target_participant_id"] is None
        assert legacy["user_turn"]["exchange_id"] is None
        assert legacy["agent_turn"]["sender_participant_id"] == "agent"
        assert legacy["agent_turn"]["target_participant_id"] is None
        assert legacy["agent_turn"]["exchange_id"] is None
        assert provider.requests[-1].role.id == "role-assistant"
    finally:
        runtime.stop()

    reopened_provider = RecordingProvider()
    reopened = Runtime(data_dir, model_provider=reopened_provider)
    reopened_info = await reopened.start()
    try:
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/history",
            token=reopened_info.token,
        )
        assert status == 200
        by_id = {turn["id"]: turn for turn in history["turns"]}
        assert by_id[agent_turn["id"]]["sender_participant_id"] == "alice"
        assert by_id[agent_turn["id"]]["owner"] == "shared"
        assert by_id[agent_turn["id"]]["exchange_id"] == user_turn["exchange_id"]
        status, reopened_send = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/messages",
            method="POST",
            token=reopened_info.token,
            payload={"text": "after reopen", "participant_id": "alice"},
        )
        assert status == 200
        assert reopened_send["agent_turn"]["sender_participant_id"] == "alice"
        assert reopened_provider.requests[-1].role.id == "role-alice"
        assert "AlicePersona" in reopened_provider.requests[-1].prompt
    finally:
        reopened.stop()


async def test_participant_stream_validation_disabled_and_profile_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    provider = RecordingProvider()
    runtime = Runtime(data_dir, model_provider=provider)
    info = await runtime.start()
    sid = ""
    try:
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(
                id="role-profile-bob",
                model="echo",
                tools=("echo",),
                max_depth=4,
                persona="ProfileRolePersona",
                cwd="",
                role_version="1",
            )
        )
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info,
            sid,
            {"participant_id": "alice", "kind": "agent", "display_name": "Alice"},
        )
        await _add_participant(
            info,
            sid,
            {
                "participant_id": "bob",
                "kind": "agent",
                "display_name": "Bob",
                "role_id": "role-profile-bob",
            },
        )
        await _add_participant(
            info,
            sid,
            {"participant_id": "human", "kind": "user", "display_name": "Human"},
        )
        status, _ = _request(
            base + "/participants/bob",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200

        status, denied = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "to disabled", "participant_id": "bob"},
        )
        assert status == 403
        assert denied["code"] == "participant_disabled"
        status, missing = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "to missing", "participant_id": "nobody"},
        )
        assert status == 404
        assert missing["code"] == "participant_not_found"
        status, not_agent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "to human", "participant_id": "human"},
        )
        assert status == 400
        assert not_agent["code"] == "participant_not_agent"
        status, mismatch = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={
                "text": "bad selection",
                "participant_id": "alice",
                "target_participant_id": "bob",
            },
        )
        assert status == 400
        status, bad_id = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "bad id", "participant_id": "bad id"},
        )
        assert status == 400

        # Stream selected agent: start/done turns carry participant ownership/exchange.
        frames = await _stream_frames(
            info,
            sid,
            {"text": "stream alice", "participant_id": "alice"},
        )
        event_types = [kind for kind, _ in frames]
        assert "message.start" in event_types
        assert "message.done" in event_types
        start = next(data for kind, data in frames if kind == "message.start")
        done = next(data for kind, data in frames if kind == "message.done")
        assert start["turn"]["sender_participant_id"] == "user"
        assert start["turn"]["target_participant_id"] == "alice"
        assert start["turn"]["owner"] == "shared"
        assert start["turn"]["exchange_id"]
        assert done["turn"]["sender_participant_id"] == "alice"
        assert done["turn"]["target_participant_id"] == "user"
        assert done["turn"]["owner"] == "shared"
        assert done["turn"]["exchange_id"] == start["turn"]["exchange_id"]
        assert "echo: stream alice" in done["turn"]["text"]

        # Disabled stream fails closed with participant_disabled SSE error.
        denied_frames = await _stream_frames(
            info,
            sid,
            {"text": "stream disabled", "participant_id": "bob"},
        )
        assert denied_frames[-1][0] == "message.error"
        assert denied_frames[-1][1]["code"] == "participant_disabled"

        # profile_key resolves a role profile when key names a role entity.
        await _add_participant(
            info,
            sid,
            {
                "participant_id": "carol",
                "kind": "agent",
                "display_name": "Carol",
                "profile_key": "role-profile-bob",
            },
        )
        status, carol_sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "profile key", "participant_id": "carol"},
        )
        assert status == 200
        assert carol_sent["agent_turn"]["sender_participant_id"] == "carol"
        carol_request = provider.requests[-1]
        assert carol_request.profile is not None
        assert carol_request.profile.tools == ("echo",)
        assert carol_request.profile.max_depth == 4
        assert "tools: echo" in carol_request.prompt
        assert "max_depth: 4" in carol_request.prompt
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        status, denied = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/messages",
            method="POST",
            token=reopened_info.token,
            payload={"text": "disabled persists", "participant_id": "bob"},
        )
        assert status == 403
        assert denied["code"] == "participant_disabled"
    finally:
        reopened.stop()


async def test_participant_regenerate_public_api_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = RecordingProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(
                id="role-alice",
                model="echo",
                tools=("echo",),
                max_depth=2,
                persona="AlicePersona",
                cwd="",
                role_version="1",
            )
        )
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info,
            sid,
            {
                "participant_id": "alice",
                "kind": "agent",
                "display_name": "Alice",
                "role_id": "role-alice",
            },
        )
        await _add_participant(
            info,
            sid,
            {"participant_id": "bob", "kind": "agent", "display_name": "Bob"},
        )
        await _add_participant(
            info,
            sid,
            {"participant_id": "human", "kind": "user", "display_name": "Human"},
        )
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "seed alice", "participant_id": "alice"},
        )
        assert status == 200
        user_turn_id = sent["user_turn"]["id"]
        agent_turn_id = sent["agent_turn"]["id"]
        exchange_id = sent["agent_turn"]["exchange_id"]
        assert exchange_id

        status, regenerated = _request(
            base + f"/turns/{agent_turn_id}/regenerate",
            method="POST",
            token=info.token,
            payload={"participant_id": "alice"},
        )
        assert status == 200
        assert regenerated["user_turn"]["id"] == user_turn_id
        new_agent = regenerated["agent_turn"]
        assert new_agent["id"] != agent_turn_id
        assert new_agent["sender_participant_id"] == "alice"
        assert new_agent["owner"] == "shared"
        assert new_agent["target_participant_id"] == "user"
        assert new_agent["exchange_id"] == exchange_id
        assert new_agent["kind"] == "agent_run"
        request = provider.requests[-1]
        assert request.role.id == "role-alice"
        assert request.profile is not None
        assert request.profile.max_depth == 2
        assert "AlicePersona" in request.prompt

        # Alias target_participant_id and explicit exchange_id.
        status, alias_regenerated = _request(
            base + f"/turns/{new_agent['id']}/regenerate",
            method="POST",
            token=info.token,
            payload={
                "target_participant_id": "alice",
                "exchange_id": "ex-regenerate-explicit",
            },
        )
        assert status == 200
        assert alias_regenerated["agent_turn"]["sender_participant_id"] == "alice"
        assert alias_regenerated["agent_turn"]["exchange_id"] == "ex-regenerate-explicit"

        # Disabled / unknown / non-agent / invalid participant errors.
        status, _ = _request(
            base + "/participants/bob",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200
        status, denied = _request(
            base + f"/turns/{new_agent['id']}/regenerate",
            method="POST",
            token=info.token,
            payload={"participant_id": "bob"},
        )
        assert status == 403
        assert denied["code"] == "participant_disabled"
        status, missing = _request(
            base + f"/turns/{new_agent['id']}/regenerate",
            method="POST",
            token=info.token,
            payload={"participant_id": "none"},
        )
        assert status == 404
        assert missing["code"] == "participant_not_found"
        status, not_agent = _request(
            base + f"/turns/{new_agent['id']}/regenerate",
            method="POST",
            token=info.token,
            payload={"participant_id": "human"},
        )
        assert status == 400
        assert not_agent["code"] == "participant_not_agent"
        status, mismatch = _request(
            base + f"/turns/{new_agent['id']}/regenerate",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "alice",
                "target_participant_id": "bob",
            },
        )
        assert status == 400
        status, missing_turn = _request(
            base + "/turns/no-such-turn/regenerate",
            method="POST",
            token=info.token,
            payload={"participant_id": "alice"},
        )
        assert status == 404
    finally:
        runtime.stop()


async def test_shared_legacy_path_unchanged_with_participants_present(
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
            info,
            sid,
            {"participant_id": "alice", "kind": "agent", "display_name": "Alice"},
        )

        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "legacy send"},
        )
        assert status == 200
        assert sent["user_turn"]["sender_participant_id"] == "user"
        assert sent["user_turn"]["target_participant_id"] is None
        assert sent["user_turn"]["exchange_id"] is None
        assert sent["user_turn"]["owner"] == "shared"
        assert sent["agent_turn"]["sender_participant_id"] == "agent"
        assert sent["agent_turn"]["target_participant_id"] is None
        assert sent["agent_turn"]["exchange_id"] is None
        assert sent["agent_turn"]["owner"] == "shared"
        assert provider.requests[-1].prompt.startswith("HELLEN CONTEXT v1")
        assert provider.requests[-1].role.id == "role-assistant"

        frames = await _stream_frames(
            info,
            sid,
            {"text": "legacy stream"},
        )
        start = next(data for kind, data in frames if kind == "message.start")
        done = next(data for kind, data in frames if kind == "message.done")
        assert start["turn"]["sender_participant_id"] == "user"
        assert start["turn"]["target_participant_id"] is None
        assert start["turn"]["exchange_id"] is None
        assert done["turn"]["sender_participant_id"] == "agent"
        assert done["turn"]["target_participant_id"] is None
        assert done["turn"]["exchange_id"] is None
        assert provider.requests[-1].prompt.startswith("HELLEN CONTEXT v1")

        # Legacy regenerate keeps default role path and default turn fields.
        legacy_agent_id = sent["agent_turn"]["id"]
        status, regenerated = _request(
            base + f"/turns/{legacy_agent_id}/regenerate",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert regenerated["agent_turn"]["sender_participant_id"] == "agent"
        assert regenerated["agent_turn"]["target_participant_id"] is None
        assert regenerated["agent_turn"]["exchange_id"] is None
        assert regenerated["agent_turn"]["owner"] == "shared"
        assert provider.requests[-1].prompt.startswith("HELLEN CONTEXT v1")
        assert provider.requests[-1].role.id == "role-assistant"
    finally:
        runtime.stop()
