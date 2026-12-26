"""tau: ADR-0011 Turn participant fields in runtime API/SSE/ChatResult."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ChatResult,
    DynOwner,
    SessionId,
    StreamEvent,
    StreamKind,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.sessions import _chat_result_payload, stream_event_payload


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG"):
        monkeypatch.delenv(name, raising=False)


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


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


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def test_legacy_turn_defaults_across_api_chatresult_and_sse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello legacy"},
        )
        assert status == 200
        for turn_name, author, sender in (
            ("user_turn", "user", "user"),
            ("agent_turn", "agent", "agent"),
        ):
            turn = sent[turn_name]
            assert turn["author"] == author
            assert turn["kind"] == ("user_message" if author == "user" else "agent_run")
            assert turn["owner"] == "shared"
            assert turn["sender_participant_id"] == sender
            assert turn["target_participant_id"] is None
            assert turn["exchange_id"] is None

        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        assert [turn["text"] for turn in history["turns"]] == [
            "hello legacy",
            "echo: hello legacy",
        ]
        for turn in history["turns"]:
            assert turn["owner"] == "shared"
            assert turn["kind"] in {"user_message", "agent_run"}
            assert turn["sender_participant_id"] in {"user", "agent"}
            assert turn["target_participant_id"] is None
            assert turn["exchange_id"] is None

        status, line = _request(base + "/line", token=info.token)
        assert status == 200
        assert len(line["turns"]) == 2
        for turn in line["turns"]:
            assert turn["owner"] == "shared"
            assert turn["kind"] in {"user_message", "agent_run"}
            assert turn["target_participant_id"] is None
            assert turn["exchange_id"] is None

        # ChatResult serializer and SSE serializer use the same turn fields.
        user_turn = Turn(
            id=TurnId("legacy-user"),
            session_id=SessionId(sid),
            author=TurnAuthor.USER,
            text="legacy",
            created_at=datetime.now(UTC),
        )
        agent_turn = Turn(
            id=TurnId("legacy-agent"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="legacy reply",
            created_at=datetime.now(UTC),
            frame_id="frame-legacy",
        )
        result_payload = _dict(
            _chat_result_payload(
                ChatResult(
                    user_turn=user_turn,
                    agent_turn=agent_turn,
                    frame_id="frame-legacy",
                )
            )
        )
        user_payload = _dict(result_payload["user_turn"])
        agent_payload = _dict(result_payload["agent_turn"])
        assert user_payload["kind"] == "user_message"
        assert user_payload["owner"] == "shared"
        assert user_payload["sender_participant_id"] == "user"
        assert agent_payload["kind"] == "agent_run"
        assert agent_payload["sender_participant_id"] == "agent"
        start_payload = _dict(
            stream_event_payload(
                sid,
                StreamEvent(kind=StreamKind.USER, turn=user_turn),
            )
        )
        start_turn = _dict(start_payload["turn"])
        assert start_turn["kind"] == "user_message"
        assert start_turn["owner"] == "shared"
        assert start_turn["sender_participant_id"] == "user"
        done_payload = _dict(
            stream_event_payload(
                sid,
                StreamEvent(
                    kind=StreamKind.DONE,
                    turn=agent_turn,
                    frame_id="frame-legacy",
                    stop_reason="complete",
                ),
            )
        )
        done_turn = _dict(done_payload["turn"])
        assert done_turn["kind"] == "agent_run"
        assert done_turn["owner"] == "shared"
        assert done_turn["sender_participant_id"] == "agent"
    finally:
        runtime.stop()


async def test_explicit_multi_participant_turn_serialization_filter_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    sid = ""
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        participants: list[dict[str, Any]] = [
            {"participant_id": "alice", "kind": "agent", "display_name": "Alice"},
            {"participant_id": "bob", "kind": "agent", "display_name": "Bob"},
        ]
        for participant in participants:
            status, _ = _request(
                base + "/participants",
                method="POST",
                token=info.token,
                payload=participant,
            )
            assert status == 201

        now = datetime.now(UTC)
        turns = [
            Turn(
                id=TurnId("t-user"),
                session_id=SessionId(sid),
                author=TurnAuthor.USER,
                text="hello",
                created_at=now,
                kind=TurnKind.USER_MESSAGE,
                owner=DynOwner.shared(),
                sender_participant_id="user",
                target_participant_id="alice",
                exchange_id="ex-1",
            ),
            Turn(
                id=TurnId("t-alice"),
                session_id=SessionId(sid),
                author=TurnAuthor.AGENT,
                text="hi alice",
                created_at=now,
                parent_id=TurnId("t-user"),
                frame_id="frame-alice",
                kind=TurnKind.AGENT_RUN,
                owner=DynOwner.participant("alice"),
                sender_participant_id="alice",
                target_participant_id="user",
                exchange_id="ex-1",
            ),
            Turn(
                id=TurnId("t-bob"),
                session_id=SessionId(sid),
                author=TurnAuthor.AGENT,
                text="hi bob",
                created_at=now,
                parent_id=TurnId("t-user"),
                frame_id="frame-bob",
                kind=TurnKind.AGENT_RUN,
                owner=DynOwner.participant("bob"),
                sender_participant_id="bob",
                target_participant_id="user",
                exchange_id="ex-1",
            ),
        ]
        assert runtime._archive_engine is not None
        store = ArchiveSessionStore(runtime._archive_engine)
        for turn in turns:
            await runtime._call_on_loop(store.append_turn(turn))

        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        by_id = {turn["id"]: turn for turn in history["turns"]}
        assert set(by_id) == {"t-user", "t-alice", "t-bob"}
        assert by_id["t-user"]["kind"] == "user_message"
        assert by_id["t-user"]["owner"] == "shared"
        assert by_id["t-user"]["sender_participant_id"] == "user"
        assert by_id["t-user"]["target_participant_id"] == "alice"
        assert by_id["t-user"]["exchange_id"] == "ex-1"
        assert by_id["t-alice"]["kind"] == "agent_run"
        assert by_id["t-alice"]["owner"] == "participant:alice"
        assert by_id["t-alice"]["sender_participant_id"] == "alice"
        assert by_id["t-alice"]["target_participant_id"] == "user"
        assert by_id["t-alice"]["exchange_id"] == "ex-1"
        assert by_id["t-bob"]["owner"] == "participant:bob"

        # Owner filtering: participant context sees shared + own private turns.
        status, alice_history = _request(
            base + "/history?participant_id=alice",
            token=info.token,
        )
        assert status == 200
        assert [turn["id"] for turn in alice_history["turns"]] == ["t-user", "t-alice"]
        status, bob_history = _request(
            base + "/history?participant_id=bob",
            token=info.token,
        )
        assert status == 200
        assert [turn["id"] for turn in bob_history["turns"]] == ["t-user", "t-bob"]
        status, shared_history = _request(base + "/history?owner=shared", token=info.token)
        assert status == 200
        assert [turn["id"] for turn in shared_history["turns"]] == ["t-user"]
        status, explicit_owner = _request(
            base + "/history?owner=participant:bob",
            token=info.token,
        )
        assert status == 200
        assert [turn["id"] for turn in explicit_owner["turns"]] == ["t-user", "t-bob"]
        status, missing = _request(
            base + "/history?participant_id=missing",
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "participant_not_found"
        status, conflict = _request(
            base + "/history?participant_id=alice&owner=shared",
            token=info.token,
        )
        assert status == 400
        status, invalid_owner = _request(
            base + "/history?owner=bogus",
            token=info.token,
        )
        assert status == 400

        # Line uses the same serialization and owner filtering.
        status, tip = _request(
            base + "/line",
            method="POST",
            token=info.token,
            payload={"tip": "t-alice"},
        )
        assert status == 200
        assert tip["tip"] == "t-alice"
        status, line = _request(base + "/line", token=info.token)
        assert status == 200
        assert [turn["id"] for turn in line["turns"]] == ["t-user", "t-alice"]
        assert line["turns"][1]["owner"] == "participant:alice"
        assert line["turns"][1]["target_participant_id"] == "user"
        assert line["turns"][1]["exchange_id"] == "ex-1"
        status, bob_line = _request(
            base + "/line?participant_id=bob",
            token=info.token,
        )
        assert status == 200
        assert [turn["id"] for turn in bob_line["turns"]] == ["t-user"]
        status, alice_line = _request(
            base + "/line?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert [turn["id"] for turn in alice_line["turns"]] == ["t-user", "t-alice"]

        # ChatResult / SSE payloads carry the same explicit fields.
        result_payload = _dict(
            _chat_result_payload(
                ChatResult(
                    user_turn=turns[0],
                    agent_turn=turns[1],
                    frame_id="frame-alice",
                )
            )
        )
        result_user = _dict(result_payload["user_turn"])
        result_agent = _dict(result_payload["agent_turn"])
        assert result_user["target_participant_id"] == "alice"
        assert result_user["exchange_id"] == "ex-1"
        assert result_agent["owner"] == "participant:alice"
        assert result_agent["sender_participant_id"] == "alice"
        start_payload = _dict(
            stream_event_payload(
                sid,
                StreamEvent(kind=StreamKind.USER, turn=turns[0]),
            )
        )
        start_turn = _dict(start_payload["turn"])
        assert start_turn["kind"] == "user_message"
        assert start_turn["target_participant_id"] == "alice"
        assert start_turn["exchange_id"] == "ex-1"
        done_payload = _dict(
            stream_event_payload(
                sid,
                StreamEvent(
                    kind=StreamKind.DONE,
                    turn=turns[1],
                    frame_id="frame-alice",
                    stop_reason="complete",
                ),
            )
        )
        done_turn = _dict(done_payload["turn"])
        assert done_turn["kind"] == "agent_run"
        assert done_turn["owner"] == "participant:alice"
        assert done_turn["sender_participant_id"] == "alice"
        assert done_turn["target_participant_id"] == "user"
        assert done_turn["exchange_id"] == "ex-1"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/history",
            token=reopened_info.token,
        )
        assert status == 200
        by_id = {turn["id"]: turn for turn in history["turns"]}
        assert by_id["t-user"]["exchange_id"] == "ex-1"
        assert by_id["t-user"]["target_participant_id"] == "alice"
        assert by_id["t-alice"]["owner"] == "participant:alice"
        assert by_id["t-alice"]["sender_participant_id"] == "alice"
        assert by_id["t-bob"]["target_participant_id"] == "user"
    finally:
        reopened.stop()
