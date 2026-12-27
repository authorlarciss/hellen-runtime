"""tau: runtime compaction checkpoint API (ADR-0011)."""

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
        provider_id="compaction-recording",
        model="compaction-recording-1",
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


async def _create_session(tmp_path: Path, info: Any) -> str:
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
    participant_id: str,
    *,
    kind: str = "agent",
) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": participant_id,
            "kind": kind,
            "display_name": participant_id.title(),
        },
    )
    assert status == 201


async def _send(info: Any, base: str, text: str) -> dict[str, Any]:
    status, sent = _request(
        base + "/messages",
        method="POST",
        token=info.token,
        payload={"text": text},
    )
    assert status == 200
    return sent


async def _seed_two_exchanges(info: Any, base: str) -> list[str]:
    turn_ids: list[str] = []
    for text in ("one", "two"):
        sent = await _send(info, base, text)
        turn_ids.append(sent["user_turn"]["id"])
        turn_ids.append(sent["agent_turn"]["id"])
    return turn_ids


async def test_compaction_create_list_get_owner_validation_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=RecordingProvider())
    info = await runtime.start()
    try:
        assert "sessions.compactions" in info.capabilities
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "sessions.compactions" in caps["capabilities"]

        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        await _add_participant(info, sid, "carol")
        await _add_participant(info, sid, "user", kind="user")
        # Empty line cannot be compacted.
        status, empty_error = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={"text": "empty"},
        )
        assert status == 400
        assert empty_error["code"] == "bad_request"

        turn_ids = await _seed_two_exchanges(info, base)

        status, created = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={"prefix": 2, "text": "shared compaction"},
        )
        assert status == 201
        shared = created["checkpoint"]
        assert shared == created["compaction"]
        assert created["id"] == shared["id"]
        assert shared["owner"] == "shared"
        assert shared["participant_id"] is None
        assert shared["turn_ids"] == turn_ids[:2]
        assert shared["source_hash"]
        assert shared["snapshot"]["line_hash"] == shared["source_hash"]
        assert shared["snapshot"]["tip"] == turn_ids[1]
        assert shared["snapshot"]["context_mode"] == "dynamic"
        assert shared["source_hash"]
        assert shared["status"] == "active"
        assert shared["sealed"] is True
        assert shared["is_sealed"] is True
        assert shared["read_only"] is True
        assert shared["text"] == "shared compaction"
        assert shared["tip"] == turn_ids[1]
        assert shared["supersedes"] is None
        shared_id = shared["id"]

        status, alice_created = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": turn_ids,
                "owner": "participant:alice",
                "status": "sealed",
                "text": "alice compaction",
            },
        )
        assert status == 201
        alice = alice_created["checkpoint"]
        assert alice["owner"] == "participant:alice"
        assert alice["participant_id"] == "alice"
        assert alice["status"] == "sealed"
        assert alice["sealed"] is True
        assert alice["turn_ids"] == turn_ids

        status, bob_created = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": 4,
                "owner": "participant:bob",
                "text": "bob compaction",
                "sealed": False,
            },
        )
        assert status == 201
        bob = bob_created["checkpoint"]
        assert bob["owner"] == "participant:bob"
        assert bob["participant_id"] == "bob"
        assert bob["sealed"] is False
        assert bob["is_sealed"] is False

        status, superseding = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": [turn_ids[0], turn_ids[1]],
                "text": "shared compaction v2",
                "supersedes": shared_id,
                "status": "superseded",
            },
        )
        assert status == 201
        assert superseding["checkpoint"]["supersedes"] == shared_id
        assert superseding["checkpoint"]["status"] == "superseded"

        status, listed = _request(base + "/compactions", token=info.token)
        assert status == 200
        assert listed["compactions"] == listed["checkpoints"]
        assert listed["items"] == listed["compactions"]
        all_ids = {item["id"] for item in listed["compactions"]}
        assert {shared_id, alice["id"], bob["id"], superseding["checkpoint"]["id"]} <= all_ids

        status, shared_list = _request(
            base + "/compactions?owner=shared",
            token=info.token,
        )
        assert status == 200
        assert shared_list["owner"] == "shared"
        assert all(item["owner"] == "shared" for item in shared_list["compactions"])
        assert all(
            item["id"] != alice["id"] and item["id"] != bob["id"]
            for item in shared_list["compactions"]
        )
        status, alice_list = _request(
            base + "/compactions?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert [item["id"] for item in alice_list["compactions"]] == [alice["id"]]
        status, bob_list = _request(
            base + "/compactions?owner=participant:bob",
            token=info.token,
        )
        assert status == 200
        assert [item["id"] for item in bob_list["compactions"]] == [bob["id"]]

        status, single = _request(
            base + "/compactions/" + shared_id,
            token=info.token,
        )
        assert status == 200
        assert single["id"] == shared_id
        assert single["snapshot"] == shared["snapshot"]
        assert single["source_hash"] == shared["source_hash"]
        assert single["status"] == "active"
        assert single["sealed"] is True
        status, wrong_owner = _request(
            base + "/compactions/" + shared_id + "?owner=participant:alice",
            token=info.token,
        )
        assert status == 404
        assert wrong_owner["code"] == "compaction_not_found"
        status, missing_id = _request(
            base + "/compactions/cmp-missing",
            token=info.token,
        )
        assert status == 404
        assert missing_id["code"] == "compaction_not_found"

        # Write owner must be an existing active agent; shared remains ok.
        status, user_owner = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={"text": "user owner rejected", "owner": "participant:user"},
        )
        assert status == 400
        assert user_owner["code"] == "participant_not_agent"
        status, _ = _request(
            base + "/participants/carol",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200
        status, disabled_owner = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={"text": "disabled owner rejected", "owner": "participant:carol"},
        )
        assert status == 400
        assert disabled_owner["code"] == "participant_disabled"
        status, shared_owner = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": 2,
                "text": "explicit shared owner",
                "owner": "shared",
            },
        )
        assert status == 201
        assert shared_owner["checkpoint"]["owner"] == "shared"
        status, disabled_read = _request(
            base + "/compactions?owner=participant:carol",
            token=info.token,
        )
        assert status == 200
        assert disabled_read["compactions"] == []

        # Validation failures.
        invalid_payloads: list[dict[str, Any]] = [
            {},
            {"text": " "},
            {"text": "bad status", "status": "bogus"},
            {"text": "bad owner", "owner": "bogus"},
            {"text": "unknown field", "extra": 1},
            {"text": "bad prefix", "prefix": 0},
            {"text": "bad prefix", "prefix": 999},
            {"text": "bad prefix", "prefix": "two"},
            {"text": "bad prefix", "prefix": []},
            {"text": "bad prefix", "prefix": [turn_ids[2], turn_ids[3]]},
            {"text": "bad sealed", "sealed": "yes"},
            {"text": "unknown supersedes", "supersedes": "cmp-missing"},
            {
                "text": "cross owner supersedes",
                "supersedes": alice["id"],
            },
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                base + "/compactions",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, missing_owner = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "text": "missing owner",
                "owner": "participant:nobody",
            },
        )
        assert status == 404
        assert missing_owner["code"] == "participant_not_found"
        status, missing_list_owner = _request(
            base + "/compactions?owner=participant:nobody",
            token=info.token,
        )
        assert status == 404
        assert missing_list_owner["code"] == "participant_not_found"
        status, bad_list_owner = _request(
            base + "/compactions?owner=bogus",
            token=info.token,
        )
        assert status == 400

        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/compactions",
            token=info.token,
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        status, missing_session_create = _request(
            info.api_url + "/api/v1/sessions/missing/compactions",
            method="POST",
            token=info.token,
            payload={"text": "no session"},
        )
        assert status == 404
        assert missing_session_create["code"] == "session_not_found"
        status, missing_session_get = _request(
            info.api_url + "/api/v1/sessions/missing/compactions/" + shared_id,
            token=info.token,
        )
        assert status == 404
        assert missing_session_get["code"] == "session_not_found"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}/compactions"
        status, listed = _request(base, token=reopened_info.token)
        assert status == 200
        by_id = {item["id"]: item for item in listed["compactions"]}
        assert shared_id in by_id
        assert alice["id"] in by_id
        assert bob["id"] in by_id
        restored = by_id[shared_id]
        assert restored["owner"] == "shared"
        assert restored["turn_ids"] == turn_ids[:2]
        assert restored["source_hash"] == shared["source_hash"]
        assert restored["snapshot"] == shared["snapshot"]
        assert restored["status"] == "active"
        assert restored["sealed"] is True
        assert by_id[alice["id"]]["owner"] == "participant:alice"
        assert by_id[bob["id"]]["sealed"] is False
        status, single = _request(
            base + "/" + shared_id,
            token=reopened_info.token,
        )
        assert status == 200
        assert single["snapshot"] == shared["snapshot"]
        status, alice_list = _request(
            base + "?owner=participant:alice",
            token=reopened_info.token,
        )
        assert status == 200
        assert [item["id"] for item in alice_list["compactions"]] == [alice["id"]]
    finally:
        reopened.stop()


async def test_compaction_stale_and_active_context_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = RecordingProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        turn_ids = await _seed_two_exchanges(info, base)

        status, stale = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": 2,
                "text": "STALE-COMPACT",
                "status": "stale",
            },
        )
        assert status == 201
        assert stale["checkpoint"]["status"] == "stale"
        await _send(info, base, "after stale")
        stale_prompt = provider.requests[-1].prompt
        assert "STALE-COMPACT" not in stale_prompt
        assert "one" in stale_prompt

        status, active = _request(
            base + "/compactions",
            method="POST",
            token=info.token,
            payload={
                "prefix": [turn_ids[0], turn_ids[1]],
                "text": "ACTIVE-COMPACT",
                "status": "active",
            },
        )
        assert status == 201
        assert active["checkpoint"]["status"] == "active"
        await _send(info, base, "after active")
        active_prompt = provider.requests[-1].prompt
        assert "[compaction summary]: ACTIVE-COMPACT" in active_prompt
    finally:
        runtime.stop()
