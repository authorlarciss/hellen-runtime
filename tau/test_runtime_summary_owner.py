"""tau: runtime range/owner dyn summary API (ADR-0011)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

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


async def test_range_summary_roundtrip_owner_isolation_validation_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    first_turns: list[tuple[str, str]] = []
    try:
        sid = await _create_session(tmp_path, info)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        await _add_participant(info, sid, "carol")
        await _add_participant(info, sid, "user", kind="user")
        for text in ("one", "two"):
            status, sent = _request(
                base + "/messages",
                method="POST",
                token=info.token,
                payload={"text": text},
            )
            assert status == 200
            first_turns.append((sent["user_turn"]["id"], sent["agent_turn"]["id"]))

        start1, end1 = first_turns[0]
        start2, end2 = first_turns[1]
        status, created = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "shared range summary",
            },
        )
        assert status == 200
        shared = created["summary"]
        assert shared["owner"] == "shared"
        assert shared["status"] == "active"
        assert shared["start_turn_id"] == start1
        assert shared["end_turn_id"] == end1
        assert shared["covers_from"] == 0
        assert shared["covers_to"] == 1
        assert shared["text"] == "shared range summary"
        assert shared["author"] == "agent"
        assert shared["is_range"] is True
        shared_id = shared["id"]

        status, private_created = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start2,
                "end_turn_id": end2,
                "owner": "participant:alice",
                "text": "alice private summary",
                "status": "complete",
            },
        )
        assert status == 200
        alice_summary = private_created["summary"]
        assert alice_summary["owner"] == "participant:alice"
        assert alice_summary["participant_id"] == "alice"
        assert alice_summary["status"] == "complete"
        assert alice_summary["text"] == "alice private summary"

        status, superseding = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "shared range summary v2",
                "supersedes": shared_id,
                "status": "ok",
            },
        )
        assert status == 200
        assert superseding["summary"]["supersedes"] == shared_id
        assert superseding["summary"]["status"] == "ok"

        status, listed = _request(base + "/summaries", token=info.token)
        assert status == 200
        all_ids = {item["id"] for item in listed["summaries"]}
        assert {shared_id, alice_summary["id"]} <= all_ids
        assert len(listed["summaries"]) == 3

        status, shared_list = _request(
            base + "/summaries?owner=shared",
            token=info.token,
        )
        assert status == 200
        assert shared_list["owner"] == "shared"
        assert all(item["owner"] == "shared" for item in shared_list["summaries"])
        assert {item["id"] for item in shared_list["summaries"]} == {
            shared_id,
            superseding["summary"]["id"],
        }

        status, alice_list = _request(
            base + "/summaries?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert alice_list["owner"] == "participant:alice"
        assert [item["id"] for item in alice_list["summaries"]] == [alice_summary["id"]]
        assert all(item["text"] == "alice private summary" for item in alice_list["summaries"])

        status, bob_list = _request(
            base + "/summaries?owner=participant:bob",
            token=info.token,
        )
        assert status == 200
        assert bob_list["summaries"] == []

        # Validation and owner errors.
        invalid_payloads: list[dict[str, Any]] = [
            {},
            {"start_turn_id": start1, "end_turn_id": end1},
            {"start_turn_id": start1, "text": "missing end"},
            {"end_turn_id": end1, "text": "missing start"},
            {
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "bad status",
                "status": "bogus",
            },
            {
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "bad owner",
                "owner": "bogus",
            },
            {
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "unknown field",
                "extra": 1,
            },
            {
                "start_turn_id": "missing-turn",
                "end_turn_id": end1,
                "text": "bad range",
            },
            {
                "start_turn_id": end1,
                "end_turn_id": start1,
                "text": "reversed range",
            },
            {
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "unknown supersedes",
                "supersedes": "dyn-missing",
            },
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                base + "/summaries/range",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, missing_owner = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start2,
                "end_turn_id": end2,
                "text": "unknown owner",
                "owner": "participant:nobody",
            },
        )
        assert status == 404
        assert missing_owner["code"] == "participant_not_found"
        status, missing_list_owner = _request(
            base + "/summaries?owner=participant:nobody",
            token=info.token,
        )
        assert status == 404
        assert missing_list_owner["code"] == "participant_not_found"
        status, bad_list_owner = _request(
            base + "/summaries?owner=bogus",
            token=info.token,
        )
        assert status == 400

        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/summaries",
            token=info.token,
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        status, missing_session_write = _request(
            info.api_url + "/api/v1/sessions/missing/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "no session",
            },
        )
        assert status == 404
        assert missing_session_write["code"] == "session_not_found"

        # Write owner must be an existing active agent; shared remains allowed.
        status, user_owner = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "user owner rejected",
                "owner": "participant:user",
            },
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
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start1,
                "end_turn_id": end1,
                "text": "disabled owner rejected",
                "owner": "participant:carol",
            },
        )
        assert status == 400
        assert disabled_owner["code"] == "participant_disabled"
        status, shared_owner = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start2,
                "end_turn_id": end2,
                "text": "explicit shared owner",
                "owner": "shared",
            },
        )
        assert status == 200
        assert shared_owner["summary"]["owner"] == "shared"
        # Read filter remains lenient for disabled participant owners.
        status, disabled_read = _request(
            base + "/summaries?owner=participant:carol",
            token=info.token,
        )
        assert status == 200
        assert disabled_read["summaries"] == []

        # Cross-owner supersedes rejected.
        status, cross_supersedes = _request(
            base + "/summaries/range",
            method="POST",
            token=info.token,
            payload={
                "start_turn_id": start2,
                "end_turn_id": end2,
                "owner": "participant:bob",
                "text": "cross supersede",
                "supersedes": alice_summary["id"],
            },
        )
        assert status == 400
        assert cross_supersedes["code"] == "bad_request"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}/summaries"
        status, all_after = _request(base, token=reopened_info.token)
        assert status == 200
        by_id = {item["id"]: item for item in all_after["summaries"]}
        assert shared_id in by_id
        assert alice_summary["id"] in by_id
        assert by_id[shared_id]["owner"] == "shared"
        assert by_id[shared_id]["text"] == "shared range summary"
        assert by_id[alice_summary["id"]]["owner"] == "participant:alice"
        status, alice_after = _request(
            base + "?owner=participant:alice",
            token=reopened_info.token,
        )
        assert status == 200
        assert [item["id"] for item in alice_after["summaries"]] == [alice_summary["id"]]
    finally:
        reopened.stop()
