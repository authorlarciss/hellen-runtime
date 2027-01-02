"""tau: runtime session topics and session pinning API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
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


def _session_ids(payload: dict[str, Any]) -> list[str]:
    sessions = payload["sessions"]
    assert isinstance(sessions, list)
    return [str(item["id"]) for item in sessions]


async def _create_session(
    info: Any,
    tmp_path: Path,
    *,
    topic_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": "role-assistant",
        "cwd": str(tmp_path),
    }
    if topic_id is not None:
        payload["topic_id"] = topic_id
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload=payload,
    )
    assert status == 201, created
    return created


async def test_session_topics_crud_pin_move_filters_delete_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "sessions-reader"
    writer = "sessions-writer"
    restricted = "restricted-sessions"
    allowed = "allowed-sessions"
    client_tokens = {
        reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
        writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SESSIONS_WRITE}),
        ),
        restricted: ClientToken(
            "rs",
            "user:rs",
            frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
            archive_ids=frozenset({"arc-other"}),
        ),
        allowed: ClientToken(
            "as",
            "user:as",
            frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        base = info.api_url
        topics_url = base + "/api/v1/session-topics"
        sessions_url = base + "/api/v1/sessions"

        status, empty = _request(topics_url, token=reader)
        assert status == 200
        assert empty == {"topics": [], "count": 0}

        # Scope/auth/allowlist checks.
        status, forbidden = _request(
            topics_url,
            method="POST",
            token=reader,
            payload={"title": "Denied"},
        )
        assert status == 403
        status, forbidden = _request(topics_url, token=writer)
        assert status == 403
        status, unauthorized = _request(topics_url, token="bad-token")
        assert status == 401
        # Token archive allowlist applies to session archive topics.
        status, denied = _request(topics_url, token=restricted)
        assert status == 403
        assert denied["code"] == "forbidden"
        status, denied_post = _request(
            topics_url,
            method="POST",
            token=restricted,
            payload={"title": "Denied"},
        )
        assert status == 403

        # Create topics.
        status, work = _request(
            topics_url,
            method="POST",
            token=writer,
            payload={
                "title": "Work",
                "description": "Work notes",
                "icon": "folder",
                "color": "#112233",
                "order": 2,
                "pinned": False,
            },
        )
        assert status == 201, work
        work_id = str(work["id"])
        assert work["topic_id"] == work_id
        assert work["title"] == "Work"
        assert work["description"] == "Work notes"
        assert work["icon"] == "folder"
        assert work["color"] == "#112233"
        assert work["pinned"] is False
        assert work["pin_order"] is None
        assert work["order"] == 2
        assert isinstance(work["created_at"], str)
        assert isinstance(work["updated_at"], str)

        status, personal = _request(
            topics_url,
            method="POST",
            token=writer,
            payload={
                "topic_id": "topic-b",
                "title": "Personal",
                "pinned": True,
                "pin_order": 1,
                "order": 1,
            },
        )
        assert status == 201, personal
        assert personal["id"] == "topic-b"
        assert personal["pinned"] is True
        assert personal["pin_order"] == 1

        # Validation / conflicts.
        status, duplicate = _request(
            topics_url,
            method="POST",
            token=writer,
            payload={"topic_id": "topic-b", "title": "Dup"},
        )
        assert status == 409
        assert duplicate["code"] == "topic_conflict"
        for bad in (
            {},
            {"title": "   "},
            {"title": "X", "pinned": "yes"},
            {"title": "X", "pin_order": -1},
            {"title": "X", "pin_order": True},
            {"title": "X", "order": "one"},
            {"title": "X", "unknown": 1},
            {"title": "X", "topic_id": "unsorted"},
            {"id": "a", "topic_id": "b", "title": "X"},
        ):
            status, problem1 = _request(
                topics_url,
                method="POST",
                token=writer,
                payload=bad,
            )
            assert status == 400, bad
            assert problem1["code"] == "bad_request"

        status, listed = _request(topics_url, token=reader)
        assert status == 200
        items = listed["topics"]
        assert isinstance(items, list)
        assert [item["id"] for item in items] == ["topic-b", work_id]
        assert listed["count"] == 2

        status, got = _request(topics_url + f"/{work_id}", token=reader)
        assert status == 200
        assert got["id"] == work_id
        status, missing = _request(topics_url + "/missing-topic", token=reader)
        assert status == 404
        assert missing["code"] == "topic_not_found"

        # PATCH topic fields and validation.
        status, patched = _request(
            topics_url + f"/{work_id}",
            method="PATCH",
            token=writer,
            payload={
                "title": "Work Updated",
                "description": None,
                "pinned": True,
                "pin_order": 5,
            },
        )
        assert status == 200
        assert patched["title"] == "Work Updated"
        assert patched["description"] is None
        assert patched["pinned"] is True
        assert patched["pin_order"] == 5
        assert patched["created_at"] == work["created_at"]
        for bad_patch in (
            {},
            {"title": ""},
            {"pinned": "yes"},
            {"pin_order": -2},
            {"unknown": 1},
        ):
            status, problem2 = _request(
                topics_url + f"/{work_id}",
                method="PATCH",
                token=writer,
                payload=bad_patch,
            )
            assert status == 400, bad_patch
            assert problem2["code"] == "bad_request"

        # Topic pin/unpin endpoints.
        status, pinned = _request(
            topics_url + f"/{work_id}/pin",
            method="POST",
            token=writer,
            payload={"pin_order": 3},
        )
        assert status == 200
        assert pinned["pinned"] is True
        assert pinned["pin_order"] == 3
        status, unpinned = _request(
            topics_url + f"/{work_id}/unpin",
            method="POST",
            token=writer,
        )
        assert status == 200
        assert unpinned["pinned"] is False
        assert unpinned["pin_order"] is None
        status, auto_pinned = _request(
            topics_url + f"/{work_id}/pin",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert auto_pinned["pinned"] is True
        # Auto order is max peer pin order + 1 across topics.
        assert auto_pinned["pin_order"] == 2

        # Sessions: create default/unsorted, with topic, missing topic.
        plain = await _create_session(info, tmp_path)
        assert plain["topic_id"] is None
        assert plain["pinned"] is False
        assert plain["pin_order"] is None
        tied = await _create_session(info, tmp_path, topic_id=work_id)
        assert tied["topic_id"] == work_id
        status, missing_topic = _request(
            sessions_url,
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "topic_id": "missing-topic",
            },
        )
        assert status == 404
        assert missing_topic["code"] == "topic_not_found"

        # Session payload topic/pin fields and move endpoint.
        status, moved = _request(
            sessions_url + f"/{plain['id']}/topic",
            method="POST",
            token=writer,
            payload={"topic_id": work_id},
        )
        assert status == 200
        assert moved["topic_id"] == work_id
        status, moved_unsorted = _request(
            sessions_url + f"/{plain['id']}/topic",
            method="POST",
            token=writer,
            payload={"topic_id": "unsorted"},
        )
        assert status == 200
        assert moved_unsorted["topic_id"] is None
        status, moved_null = _request(
            sessions_url + f"/{plain['id']}/topic",
            method="POST",
            token=writer,
            payload={"topic_id": None},
        )
        assert status == 200
        assert moved_null["topic_id"] is None
        status, moved_back = _request(
            sessions_url + f"/{plain['id']}/topic",
            method="POST",
            token=writer,
            payload={"topic_id": work_id},
        )
        assert status == 200
        assert moved_back["topic_id"] == work_id
        for bad_move in (
            {},
            {"topic_id": ""},
            {"topic_id": "  "},
            {"topic_id": 1},
            {"topic_id": "missing-topic"},
            {"topic_id": None, "extra": 1},
        ):
            status, problem3 = _request(
                sessions_url + f"/{plain['id']}/topic",
                method="POST",
                token=writer,
                payload=bad_move,
            )
            assert status == (404 if bad_move == {"topic_id": "missing-topic"} else 400), bad_move
        status, missing_session = _request(
            sessions_url + "/missing-session/topic",
            method="POST",
            token=writer,
            payload={"topic_id": work_id},
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"

        # Session pin ordering, filter pinned=true/false, unpin.
        status, session_pin1 = _request(
            sessions_url + f"/{plain['id']}/pin",
            method="POST",
            token=writer,
            payload={"pin_order": 4},
        )
        assert status == 200
        assert session_pin1["pinned"] is True
        assert session_pin1["pin_order"] == 4
        assert session_pin1["topic_id"] == work_id
        status, session_pin2 = _request(
            sessions_url + f"/{tied['id']}/pin",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert session_pin2["pinned"] is True
        assert session_pin2["pin_order"] == 5
        status, pinned_filter = _request(
            sessions_url + f"?topic={work_id}&pinned=true",
            token=reader,
        )
        assert status == 200
        assert _session_ids(pinned_filter) == [plain["id"], tied["id"]]
        status, unpinned_filter = _request(
            sessions_url + f"?topic={work_id}&pinned=false",
            token=reader,
        )
        assert status == 200
        assert unpinned_filter["sessions"] == []
        status, unpinned = _request(
            sessions_url + f"/{plain['id']}/unpin",
            method="POST",
            token=writer,
        )
        assert status == 200
        assert unpinned["pinned"] is False
        assert unpinned["pin_order"] is None
        status, topic_filter = _request(
            sessions_url + f"?topic={work_id}",
            token=reader,
        )
        assert status == 200
        assert _session_ids(topic_filter) == [tied["id"], plain["id"]]
        status, unsorted_filter = _request(
            sessions_url + "?topic=unsorted",
            token=reader,
        )
        assert status == 200
        assert plain["id"] not in _session_ids(unsorted_filter)
        assert tied["id"] not in _session_ids(unsorted_filter)
        status, unknown_topic_filter = _request(
            sessions_url + "?topic=no-such-topic",
            token=reader,
        )
        assert status == 200
        assert unknown_topic_filter["sessions"] == []
        for bad_query in ("?pinned=maybe", "?pinned=true&pinned=false", "?topic= "):
            status, problem4 = _request(sessions_url + bad_query, token=reader)
            assert status == 400, bad_query
            assert problem4["code"] == "bad_request"

        # Delete topic moves sessions to unsorted, preserves pins, then 404.
        status, deleted = _request(
            topics_url + f"/{work_id}",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert deleted["id"] == work_id
        assert deleted["deleted"] is True
        status, gone = _request(topics_url + f"/{work_id}", token=reader)
        assert status == 404
        status, after_delete = _request(
            sessions_url + "?topic=unsorted",
            token=reader,
        )
        assert status == 200
        after_items = {item["id"]: item for item in after_delete["sessions"]}
        assert after_items[plain["id"]]["topic_id"] is None
        assert after_items[tied["id"]]["topic_id"] is None
        assert after_items[tied["id"]]["pinned"] is True
        assert after_items[tied["id"]]["pin_order"] == 5
        status, old_topic_filter = _request(
            sessions_url + f"?topic={work_id}",
            token=reader,
        )
        assert status == 200
        assert old_topic_filter["sessions"] == []

        # Wrong methods.
        for method, url in (
            ("DELETE", topics_url),
            ("PUT", topics_url + "/topic-b"),
            ("GET", topics_url + "/topic-b/pin"),
            ("GET", topics_url + "/topic-b/unpin"),
            ("GET", sessions_url + f"/{plain['id']}/topic"),
            ("GET", sessions_url + f"/{plain['id']}/pin"),
            ("GET", sessions_url + f"/{plain['id']}/unpin"),
        ):
            status, problem5 = _request(url, method=method, token=info.token)
            assert status == 405, (method, url)
            assert problem5["code"] == "method_not_allowed"
    finally:
        runtime.stop()

    # Reopen persists topics and session topic/pin state.
    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url
        status, topics = _request(base + "/api/v1/session-topics", token=reader)
        assert status == 200
        assert [item["id"] for item in topics["topics"]] == ["topic-b"]
        assert topics["topics"][0]["pinned"] is True
        status, sessions = _request(
            base + "/api/v1/sessions?topic=unsorted&pinned=true",
            token=reader,
        )
        assert status == 200
        assert tied["id"] in _session_ids(sessions)
        status, stored_topic = _request(
            base + "/api/v1/session-topics/topic-b",
            token=reader,
        )
        assert status == 200
        assert stored_topic["title"] == "Personal"
    finally:
        reopened.stop()
