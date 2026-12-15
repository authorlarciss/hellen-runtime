"""tau: roles, line tip and range-summaries runtime endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import RoleSpec

from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import (
    SCOPE_AGENTS_READ,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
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


def _headers(info: RuntimeInfo, token: str | None = None) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token or info.token}",
        "X-Hellen-Api": "1",
    }


async def test_roles_entities_and_canonical_fields(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(
                id="role-dev",
                model="echo",
                tools=("echo", "workspace.write"),
                max_depth=2,
                budget_turns=7,
                budget_tokens=900,
                persona="developer",
                cwd="/work",
                role_version="2",
                extends="role-assistant",
            )
        )
        status, payload = _request(info.api_url + "/api/v1/roles", token=info.token)
        assert status == 200
        roles = payload["roles"]
        assert isinstance(roles, list)
        by_id = {item["id"]: item for item in roles if isinstance(item, dict)}
        assert "role-assistant" in by_id
        dev = by_id["role-dev"]
        assert dev["kind"] == "role"
        assert dev["address"].startswith("hellen://axis/entity/")
        assert dev["rev"] >= 0
        assert dev["model"] == "echo"
        assert dev["tools"] == ["echo", "workspace.write"]
        assert dev["max_depth"] == 2
        assert dev["interrupt"] is True
        assert dev["budget_turns"] == 7
        assert dev["budget_tokens"] == 900
        assert dev["persona"] == "developer"
        assert dev["cwd"] == "/work"
        assert dev["role_version"] == "2"
        assert dev["extends"] == "role-assistant"
        facets = dev["facets"]
        assert isinstance(facets, dict)
        assert facets["model"][0]["value"] == "echo"
        assert facets["tool"][0]["value"] == "echo"
    finally:
        runtime.stop()


async def test_roles_and_line_scopes_auth(tmp_path: Path) -> None:
    reader = "roles-reader"
    agents_reader = "agents-reader"
    writer = "sessions-writer"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader: ClientToken("reader", "user:reader", frozenset({SCOPE_SESSIONS_READ})),
            agents_reader: ClientToken(
                "agents",
                "user:agents",
                frozenset({SCOPE_AGENTS_READ}),
            ),
            writer: ClientToken("writer", "user:writer", frozenset({SCOPE_SESSIONS_WRITE})),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, roles = _request(base + "/api/v1/roles", token=reader)
        assert status == 200
        assert roles["roles"]

        status, forbidden = _request(base + "/api/v1/roles", token=agents_reader)
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, unauthorized = _request(base + "/api/v1/roles", token="wrong")
        assert status == 401

        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=writer,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        status, forbidden = _request(
            f"{base}/api/v1/sessions/{session_id}/line",
            method="POST",
            token=reader,
            payload={"tip": "anything"},
        )
        assert status == 403

        status, missing = _request(
            f"{base}/api/v1/sessions/{session_id}/line",
            method="POST",
            token=writer,
            payload={"tip": "missing-turn"},
        )
        assert status == 404
        assert missing["code"] == "turn_not_found"
    finally:
        runtime.stop()


async def test_line_tip_and_range_summaries(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        status, sent = _request(
            f"{base}/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "one"},
        )
        assert status == 200
        user_turn = sent["user_turn"]
        agent_turn = sent["agent_turn"]
        assert isinstance(user_turn, dict)
        assert isinstance(agent_turn, dict)
        user_id = str(user_turn["id"])
        agent_id = str(agent_turn["id"])

        status, line = _request(f"{base}/api/v1/sessions/{session_id}/line", token=info.token)
        assert status == 200
        assert line["tip"] == agent_id
        assert line["turn_ids"] == [user_id, agent_id]

        # Switch line tip to an earlier turn (legacy UI /line {tip}).
        status, switched = _request(
            f"{base}/api/v1/sessions/{session_id}/line",
            method="POST",
            token=info.token,
            payload={"tip": user_id},
        )
        assert status == 200
        assert switched["tip"] == user_id
        status, replay = _request(f"{base}/api/v1/sessions/{session_id}/line", token=info.token)
        assert status == 200
        assert replay["tip"] == user_id
        assert replay["turn_ids"] == [user_id]

        # Restore latest tip for a contiguous range summary.
        status, restored = _request(
            f"{base}/api/v1/sessions/{session_id}/line",
            method="POST",
            token=info.token,
            payload={"turn_id": agent_id},
        )
        assert status == 200
        assert restored["tip"] == agent_id

        status, created_summary = _request(
            f"{base}/api/v1/sessions/{session_id}/range-summaries",
            method="POST",
            token=info.token,
            payload={"turns": [user_id, agent_id], "ratio": 0.5},
        )
        assert status == 200
        summary = created_summary["summary"]
        assert isinstance(summary, dict)
        summary_id = str(summary["id"])
        assert summary["turns"] == [user_id, agent_id]
        assert summary["ratio"] == 0.5
        assert summary["text"]
        assert summary["orphaned"] is False
        assert summary["source_session"] == session_id

        status, listed = _request(
            f"{base}/api/v1/sessions/{session_id}/range-summaries",
            token=info.token,
        )
        assert status == 200
        summaries = listed["summaries"]
        assert isinstance(summaries, list)
        assert any(item["id"] == summary_id for item in summaries if isinstance(item, dict))

        status, alias_summary = _request(
            f"{base}/api/v1/sessions/{session_id}/range-summaries",
            method="POST",
            token=info.token,
            payload={"turn_ids": [user_id, agent_id], "ratio": 0.25},
        )
        assert status == 200
        alias_payload = alias_summary["summary"]
        assert isinstance(alias_payload, dict)
        assert alias_payload["ratio"] == 0.25

        status, bad_ratio = _request(
            f"{base}/api/v1/sessions/{session_id}/range-summaries",
            method="POST",
            token=info.token,
            payload={"turns": [user_id], "ratio": 2},
        )
        assert status == 400
        status, bad_turns = _request(
            f"{base}/api/v1/sessions/{session_id}/range-summaries",
            method="POST",
            token=info.token,
            payload={"turns": ["missing"], "ratio": 0.5},
        )
        assert status == 400
        status, missing_session = _request(
            f"{base}/api/v1/sessions/missing/range-summaries",
            method="POST",
            token=info.token,
            payload={"turns": [user_id], "ratio": 0.5},
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
    finally:
        runtime.stop()
