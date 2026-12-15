"""tau: unified sessions/chat API over AgentRuntime."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import PolicySpec

from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import (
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


async def test_sessions_create_list_messages_history_steps(tmp_path: Path) -> None:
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
        assert created["session_id"] == session_id

        status, listed = _request(base + "/api/v1/sessions", token=info.token)
        assert status == 200
        sessions = listed["sessions"]
        assert isinstance(sessions, list)
        assert any(item["id"] == session_id for item in sessions if isinstance(item, dict))

        status, detail = _request(f"{base}/api/v1/sessions/{session_id}", token=info.token)
        assert status == 200
        assert detail["id"] == session_id
        assert "lease" in detail

        status, empty = _request(
            f"{base}/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert status == 200
        assert empty["turns"] == []

        status, sent = _request(
            f"{base}/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello runtime"},
        )
        assert status == 200
        user_turn = sent["user_turn"]
        agent_turn = sent["agent_turn"]
        assert isinstance(user_turn, dict)
        assert isinstance(agent_turn, dict)
        assert user_turn["text"] == "hello runtime"
        assert agent_turn["text"] == "echo: hello runtime"

        status, history = _request(
            f"{base}/api/v1/sessions/{session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        assert [item["text"] for item in turns] == ["hello runtime", "echo: hello runtime"]

        status, line = _request(f"{base}/api/v1/sessions/{session_id}/line", token=info.token)
        assert status == 200
        line_turns = line["turns"]
        assert isinstance(line_turns, list)
        assert len(line_turns) == 2
        status, read = _request(f"{base}/api/v1/sessions/{session_id}/read", token=info.token)
        assert status == 200
        read_turns = read["turns"]
        assert isinstance(read_turns, list)
        assert len(read_turns) == 2

        status, steps = _request(f"{base}/api/v1/sessions/{session_id}/steps", token=info.token)
        assert status == 200
        assert steps["steps"] == []

        status, missing = _request(
            f"{base}/api/v1/sessions/missing/history",
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "session_not_found"
    finally:
        runtime.stop()


async def test_sessions_approval_required_and_approval_id(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        await runtime._agent.put_policy(
            PolicySpec(
                id="policy-approval",
                role="role-assistant",
                actor=Actor.USER,
                allow=True,
                requires_approval=True,
            )
        )
        base = info.api_url
        status, required = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 409
        assert required["code"] == "approval_required"
        approval_id = required.get("approval_id")
        assert isinstance(approval_id, str)

        status, approved = _request(
            f"{base}/api/v1/approvals/{approval_id}/approve",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert approved["status"] == "approved"

        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "approval_id": approval_id,
            },
        )
        assert status == 201
        session_id = str(created["id"])

        status, sent = _request(
            f"{base}/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "with approval", "approval_id": approval_id},
        )
        assert status == 200
        agent_turn = sent["agent_turn"]
        assert isinstance(agent_turn, dict)
        assert agent_turn["text"] == "echo: with approval"
    finally:
        runtime.stop()


async def test_sessions_scopes_auth_and_errors(tmp_path: Path) -> None:
    reader = "sessions-reader"
    writer = "sessions-writer"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader: ClientToken(
                "reader",
                "user:reader",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
            writer: ClientToken(
                "writer",
                "user:writer",
                frozenset({SCOPE_SESSIONS_WRITE}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=writer,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])

        status, listed = _request(base + "/api/v1/sessions", token=reader)
        assert status == 200
        assert listed["sessions"]
        status, forbidden = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=reader,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, sent = _request(
            f"{base}/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=writer,
            payload={"text": "write only"},
        )
        assert status == 200
        agent_turn = sent["agent_turn"]
        assert isinstance(agent_turn, dict)
        assert agent_turn["text"]

        status, forbidden = _request(
            f"{base}/api/v1/sessions/{session_id}/history",
            token=writer,
        )
        assert status == 403

        status, unauthorized = _request(base + "/api/v1/sessions", token="wrong")
        assert status == 401
        status, unauthorized = _request(base + "/api/v1/sessions", token="")
        assert status == 401

        status, bad_role = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=writer,
            payload={"role": "missing-role", "cwd": str(tmp_path)},
        )
        assert status == 404
        assert bad_role["code"] == "role_not_found"

        status, bad_body = _request(
            f"{base}/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 400
    finally:
        runtime.stop()
