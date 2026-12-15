"""tau: runtime agents API over AgentRuntime/AgentOrchestrator."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ResponderReply,
    StreamChunk,
)

from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import SCOPE_AGENTS_READ, ClientToken


class BlockingResponder:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.started.set()
        await self.release.wait()
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request_headers = dict(headers or {})
    if data is not None:
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(url, data=data, headers=request_headers, method=method)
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


async def test_agents_long_lived_lifecycle_and_inbox(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, created = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "long_lived",
                "role": "role-assistant",
                "task": "hello agent",
            },
        )
        assert status == 201
        agent_id = str(created["agent_id"])
        assert created["mode"] == "long_lived"

        status, listed = _request(info.api_url + "/api/v1/agents", headers=headers)
        assert status == 200
        agents = listed["agents"]
        assert isinstance(agents, list)
        assert any(isinstance(item, dict) and item.get("agent_id") == agent_id for item in agents)

        status, detail = _request(
            info.api_url + f"/api/v1/agents/{agent_id}",
            headers=headers,
        )
        assert status == 200
        assert detail["agent_id"] == agent_id

        status, waited = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 5000},
        )
        assert status == 200
        assert waited["pending"] is False
        result = waited["result"]
        assert isinstance(result, dict)
        assert result["text"]

        status, inbox = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/inbox",
            headers=headers,
        )
        assert status == 200
        assert inbox["inbox"]
        assert inbox["result"]["text"] == result["text"]  # type: ignore[index]

        status, stopped = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/stop",
            method="POST",
            headers=headers,
        )
        assert status == 200
        assert stopped["agent_id"] == agent_id
    finally:
        runtime.stop()


async def test_agents_subagent_and_reviewer(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, subagent = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "subagent",
                "role": "role-assistant",
                "task": "do sub task",
            },
        )
        assert status == 201
        assert subagent["mode"] == "subagent"
        assert subagent["status"] == "done"

        status, reviewer = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "reviewer",
                "role": "role-assistant",
                "task": "review target",
            },
        )
        assert status == 201
        assert reviewer["mode"] == "reviewer"
        assert reviewer["report"] is not None
    finally:
        runtime.stop()


async def test_agents_pending_wait_and_busy_send(tmp_path: Path) -> None:
    responder = BlockingResponder()
    runtime = Runtime(tmp_path, responder=responder)
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, created = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "long_lived",
                "role": "role-assistant",
                "task": "block",
            },
        )
        assert status == 201
        agent_id = str(created["agent_id"])
        await asyncio.wait_for(responder.started.wait(), timeout=2)

        status, pending = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 10},
        )
        assert status == 202
        assert pending["pending"] is True

        status, busy = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/send",
            method="POST",
            headers=headers,
            payload={"text": "while running"},
        )
        assert status == 409
        assert busy["code"] == "agent_busy"

        responder.release.set()
        status, done = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 5000},
        )
        assert status == 200
        assert done["pending"] is False
    finally:
        runtime.stop()


async def test_agents_scope_and_project_cwd_403(tmp_path: Path) -> None:
    reader_token = "reader-token"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader_token: ClientToken(
                client_id="reader",
                principal="user:reader",
                scopes=frozenset({SCOPE_AGENTS_READ}),
            )
        },
    )
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, denied = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=_headers(info, token=reader_token),
            payload={"mode": "long_lived", "role": "role-assistant", "task": "x"},
        )
        assert status == 403
        assert denied["code"] == "forbidden"

        status, denied = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "long_lived",
                "role": "role-assistant",
                "project": "other",
                "task": "x",
            },
        )
        assert status == 403
        assert denied["code"] == "policy_denied"

        status, denied = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={
                "mode": "long_lived",
                "role": "role-assistant",
                "cwd": str(Path.home().parent),
                "task": "x",
            },
        )
        assert status == 403
        assert denied["code"] == "policy_denied"

        status, unauthorized = _request(info.api_url + "/api/v1/agents")
        assert status == 401
        assert unauthorized["code"] == "unauthorized"
    finally:
        runtime.stop()
