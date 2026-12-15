"""tau: runtime AgentService persistence/reopen/stale running checkpoints."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.agent_store import AgentStore
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    AgentStatus,
    Session,
    SessionId,
    SessionProfile,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime.runtime import Runtime, RuntimeInfo

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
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


def _headers(info: RuntimeInfo) -> dict[str, str]:
    return {"Authorization": f"Bearer {info.token}", "X-Hellen-Api": "1"}


async def test_agent_lifecycle_persists_across_json_reopen(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, created = _request(
            info.api_url + "/api/v1/agents",
            method="POST",
            headers=headers,
            payload={"mode": "long_lived", "role": "role-assistant", "task": "first"},
        )
        assert status == 201
        agent_id = str(created["agent_id"])
        status, waited = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 5000},
        )
        assert status == 200
        assert waited["result"]["text"]

        status, sent = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/send",
            method="POST",
            headers=headers,
            payload={"text": "second"},
        )
        assert status == 202
        assert sent["pending"] is True
        status, waited = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 5000},
        )
        assert status == 200

        status, stopped = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/stop",
            method="POST",
            headers=headers,
        )
        assert status == 200
        assert stopped["status"] in {"done", "stopped"}
    finally:
        runtime.stop()

    reopened = Runtime(tmp_path)
    info2 = await reopened.start()
    try:
        headers = _headers(info2)
        status, listed = _request(info2.api_url + "/api/v1/agents", headers=headers)
        assert status == 200
        assert any(item["agent_id"] == agent_id for item in listed["agents"])
        status, detail = _request(
            info2.api_url + f"/api/v1/agents/{agent_id}",
            headers=headers,
        )
        assert status == 200
        assert detail["status"] == stopped["status"]
        assert detail["result"] is not None
        assert detail["created_at"] is not None
        assert detail["updated_at"] is not None
        status, inbox = _request(
            info2.api_url + f"/api/v1/agents/{agent_id}/inbox",
            headers=headers,
        )
        assert status == 200
        assert inbox["inbox"]
        assert inbox["result"] is not None
        status, waited = _request(
            info2.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 100},
        )
        assert status == 200
        assert waited["pending"] is False
    finally:
        reopened.stop()


async def test_stale_running_agent_marked_stopped_on_restart(tmp_path: Path) -> None:
    ledger_root = tmp_path / "ledger"
    storage = StorageResolver().make_json_storage(ledger_root)
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(storage))
    sessions = ArchiveSessionStore(engine)
    await sessions.ensure_schema()
    await sessions.create_session(
        Session(id=SessionId("parent-s"), role="role-assistant", cwd="/work", created_at=NOW)
    )
    await sessions.create_session(
        Session(
            id=SessionId("child-s"),
            role="role-assistant",
            cwd="/work",
            parent_session=SessionId("parent-s"),
            created_at=NOW,
        )
    )
    store = AgentStore(engine)
    await store.ensure_schema()
    await store.save_agent(
        AgentRecordData(
            agent_id="stale-agent",
            session_id=SessionId("child-s"),
            parent_session_id=SessionId("parent-s"),
            role_id="role-assistant",
            kind=AgentKind.LONG_LIVED,
            profile=SessionProfile(tools=("archive.read",)),
            project=None,
            cwd="/work",
            status=AgentStatus.RUNNING,
            inbox=({"agent_id": "stale-agent", "status": "running"},),
        )
    )

    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        headers = _headers(info)
        status, detail = _request(
            info.api_url + "/api/v1/agents/stale-agent",
            headers=headers,
        )
        assert status == 200
        assert detail["status"] == "stopped"
        assert detail["result"] is not None
        assert "interrupted" in str(detail["result"]["error"])
        status, inbox = _request(
            info.api_url + "/api/v1/agents/stale-agent/inbox",
            headers=headers,
        )
        assert status == 200
        assert any(
            isinstance(item, dict) and item.get("status") == "stopped" for item in inbox["inbox"]
        )
    finally:
        runtime.stop()

    # The interrupted state is persisted, not only in memory.
    storage2 = StorageResolver().make_json_storage(ledger_root)
    engine2 = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage2),
    )
    persisted = await AgentStore(engine2).get_agent("stale-agent")
    assert persisted is not None
    assert persisted.status is AgentStatus.STOPPED
    assert persisted.result is not None
    assert "interrupted" in (persisted.result.error or "")
