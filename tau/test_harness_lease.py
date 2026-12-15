"""tau: runtime SessionLeaseManager <-> harness ArchiveSessionLog."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_harness.psi.contracts.alpha import (
    ClientId,
    LeaseMismatchError,
    SessionId,
)
from hellen_harness.psi.contracts.alpha import (
    SessionBusyError as HarnessSessionBusyError,
)

from hellen_runtime.harness_lease import RuntimeLeaseBackend
from hellen_runtime.lease import SessionLeaseManager
from hellen_runtime.runtime import Runtime
from hellen_runtime.worker import RuntimeWorker


async def test_runtime_lease_blocks_harness_session_service(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    await runtime.start()
    try:
        assert runtime._agent is not None
        sessions = await runtime._agent.list_sessions()
        assert sessions
        session_id = sessions[0].id
        lease = await runtime.acquire_session_lease(
            str(session_id),
            "runtime-client",
            owner="client",
            ttl_seconds=30,
        )
        with pytest.raises(HarnessSessionBusyError):
            await runtime._agent.send(session_id, "blocked by runtime lease")
        await runtime.release_session_lease(str(session_id), lease.lease_id)
        result = await runtime._agent.send(session_id, "after release")
        assert result.agent_turn.text
    finally:
        runtime.stop()


async def test_harness_backend_heartbeat_updates_runtime_manager() -> None:
    worker = RuntimeWorker()
    worker.start()
    try:
        manager = SessionLeaseManager()
        backend = RuntimeLeaseBackend(manager, worker)
        now = datetime(2026, 1, 1, tzinfo=UTC)
        lease = await backend.acquire(
            SessionId("s-adapter"),
            client_id=ClientId("client-adapter"),
            host="test",
            pid=42,
            ttl_seconds=15,
            now=now,
        )
        assert lease.client_id == ClientId("client-adapter")
        assert lease.ttl_seconds == 15
        updated = await backend.heartbeat(
            SessionId("s-adapter"),
            client_id=ClientId("client-adapter"),
            now=now,
        )
        assert updated.heartbeat_at == now
        current = await worker.run(manager.status("s-adapter"))
        assert current is not None
        assert current.owner_id == "client-adapter"
        await backend.release(
            SessionId("s-adapter"),
            client_id=ClientId("client-adapter"),
            now=now,
        )
        with pytest.raises(LeaseMismatchError):
            await backend.heartbeat(
                SessionId("s-adapter"),
                client_id=ClientId("client-adapter"),
                now=now,
            )
    finally:
        worker.stop()
