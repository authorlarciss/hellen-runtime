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


async def test_runtime_backend_participant_lanes_status_heartbeat_release() -> None:
    from datetime import timedelta

    worker = RuntimeWorker()
    worker.start()
    try:
        manager = SessionLeaseManager(default_ttl_seconds=30.0)
        backend = RuntimeLeaseBackend(manager, worker)
        now = datetime(2026, 1, 1, tzinfo=UTC)
        later = now + timedelta(seconds=2)
        sid = SessionId("s-lanes")

        default = await backend.acquire(
            sid,
            client_id=ClientId("client-default"),
            host="host-default",
            pid=11,
            ttl_seconds=20,
            now=now,
        )
        assert default.participant_id is None
        status_default = await backend.status(sid)
        assert status_default is not None
        assert status_default.participant_id is None
        assert status_default.client_id == ClientId("client-default")
        assert status_default.host == "host-default"
        assert status_default.pid == 11
        assert status_default.ttl_seconds == 20

        with pytest.raises(HarnessSessionBusyError):
            await backend.acquire(
                sid,
                client_id=ClientId("client-alice"),
                host="host-a",
                pid=12,
                ttl_seconds=15,
                now=now,
                participant_id="alice",
            )
        await backend.release(
            sid,
            client_id=ClientId("client-default"),
            now=now,
        )
        assert await backend.status(sid) is None

        alice = await backend.acquire(
            sid,
            client_id=ClientId("client-alice"),
            host="host-a",
            pid=12,
            ttl_seconds=15,
            now=now,
            participant_id="alice",
        )
        bob = await backend.acquire(
            sid,
            client_id=ClientId("client-bob"),
            host="host-b",
            pid=13,
            ttl_seconds=25,
            now=now,
            participant_id="bob",
        )
        assert alice.participant_id == "alice"
        assert bob.participant_id == "bob"
        assert alice.client_id == ClientId("client-alice")
        assert alice.host == "host-a"
        assert alice.pid == 12
        assert alice.ttl_seconds == 15

        status_alice = await backend.status(sid, participant_id="alice")
        status_bob = await backend.status(sid, participant_id="bob")
        assert status_alice is not None and status_alice.participant_id == "alice"
        assert status_bob is not None and status_bob.participant_id == "bob"
        assert status_alice.client_id == ClientId("client-alice")
        assert status_alice.host == "host-a"
        assert status_alice.pid == 12
        assert status_alice.acquired_at == now
        assert status_alice.heartbeat_at == now
        assert await backend.status(sid) is None
        manager_alice = await worker.run(manager.status("s-lanes", participant_id="alice"))
        manager_bob = await worker.run(manager.status("s-lanes", participant_id="bob"))
        assert manager_alice is not None and manager_alice.participant_id == "alice"
        assert manager_bob is not None and manager_bob.participant_id == "bob"

        # Default conflicts with active lanes; same lane busy; other lanes coexist.
        with pytest.raises(HarnessSessionBusyError):
            await backend.acquire(
                sid,
                client_id=ClientId("client-default-2"),
                host="host",
                pid=14,
                ttl_seconds=20,
                now=now,
            )
        with pytest.raises(HarnessSessionBusyError):
            await backend.acquire(
                sid,
                client_id=ClientId("client-alice-2"),
                host="host",
                pid=14,
                ttl_seconds=20,
                now=now,
                participant_id="alice",
            )
        carol = await backend.acquire(
            sid,
            client_id=ClientId("client-carol"),
            host="host-c",
            pid=15,
            ttl_seconds=10,
            now=now,
            participant_id="carol",
        )
        assert carol.participant_id == "carol"

        # Wrong lane/default heartbeat and release are isolated.
        with pytest.raises(LeaseMismatchError):
            await backend.heartbeat(
                sid,
                client_id=ClientId("client-alice"),
                now=later,
                participant_id="bob",
            )
        with pytest.raises(LeaseMismatchError):
            await backend.heartbeat(
                sid,
                client_id=ClientId("client-alice"),
                now=later,
            )
        with pytest.raises(LeaseMismatchError):
            await backend.release(
                sid,
                client_id=ClientId("client-alice"),
                now=later,
                participant_id="bob",
            )
        renewed = await backend.heartbeat(
            sid,
            client_id=ClientId("client-alice"),
            now=later,
            participant_id="alice",
        )
        assert renewed.participant_id == "alice"
        assert renewed.heartbeat_at == later
        assert renewed.host == "host-a"
        assert renewed.pid == 12
        assert renewed.acquired_at == now
        assert renewed.ttl_seconds == 15
        status_renewed = await backend.status(sid, participant_id="alice")
        assert status_renewed is not None
        assert status_renewed.heartbeat_at == later
        assert status_renewed.participant_id == "alice"
        assert await backend.status(sid, participant_id="bob") == status_bob

        await backend.release(
            sid,
            client_id=ClientId("client-alice"),
            now=later,
            participant_id="alice",
        )
        assert await backend.status(sid, participant_id="alice") is None
        assert await backend.status(sid, participant_id="bob") is not None
        assert await backend.status(sid, participant_id="carol") is not None
        await backend.release(
            sid,
            client_id=ClientId("client-bob"),
            now=later,
            participant_id="bob",
        )
        await backend.release(
            sid,
            client_id=ClientId("client-carol"),
            now=later,
            participant_id="carol",
        )
        after = await backend.acquire(
            sid,
            client_id=ClientId("client-default"),
            host="host-default",
            pid=11,
            ttl_seconds=20,
            now=later,
        )
        assert after.participant_id is None
        await backend.release(
            sid,
            client_id=ClientId("client-default"),
            now=later,
        )
    finally:
        worker.stop()


async def test_runtime_backend_lanes_default_conflict_and_isolation() -> None:
    worker = RuntimeWorker()
    worker.start()
    try:
        manager = SessionLeaseManager(default_ttl_seconds=30.0)
        backend = RuntimeLeaseBackend(manager, worker)
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sid = SessionId("s-harness-log")
        default = await backend.acquire(
            sid,
            client_id=ClientId("default-client"),
            host="test",
            pid=1,
            ttl_seconds=20,
            now=now,
        )
        assert default.participant_id is None
        with pytest.raises(HarnessSessionBusyError):
            await backend.acquire(
                sid,
                client_id=ClientId("alice-client"),
                host="test",
                pid=2,
                ttl_seconds=20,
                now=now,
                participant_id="alice",
            )
        await backend.release(sid, client_id=ClientId("default-client"), now=now)
        alice = await backend.acquire(
            sid,
            client_id=ClientId("alice-client"),
            host="test",
            pid=2,
            ttl_seconds=20,
            now=now,
            participant_id="alice",
        )
        bob = await backend.acquire(
            sid,
            client_id=ClientId("bob-client"),
            host="test",
            pid=3,
            ttl_seconds=20,
            now=now,
            participant_id="bob",
        )
        assert alice.participant_id == "alice"
        assert bob.participant_id == "bob"
        status = await backend.status(sid, participant_id="alice")
        assert status is not None and status.participant_id == "alice"
        await backend.release(
            sid,
            client_id=ClientId("alice-client"),
            now=now,
            participant_id="alice",
        )
        status_bob = await backend.status(sid, participant_id="bob")
        assert status_bob is not None and status_bob.participant_id == "bob"
        await backend.release(
            sid,
            client_id=ClientId("bob-client"),
            now=now,
            participant_id="bob",
        )
    finally:
        worker.stop()
