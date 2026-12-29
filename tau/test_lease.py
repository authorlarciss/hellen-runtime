"""tau: SessionLeaseManager и 409/lease_lost ошибки."""

from __future__ import annotations

import pytest

from hellen_runtime.lease import (
    LeaseLostError,
    SessionBusyError,
    SessionLeaseManager,
)


async def test_acquire_busy_heartbeat_release() -> None:
    now = [0.0]
    manager = SessionLeaseManager(
        default_ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    lease = await manager.acquire("s1", "user-1", owner="client", ttl_seconds=10)
    assert lease.session_id == "s1"
    assert lease.owner == "client"

    with pytest.raises(SessionBusyError) as busy:
        await manager.acquire("s1", "user-2")
    assert busy.value.code == "session_busy"
    assert busy.value.http_status == 409
    assert busy.value.retry_after == 10

    now[0] = 5.0
    renewed = await manager.heartbeat("s1", lease.lease_id, ttl_seconds=10)
    assert renewed.heartbeat_at == 5.0
    assert renewed.expires_at == 15.0

    assert await manager.release("s1", lease.lease_id) is True
    with pytest.raises(LeaseLostError) as lost:
        await manager.heartbeat("s1", lease.lease_id)
    assert lost.value.code == "lease_lost"
    assert lost.value.http_status == 409


async def test_expired_lease_is_purged() -> None:
    now = [0.0]
    manager = SessionLeaseManager(default_ttl_seconds=5.0, clock=lambda: now[0])
    lease = await manager.acquire("s1", "owner", ttl_seconds=5)
    now[0] = 6.0
    assert await manager.status("s1") is None
    with pytest.raises(LeaseLostError):
        await manager.heartbeat("s1", lease.lease_id)
    assert (await manager.acquire("s1", "new-owner")).owner_id == "new-owner"


async def test_problem_payload_has_http_compatible_fields() -> None:
    now = [0.0]
    manager = SessionLeaseManager(default_ttl_seconds=1.0, clock=lambda: now[0])
    await manager.acquire("s1", "owner")
    with pytest.raises(SessionBusyError) as busy:
        await manager.acquire("s1", "other")
    problem = busy.value.to_problem()
    assert problem["code"] == "session_busy"
    assert problem["session_id"] == "s1"
    assert problem["retry_after"] == 1


async def test_parallel_participant_lanes_and_default_conflict() -> None:
    now = [0.0]
    manager = SessionLeaseManager(default_ttl_seconds=10.0, clock=lambda: now[0])

    default = await manager.acquire("s1", "user", owner="client")
    with pytest.raises(SessionBusyError):
        await manager.acquire("s1", "a", participant_id="p1")
    assert await manager.release("s1", default.lease_id)

    p1 = await manager.acquire("s1", "a", participant_id="p1")
    p2 = await manager.acquire("s1", "b", participant_id="p2")
    assert p1.lease_id != p2.lease_id
    assert p1.participant_id == "p1"
    assert p2.participant_id == "p2"

    assert await manager.status("s1", "p1") == p1
    assert await manager.status("s1", "p2") == p2
    assert await manager.status("s1") is None
    assert {lease.lease_id for lease in await manager.active_leases()} == {p1.lease_id, p2.lease_id}

    with pytest.raises(SessionBusyError):
        await manager.acquire("s1", "c", participant_id="p1")
    with pytest.raises(SessionBusyError):
        await manager.acquire("s1", "user")  # default conflicts with any lane


async def test_participant_heartbeat_release_isolation() -> None:
    now = [0.0]
    manager = SessionLeaseManager(default_ttl_seconds=10.0, clock=lambda: now[0])
    p1 = await manager.acquire("s1", "a", participant_id="p1")
    p2 = await manager.acquire("s1", "b", participant_id="p2")

    now[0] = 4.0
    renewed = await manager.heartbeat("s1", p1.lease_id, participant_id="p1", ttl_seconds=10)
    assert renewed.expires_at == 14.0
    assert renewed.participant_id == "p1"
    assert await manager.status("s1", "p1") == renewed
    assert await manager.status("s1", "p2") == p2

    with pytest.raises(LeaseLostError):
        await manager.heartbeat("s1", p1.lease_id, participant_id="p2")
    with pytest.raises(LeaseLostError):
        await manager.release("s1", p1.lease_id, participant_id="p2")

    assert await manager.release("s1", p1.lease_id, participant_id="p1") is True
    assert await manager.status("s1", "p1") is None
    assert await manager.status("s1", "p2") == p2
    assert [lease.lease_id for lease in await manager.active_leases()] == [p2.lease_id]


async def test_participant_id_validation_and_lane_after_release() -> None:
    manager = SessionLeaseManager()
    for bad in ("", " ", " p1", "p1 ", "p 1"):
        with pytest.raises(ValueError):
            await manager.acquire("s1", "a", participant_id=bad)

    p1 = await manager.acquire("s1", "a", participant_id="p1")
    await manager.release("s1", p1.lease_id, participant_id="p1")
    default = await manager.acquire("s1", "user")
    assert default.participant_id is None
