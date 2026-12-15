"""tau: sidecar поднимает три сервера и отдаёт один URL."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

import pytest

from hellen_runtime.lease import LeaseLostError, SessionBusyError
from hellen_runtime.runtime import Runtime


async def test_runtime_health_and_archive(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert info.url.startswith("http://127.0.0.1:")
        with urlopen(info.url + "health", timeout=5) as response:
            assert response.status == 200
            health = json.load(response)
        assert health["status"] == "ok"

        with urlopen(info.url + "api/v1/entities?limit=1", timeout=5) as response:
            assert response.status == 200
            payload = json.load(response)
        assert "entities" in payload

        with urlopen(info.url + "api/v1/entities?kind=session&limit=5", timeout=5) as response:
            sessions = json.load(response)
        assert sessions["entities"]
    finally:
        runtime.stop()


async def test_runtime_session_leases_use_worker(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        lease = await runtime.acquire_session_lease(
            "session-lease-test",
            "client-1",
            owner="client",
            ttl_seconds=30,
        )
        assert await runtime.session_lease("session-lease-test") is not None
        with pytest.raises(SessionBusyError) as busy:
            await runtime.acquire_session_lease("session-lease-test", "client-2")
        assert busy.value.http_status == 409
        renewed = await runtime.heartbeat_session_lease(
            "session-lease-test",
            lease.lease_id,
            ttl_seconds=30,
        )
        assert renewed.expires_at >= lease.expires_at
        assert await runtime.release_session_lease("session-lease-test", lease.lease_id)
        with pytest.raises(LeaseLostError):
            await runtime.heartbeat_session_lease("session-lease-test", lease.lease_id)
        assert info.url.startswith("http://127.0.0.1:")
    finally:
        runtime.stop()
