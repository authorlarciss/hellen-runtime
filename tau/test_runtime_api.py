"""tau: runtime API health/capabilities/ready/lease."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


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


async def test_health_without_auth_and_capabilities_with_auth(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        status, health = _request(info.api_url + "/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["instance_id"] == info.instance_id
        assert health["api_version"] == info.api_version

        status, unauthorized = _request(info.api_url + "/api/v1/capabilities")
        assert status == 401
        assert unauthorized["code"] == "unauthorized"

        headers = {
            "Authorization": f"Bearer {info.token}",
            "X-Hellen-Api": "1",
        }
        status, capabilities = _request(info.api_url + "/api/v1/capabilities", headers=headers)
        assert status == 200
        assert capabilities["instance_id"] == info.instance_id
        assert capabilities["api_version"] == "1"
        caps = capabilities["capabilities"]
        assert isinstance(caps, list)
        assert "sessions.lease" in caps
    finally:
        runtime.stop()


async def test_ready_info_is_additive_and_preserves_old_fields(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert info.url.startswith("http://127.0.0.1:")
        assert info.token
        assert info.data_dir == tmp_path.resolve()
        assert info.api_url.startswith("http://127.0.0.1:")
        assert info.instance_id
        assert info.api_version == "1"
        assert "health" in info.capabilities
        assert "sessions.lease" in info.capabilities
        ready = ready_payload(info)
        assert ready["url"] == info.url
        assert ready["token"] == info.token
        assert ready["data_dir"] == str(info.data_dir)
        assert ready["api_url"] == info.api_url
        assert ready["instance_id"] == info.instance_id
        assert ready["api_version"] == "1"
        assert isinstance(ready["capabilities"], list)
    finally:
        runtime.stop()


async def test_lease_endpoint_conflict_maps_to_409(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        headers = {
            "Authorization": f"Bearer {info.token}",
            "X-Hellen-Api": "1",
        }
        url = info.api_url + "/api/v1/sessions/api-session/lease"
        status, acquired = _request(
            url,
            method="POST",
            headers=headers,
            payload={"owner_id": "client-1", "owner": "client", "ttl_seconds": 30},
        )
        assert status == 201
        lease = acquired["lease"]
        assert isinstance(lease, dict)
        lease_id = str(lease["lease_id"])

        status, busy = _request(
            url,
            method="POST",
            headers=headers,
            payload={"owner_id": "client-2", "owner": "client"},
        )
        assert status == 409
        assert busy["code"] == "session_busy"
        retry_after = busy["retry_after"]
        assert isinstance(retry_after, int)
        assert retry_after >= 1

        status, heartbeat = _request(
            url + "/heartbeat",
            method="POST",
            headers=headers,
            payload={"lease_id": lease_id, "ttl_seconds": 30},
        )
        assert status == 200
        assert heartbeat["lease"]["lease_id"] == lease_id  # type: ignore[index]

        status, released = _request(
            url + "?lease_id=" + lease_id,
            method="DELETE",
            headers=headers,
        )
        assert status == 200
        assert released["released"] is True

        status, lost = _request(
            url + "/heartbeat",
            method="POST",
            headers=headers,
            payload={"lease_id": lease_id},
        )
        assert status == 409
        assert lost["code"] == "lease_lost"
    finally:
        runtime.stop()


async def test_api_requires_api_version_header(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        status, payload = _request(
            info.api_url + "/api/v1/capabilities",
            headers={"Authorization": f"Bearer {info.token}"},
        )
        assert status == 400
        assert payload["code"] == "unsupported_api_version"
    finally:
        runtime.stop()
