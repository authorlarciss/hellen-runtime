"""tau: per-client tokens, scopes and bearer auth."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_AGENTS_READ,
    SCOPE_AGENTS_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
    RuntimeTokenRegistry,
)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    headers: dict[str, str] | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request_headers = dict(headers or {})
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
        request_headers.setdefault("X-Hellen-Api", "1")
    if data is not None:
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(url, data=data, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def test_client_token_scopes_and_master_compatibility(tmp_path: Path) -> None:
    reader = "token-reader"
    writer = "token-writer"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader: ClientToken(
                client_id="reader",
                principal="user:reader",
                scopes=frozenset({SCOPE_AGENTS_READ, SCOPE_SESSIONS_READ}),
            ),
            writer: ClientToken(
                client_id="writer",
                principal="user:writer",
                scopes=frozenset({SCOPE_AGENTS_WRITE, SCOPE_SESSIONS_WRITE}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, capabilities = _request(base + "/api/v1/capabilities", token=reader)
        assert status == 200
        assert capabilities["client_id"] == "reader"
        assert capabilities["principal"] == "user:reader"
        assert capabilities["scopes"] == sorted([SCOPE_AGENTS_READ, SCOPE_SESSIONS_READ])

        status, _ = _request(base + "/api/v1/agents", token=reader)
        assert status == 200
        status, forbidden = _request(
            base + "/api/v1/agents",
            method="POST",
            token=reader,
            payload={"mode": "long_lived", "role": "role-assistant", "task": "x"},
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        # Scope header must not elevate a client token.
        status, forbidden = _request(
            base + "/api/v1/agents",
            method="POST",
            token=reader,
            headers={"X-Hellen-Scopes": "agents.write"},
            payload={"mode": "long_lived", "role": "role-assistant", "task": "x"},
        )
        assert status == 403

        status, created = _request(
            base + "/api/v1/agents",
            method="POST",
            token=writer,
            payload={"mode": "long_lived", "role": "role-assistant", "task": "x"},
        )
        assert status == 201
        assert created["agent_id"]

        status, lease_forbidden = _request(
            base + "/api/v1/sessions/s1/lease",
            method="POST",
            token=reader,
            payload={"owner_id": "reader"},
        )
        assert status == 403
        status, lease = _request(
            base + "/api/v1/sessions/s1/lease",
            method="POST",
            token=writer,
            payload={"owner_id": "writer", "ttl_seconds": 30},
        )
        assert status == 201
        lease_payload = lease["lease"]
        assert isinstance(lease_payload, dict)
        assert lease_payload["lease_id"]

        # Master token remains full-access for shell compatibility.
        status, _ = _request(base + "/api/v1/capabilities", token=info.token)
        assert status == 200
        status, _ = _request(base + "/api/v1/agents", token=info.token)
        assert status == 200

        status, unauthorized = _request(base + "/api/v1/capabilities")
        assert status == 401
        assert unauthorized["code"] == "unauthorized"
        status, unauthorized = _request(base + "/api/v1/capabilities", token="wrong")
        assert status == 401
    finally:
        runtime.stop()


def test_token_registry_redacts_secrets_and_validates() -> None:
    registry = RuntimeTokenRegistry(
        "master-secret",
        {"client-secret": ClientToken("c", "user:c", frozenset({SCOPE_AGENTS_READ}))},
    )
    assert "secret" not in repr(registry)
    assert registry.resolve("master-secret") is registry.master
    assert registry.resolve("client-secret") is not None
    assert registry.resolve("wrong") is None
