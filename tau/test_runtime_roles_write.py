"""tau: role create/update API and scope validation."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ROLES_READ,
    SCOPE_ROLES_WRITE,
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


async def test_role_create_update_and_validation(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/roles",
            method="POST",
            token=info.token,
            payload={
                "id": "role-dev",
                "model": "echo",
                "tools": ["echo", "workspace.write"],
                "max_depth": 3,
                "interrupt": False,
                "budget_turns": 12,
                "budget_tokens": 3000,
                "persona": "developer",
                "cwd": "/work",
                "role_version": "1",
                "extends": "role-assistant",
            },
        )
        assert status == 201
        assert created["id"] == "role-dev"
        assert created["kind"] == "role"
        assert created["model"] == "echo"
        assert created["tools"] == ["echo", "workspace.write"]
        assert created["max_depth"] == 3
        assert created["interrupt"] is False
        assert created["budget_turns"] == 12
        assert created["budget_tokens"] == 3000
        assert created["persona"] == "developer"
        assert created["cwd"] == "/work"
        assert created["role_version"] == "1"
        assert created["extends"] == "role-assistant"
        initial_rev = created["rev"]
        assert isinstance(initial_rev, int)

        status, listed = _request(base + "/api/v1/roles", token=info.token)
        assert status == 200
        roles = listed["roles"]
        assert isinstance(roles, list)
        assert any(item["id"] == "role-dev" for item in roles if isinstance(item, dict))

        status, updated = _request(
            base + "/api/v1/roles/role-dev",
            method="PUT",
            token=info.token,
            payload={
                "id": "role-dev",
                "model": "echo-2",
                "tools": ["echo"],
                "max_depth": 1,
                "interrupt": True,
                "budget_turns": 5,
                "budget_tokens": 500,
                "persona": "updated",
                "cwd": "/new",
                "role_version": "2",
                "extends": None,
            },
        )
        assert status == 200
        assert updated["id"] == "role-dev"
        assert updated["model"] == "echo-2"
        assert updated["tools"] == ["echo"]
        assert updated["max_depth"] == 1
        assert updated["interrupt"] is True
        assert updated["budget_turns"] == 5
        assert updated["budget_tokens"] == 500
        assert updated["persona"] == "updated"
        assert updated["cwd"] == "/new"
        assert updated["role_version"] == "2"
        assert updated["extends"] is None
        updated_rev = updated["rev"]
        assert isinstance(updated_rev, int)
        assert updated_rev > initial_rev

        # PUT without body id uses path id; validation errors stay 400.
        status, path_only = _request(
            base + "/api/v1/roles/role-dev",
            method="PUT",
            token=info.token,
            payload={"model": "echo-3", "tools": []},
        )
        assert status == 200
        assert path_only["model"] == "echo-3"

        status, mismatch = _request(
            base + "/api/v1/roles/role-dev",
            method="PUT",
            token=info.token,
            payload={"id": "other", "model": "echo"},
        )
        assert status == 400
        assert mismatch["code"] == "id_mismatch"

        invalid_bodies: list[dict[str, object]] = [
            {"model": "echo"},
            {"id": "role-x"},
            {"id": "role-x", "model": "echo", "unknown": 1},
            {"id": "role-x", "model": "echo", "tools": "echo"},
            {"id": "role-x", "model": "echo", "tools": [""]},
            {"id": "role-x", "model": "echo", "max_depth": True},
            {"id": "role-x", "model": "echo", "max_depth": -1},
            {"id": "role-x", "model": "echo", "interrupt": "yes"},
            {"id": "role-x", "model": "echo", "budget_turns": 0},
            {"id": "role-x", "model": "echo", "budget_tokens": False},
            {"id": "role-x", "model": ""},
        ]
        for body in invalid_bodies:
            status, invalid = _request(
                base + "/api/v1/roles",
                method="POST",
                token=info.token,
                payload=body,
            )
            assert status == 400, body
            assert invalid["code"] == "bad_request"

        status, missing_model = _request(
            base + "/api/v1/roles/role-dev",
            method="PUT",
            token=info.token,
            payload={"tools": []},
        )
        assert status == 400
        assert missing_model["code"] == "bad_request"
    finally:
        runtime.stop()


async def test_roles_write_auth_and_scopes(tmp_path: Path) -> None:
    roles_reader = "roles-reader"
    sessions_reader = "sessions-reader"
    roles_writer = "roles-writer"
    sessions_writer = "sessions-writer"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            roles_reader: ClientToken("rr", "user:rr", frozenset({SCOPE_ROLES_READ})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
            roles_writer: ClientToken("rw", "user:rw", frozenset({SCOPE_ROLES_WRITE})),
            sessions_writer: ClientToken(
                "sw",
                "user:sw",
                frozenset({SCOPE_SESSIONS_WRITE}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, _ = _request(base + "/api/v1/roles", token=roles_reader)
        assert status == 200
        status, _ = _request(base + "/api/v1/roles", token=sessions_reader)
        assert status == 200
        status, forbidden = _request(base + "/api/v1/roles", token=roles_writer)
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, forbidden = _request(
            base + "/api/v1/roles",
            method="POST",
            token=roles_reader,
            payload={"id": "role-a", "model": "echo"},
        )
        assert status == 403
        status, forbidden = _request(
            base + "/api/v1/roles",
            method="POST",
            token=sessions_writer,
            payload={"id": "role-a", "model": "echo"},
        )
        assert status == 403

        status, created = _request(
            base + "/api/v1/roles",
            method="POST",
            token=roles_writer,
            payload={"id": "role-a", "model": "echo"},
        )
        assert status == 201
        assert created["id"] == "role-a"

        status, updated = _request(
            base + "/api/v1/roles/role-a",
            method="PUT",
            token=roles_writer,
            payload={"model": "echo-updated"},
        )
        assert status == 200
        assert updated["model"] == "echo-updated"

        status, forbidden = _request(
            base + "/api/v1/roles/role-a",
            method="PUT",
            token=roles_reader,
            payload={"model": "echo"},
        )
        assert status == 403

        status, unauthorized = _request(base + "/api/v1/roles", token="wrong")
        assert status == 401
    finally:
        runtime.stop()
