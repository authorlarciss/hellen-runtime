"""tau: role archive_policy API and character-policy sessions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.runtime import Runtime


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _policy(**overrides: Any) -> dict[str, Any]:
    policy: dict[str, Any] = {
        "character_id": "char-1",
        "character_ref": "characters/hero-1",
        "allowed_archive_ids": ["legacy", "arc-a"],
        "allowed_kinds": ["hellen.session.session", "hellen.notes.note"],
        "read_mode": "shared_related",
        "write_mode": "approval_only",
    }
    policy.update(overrides)
    return policy


async def test_role_archive_policy_crud_preserve_clear_validation_and_reopen(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url
        roles_url = base + "/api/v1/roles"
        policy = _policy()
        status, created = _request(
            roles_url,
            method="POST",
            token=info.token,
            payload={
                "id": "role-character",
                "model": "echo",
                "tools": ["echo", "archive"],
                "max_depth": 2,
                "persona": "character persona",
                "role_version": "2",
                "archive_policy": policy,
            },
        )
        assert status == 201, created
        assert created["archive_policy"] == policy

        status, detail = _request(
            roles_url + "/role-character",
            token=info.token,
        )
        assert status == 200
        assert detail["archive_policy"] == policy
        status, listed = _request(roles_url, token=info.token)
        assert status == 200
        by_id = {item["id"]: item for item in listed["roles"]}
        assert by_id["role-character"]["archive_policy"] == policy
        assert by_id["role-assistant"]["archive_policy"] is None

        # Update without archive_policy preserves existing policy.
        status, updated = _request(
            roles_url + "/role-character",
            method="PUT",
            token=info.token,
            payload={"model": "echo", "persona": "updated persona"},
        )
        assert status == 200
        assert updated["persona"] == "updated persona"
        assert updated["archive_policy"] == policy

        # Update policy object.
        changed_policy = _policy(
            character_id="char-2",
            allowed_archive_ids=["legacy"],
            allowed_kinds=[],
            read_mode="kind_filter",
            write_mode="edit_own",
        )
        status, updated_policy = _request(
            roles_url + "/role-character",
            method="PUT",
            token=info.token,
            payload={"model": "echo", "archive_policy": changed_policy},
        )
        assert status == 200
        assert updated_policy["archive_policy"] == changed_policy

        # Explicit null clears policy.
        status, cleared = _request(
            roles_url + "/role-character",
            method="PUT",
            token=info.token,
            payload={"model": "echo", "archive_policy": None},
        )
        assert status == 200
        assert cleared["archive_policy"] is None
        status, after_clear = _request(
            roles_url + "/role-character",
            token=info.token,
        )
        assert status == 200
        assert after_clear["archive_policy"] is None

        # Update omitting policy after clear keeps null.
        status, still_clear = _request(
            roles_url + "/role-character",
            method="PUT",
            token=info.token,
            payload={"model": "echo-2"},
        )
        assert status == 200
        assert still_clear["archive_policy"] is None

        # Invalid archive_policy payloads fail strictly 400.
        invalid_policies: list[Any] = [
            "bad",
            [],
            1,
            {"character_id": "char-1", "unknown": 1},
            {"character_id": "Char"},
            {"character_id": "char*"},
            {"character_id": "char id"},
            {"character_id": 123},
            {"character_ref": "Hero"},
            {"character_ref": "hero*"},
            {"character_ref": "hero id"},
            {"character_ref": 1},
            {"allowed_archive_ids": "legacy"},
            {"allowed_archive_ids": [1]},
            {"allowed_archive_ids": ["legacy", "legacy"]},
            {"allowed_archive_ids": ["legacy*"]},
            {"allowed_archive_ids": ["Legacy"]},
            {"allowed_archive_ids": ["legacy "]},
            {"allowed_kinds": "hellen.session.session"},
            {"allowed_kinds": ["hellen.session.session", "hellen.session.session"]},
            {"allowed_kinds": ["hellen.*"]},
            {"allowed_kinds": ["Hellen.session.session"]},
            {"read_mode": "read"},
            {"read_mode": "ALL"},
            {"read_mode": 1},
            {"write_mode": "write"},
            {"write_mode": "ALL"},
            {"write_mode": 1},
        ]
        for bad_policy in invalid_policies:
            status, problem = _request(
                roles_url,
                method="POST",
                token=info.token,
                payload={
                    "id": "role-invalid",
                    "model": "echo",
                    "archive_policy": bad_policy,
                },
            )
            assert status == 400, bad_policy
            assert problem["code"] == "bad_request"
            status, problem = _request(
                roles_url + "/role-character",
                method="PUT",
                token=info.token,
                payload={"model": "echo", "archive_policy": bad_policy},
            )
            assert status == 400, bad_policy
            assert problem["code"] == "bad_request"

        # Persist a policy role for reopen check.
        status, persisted = _request(
            roles_url,
            method="POST",
            token=info.token,
            payload={
                "id": "role-persist-policy",
                "model": "echo",
                "archive_policy": policy,
            },
        )
        assert status == 201
        assert persisted["archive_policy"] == policy
        status, missing = _request(roles_url + "/missing-role", token=info.token)
        assert status == 404
        assert missing["code"] == "role_not_found"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, roles = _request(
            reopened_info.api_url + "/api/v1/roles",
            token=reopened_info.token,
        )
        assert status == 200
        by_id = {item["id"]: item for item in roles["roles"]}
        assert by_id["role-persist-policy"]["archive_policy"] == policy
        assert by_id["role-assistant"]["archive_policy"] is None
        status, detail = _request(
            reopened_info.api_url + "/api/v1/roles/role-persist-policy",
            token=reopened_info.token,
        )
        assert status == 200
        assert detail["archive_policy"] == policy
    finally:
        reopened.stop()


async def test_character_role_no_cwd_session_profile_and_policy_survive_reopen(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    policy = _policy(
        character_id="hero",
        character_ref="characters/hero",
        allowed_archive_ids=["legacy"],
        allowed_kinds=["hellen.session.session"],
        read_mode="kind_filter",
        write_mode="append_clarification",
    )
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url
        status, role = _request(
            base + "/api/v1/roles",
            method="POST",
            token=info.token,
            payload={
                "id": "role-hero",
                "model": "echo",
                "tools": ["echo"],
                "archive_policy": policy,
            },
        )
        assert status == 201, role
        assert role["archive_policy"] == policy

        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-hero"},
        )
        assert status == 201, created
        sid = str(created["id"])
        assert created["cwd"] is None
        assert created["archive_policy"] == policy
        assert created["profile"]["archive_policy"] == policy

        status, detail = _request(base + f"/api/v1/sessions/{sid}", token=info.token)
        assert status == 200
        assert detail["profile"]["archive_policy"] == policy

        status, sent = _request(
            base + f"/api/v1/sessions/{sid}/messages",
            method="POST",
            token=info.token,
            payload={"text": "character hello"},
        )
        assert status == 200, sent
        assert sent["agent_turn"]["text"] == "echo: character hello"
        status, history = _request(
            base + f"/api/v1/sessions/{sid}/history",
            token=info.token,
        )
        assert status == 200
        assert history["profile"]["archive_policy"] == policy

        # Explicit profile archive_policy works and strict errors 400.
        explicit_policy = _policy(
            character_id="explicit-hero",
            read_mode="all",
            write_mode="all",
        )
        status, explicit = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "profile": {"archive_policy": explicit_policy},
            },
        )
        assert status == 201, explicit
        assert explicit["profile"]["archive_policy"] == explicit_policy
        assert explicit["archive_policy"] == explicit_policy
        status, bad_profile = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "profile": {"archive_policy": {"read_mode": "bad"}},
            },
        )
        assert status == 400
        assert bad_profile["code"] == "bad_request"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url
        status, role = _request(
            base + "/api/v1/roles/role-hero",
            token=reopened_info.token,
        )
        assert status == 200
        assert role["archive_policy"] == policy
        status, session = _request(
            base + f"/api/v1/sessions/{sid}",
            token=reopened_info.token,
        )
        assert status == 200
        assert session["cwd"] is None
        assert session["profile"]["archive_policy"] == policy
        assert session["archive_policy"] == policy
    finally:
        reopened.stop()
