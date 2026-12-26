"""tau: session participants API over harness Participant store (ADR-0011)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.runtime import Runtime


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG"):
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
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


async def _create_session(
    info: Any,
    tmp_path: Path,
    *,
    participants: list[dict[str, object]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, object] = {"role": "role-assistant", "cwd": str(tmp_path)}
    if participants is not None:
        payload["participants"] = participants
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload=payload,
    )
    assert status == 201
    return created


async def test_legacy_implicit_user_and_explicit_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert "sessions.participants" in info.capabilities
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "sessions.participants" in caps["capabilities"]
        created = await _create_session(info, tmp_path)
        sid = str(created["id"])
        assert created["participants"] == []
        base = info.api_url + f"/api/v1/sessions/{sid}"

        status, listed = _request(base + "/participants", token=info.token)
        assert status == 200
        assert listed["session_id"] == sid
        assert listed["participants"] == listed["items"]
        assert len(listed["participants"]) == 1
        user = listed["participants"][0]
        assert user["participant_id"] == "user"
        assert user["id"] == "user"
        assert user["session_id"] == sid
        assert user["kind"] == "user"
        assert user["display_name"] == "User"
        assert user["role_id"] is None
        assert user["profile_key"] is None
        assert user["status"] == "active"
        assert user["is_active"] is True
        assert user["implicit"] is True
        assert user["metadata"] == {}

        status, implicit = _request(base + "/participants/user", token=info.token)
        assert status == 200
        assert implicit["participant_id"] == "user"
        assert implicit["implicit"] is True
        assert implicit["participant"]["participant_id"] == "user"

        status, no_implicit = _request(
            base + "/participants?include_implicit=false",
            token=info.token,
        )
        assert status == 200
        assert no_implicit["participants"] == []
        status, bad_implicit = _request(
            base + "/participants?include_implicit=maybe",
            token=info.token,
        )
        assert status == 400

        status, added = _request(
            base + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "alice",
                "kind": "agent",
                "display_name": "Alice",
                "role_id": "role-assistant",
                "profile_key": "profile-1",
                "metadata": {"team": "core", "api_key": "super-secret"},
            },
        )
        assert status == 201
        assert added["participant_id"] == "alice"
        assert added["implicit"] is False
        assert added["role_id"] == "role-assistant"
        assert added["profile_key"] == "profile-1"
        assert added["metadata"] == {"team": "core", "api_key": "<redacted>"}
        assert "super-secret" not in json.dumps(added)

        # Explicit participant list wins; legacy implicit user disappears.
        status, listed = _request(base + "/participants", token=info.token)
        assert status == 200
        assert [item["participant_id"] for item in listed["participants"]] == ["alice"]
        assert listed["participants"][0]["implicit"] is False
        status, missing_user = _request(base + "/participants/user", token=info.token)
        assert status == 404

        # Session create supports participants passthrough.
        status, created2 = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "participants": [
                    {
                        "participant_id": "bob",
                        "kind": "agent",
                        "display_name": "Bob",
                        "metadata": {"team": "ops", "token": "secret-token"},
                    },
                    {
                        "participant_id": "user",
                        "kind": "user",
                        "display_name": "Explicit User",
                        "role_id": None,
                    },
                ],
            },
        )
        assert status == 201
        assert [item["participant_id"] for item in created2["participants"]] == [
            "bob",
            "user",
        ]
        assert created2["participants"][0]["metadata"]["token"] == "<redacted>"
        status, listed2 = _request(
            info.api_url + f"/api/v1/sessions/{created2['id']}/participants",
            token=info.token,
        )
        assert status == 200
        assert [item["participant_id"] for item in listed2["participants"]] == [
            "bob",
            "user",
        ]
    finally:
        runtime.stop()


async def test_add_update_status_metadata_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        sid = str((await _create_session(info, tmp_path))["id"])
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, added = _request(
            base + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "worker-1",
                "kind": "agent",
                "display_name": "Worker One",
                "metadata": {"team": "core"},
            },
        )
        assert status == 201
        assert added["status"] == "active"

        status, patched = _request(
            base + "/participants/worker-1",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200
        assert patched["status"] == "disabled"
        assert patched["is_active"] is False
        assert patched["metadata"] == {"team": "core"}

        status, put = _request(
            base + "/participants/worker-1",
            method="PUT",
            token=info.token,
            payload={"status": "active", "metadata": {"team": "new", "password": "pw"}},
        )
        assert status == 200
        assert put["status"] == "active"
        assert put["metadata"] == {"team": "new", "password": "<redacted>"}
        assert "pw" not in json.dumps(put)

        status, metadata_only = _request(
            base + "/participants/worker-1",
            method="PATCH",
            token=info.token,
            payload={"metadata": {"team": "meta-only"}},
        )
        assert status == 200
        assert metadata_only["metadata"] == {"team": "meta-only"}

        status, single = _request(base + "/participants/worker-1", token=info.token)
        assert status == 200
        assert single["participant_id"] == "worker-1"
        assert single["status"] == "active"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, listed = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/participants",
            token=reopened_info.token,
        )
        assert status == 200
        assert len(listed["participants"]) == 1
        item = listed["participants"][0]
        assert item["participant_id"] == "worker-1"
        assert item["status"] == "active"
        assert item["metadata"] == {"team": "meta-only"}
        assert item["implicit"] is False
    finally:
        reopened.stop()


async def test_participant_validation_ownership_duplicate_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        first = str((await _create_session(info, tmp_path))["id"])
        second = str((await _create_session(info, tmp_path))["id"])
        base_first = info.api_url + f"/api/v1/sessions/{first}"
        base_second = info.api_url + f"/api/v1/sessions/{second}"

        status, added = _request(
            base_first + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "shared-id",
                "kind": "agent",
                "display_name": "First",
            },
        )
        assert status == 201
        status, duplicate = _request(
            base_first + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "shared-id",
                "kind": "agent",
                "display_name": "Duplicate",
            },
        )
        assert status == 409
        assert duplicate["code"] == "participant_exists"

        # Same participant_id in another session is allowed; owner path scopes reads/updates.
        status, other = _request(
            base_second + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "shared-id",
                "kind": "agent",
                "display_name": "Second",
            },
        )
        assert status == 201
        status, missing = _request(
            base_second + "/participants/first-only",
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "participant_not_found"
        status, missing_patch = _request(
            base_second + "/participants/first-only",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 404

        status, unknown_session = _request(
            info.api_url + "/api/v1/sessions/no-such-session/participants",
            token=info.token,
        )
        assert status == 404

        invalid_payloads: list[dict[str, object]] = [
            {},
            {"participant_id": "p1", "kind": "agent"},
            {"participant_id": "p1", "display_name": "P"},
            {"participant_id": "p1", "kind": "bogus", "display_name": "P"},
            {"participant_id": "bad id", "kind": "agent", "display_name": "P"},
            {"participant_id": "p1", "kind": "agent", "display_name": "P", "status": "bad"},
            {"participant_id": "p1", "kind": "agent", "display_name": "P", "unknown": 1},
            {
                "participant_id": "p1",
                "kind": "agent",
                "display_name": "P",
                "metadata": ["not", "an", "object"],
            },
            {
                "participant_id": "p1",
                "kind": "agent",
                "display_name": "P",
                "session_id": "other-session",
            },
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                base_first + "/participants",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, bad_status = _request(
            base_first + "/participants/shared-id",
            method="PATCH",
            token=info.token,
            payload={"status": "bogus"},
        )
        assert status == 400
        status, empty_patch = _request(
            base_first + "/participants/shared-id",
            method="PATCH",
            token=info.token,
            payload={},
        )
        assert status == 400
        status, unknown_patch = _request(
            base_first + "/participants/shared-id",
            method="PATCH",
            token=info.token,
            payload={"display_name": "Nope"},
        )
        assert status == 400
        status, implicit_patch = _request(
            base_first + "/participants/user",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 404

        # Session-create participant validation rejects duplicate/invalid before create.
        status, duplicate_create = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "participants": [
                    {"participant_id": "dup", "kind": "agent", "display_name": "A"},
                    {"participant_id": "dup", "kind": "agent", "display_name": "B"},
                ],
            },
        )
        assert status == 409
        status, bad_create = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "participants": "not-a-list",
            },
        )
        assert status == 400
    finally:
        runtime.stop()


async def test_update_participant_uses_public_harness_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    import hellen_harness.psi.core as harness_core

    import hellen_runtime.sessions as runtime_sessions

    # Private archive helper and runtime-side redaction implementation are gone.
    for removed in (
        "_update_participant_fields",
        "_safe_participant_metadata",
        "_safe_participant_metadata_value",
        "_SENSITIVE_METADATA_PARTS",
    ):
        assert not hasattr(runtime_sessions, removed)

    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    sid = ""
    try:
        sid = str((await _create_session(info, tmp_path))["id"])
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, _ = _request(
            base + "/participants",
            method="POST",
            token=info.token,
            payload={
                "participant_id": "worker",
                "kind": "agent",
                "display_name": "Worker",
            },
        )
        assert status == 201
        assert runtime._agent is not None
        calls: list[tuple[object, ...]] = []
        original = harness_core.AgentRuntime.update_participant

        async def recorded(
            self: Any,
            session_id: Any,
            participant_id: str,
            status: Any = None,
            metadata: Any = None,
        ) -> Any:
            calls.append((session_id, participant_id, status, metadata))
            return await original(
                self,
                session_id,
                participant_id,
                status=status,
                metadata=metadata,
            )

        monkeypatch.setattr(
            harness_core.AgentRuntime,
            "update_participant",
            recorded,
        )
        status, updated = _request(
            base + "/participants/worker",
            method="PATCH",
            token=info.token,
            payload={
                "metadata": {
                    "team": "core",
                    "api_key": "runtime-secret",
                    "nested": {"auth_token": "nested-secret", "note": "ok"},
                }
            },
        )
        assert status == 200
        assert calls
        assert calls[-1][1] == "worker"
        passed_metadata = calls[-1][3]
        assert isinstance(passed_metadata, dict)
        assert passed_metadata["api_key"] == "runtime-secret"
        assert updated["metadata"] == {
            "team": "core",
            "api_key": "<redacted>",
            "nested": {"auth_token": "<redacted>", "note": "ok"},
        }
        assert "runtime-secret" not in json.dumps(updated)
        assert "nested-secret" not in json.dumps(updated)

        status, invalid = _request(
            base + "/participants/worker",
            method="PATCH",
            token=info.token,
            payload={"metadata": ["not", "an", "object"]},
        )
        assert status == 400
        assert invalid["code"] == "bad_request"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, single = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/participants/worker",
            token=reopened_info.token,
        )
        assert status == 200
        assert single["metadata"] == {
            "team": "core",
            "api_key": "<redacted>",
            "nested": {"auth_token": "<redacted>", "note": "ok"},
        }
    finally:
        reopened.stop()
