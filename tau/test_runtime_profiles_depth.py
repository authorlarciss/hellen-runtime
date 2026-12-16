"""tau: runtime session profiles and max_agent_depth."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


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


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_MAX_AGENT_DEPTH",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_TIMEOUT",
        "HELLEN_MODEL_CONTEXT_WINDOW",
        "HELLEN_MODEL_MAX_OUTPUT",
        "HELLEN_MODEL_TOKENIZER",
    ):
        monkeypatch.delenv(name, raising=False)


def _profile() -> dict[str, object]:
    return {
        "tools": ["echo", "workspace.write"],
        "capabilities": ["vision"],
        "context_limit": 2048,
        "architecture": "vlm",
        "workspace_scope": "/work",
        "max_depth": 2,
    }


async def test_session_profile_create_get_history_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "profile": _profile(),
            },
        )
        assert status == 201
        assert created["profile"] == _profile()
        session_id = str(created["id"])

        status, loaded = _request(f"{base}/api/v1/sessions/{session_id}", token=info.token)
        assert status == 200
        assert loaded["profile"] == _profile()

        status, listed = _request(base + "/api/v1/sessions", token=info.token)
        assert status == 200
        sessions = listed["sessions"]
        assert isinstance(sessions, list)
        item = next(
            item for item in sessions if isinstance(item, dict) and item["id"] == session_id
        )
        assert item["profile"] == _profile()

        for suffix in ("history", "line", "read"):
            status, payload = _request(
                f"{base}/api/v1/sessions/{session_id}/{suffix}",
                token=info.token,
            )
            assert status == 200
            assert payload["profile"] == _profile()
    finally:
        runtime.stop()

    reopened = Runtime(tmp_path)
    info2 = await reopened.start()
    try:
        status, session = _request(
            info2.api_url + f"/api/v1/sessions/{session_id}",
            token=info2.token,
        )
        assert status == 200
        assert session["profile"] == _profile()
        status, history = _request(
            info2.api_url + f"/api/v1/sessions/{session_id}/history",
            token=info2.token,
        )
        assert status == 200
        assert history["profile"] == _profile()
    finally:
        reopened.stop()


async def test_session_profile_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        base = info.api_url
        invalid_profiles: list[object] = [
            "bad",
            {"unknown": 1},
            {"tools": "echo"},
            {"tools": [""]},
            {"capabilities": [1]},
            {"context_limit": 0},
            {"context_limit": True},
            {"architecture": 1},
            {"workspace_scope": 1},
            {"max_depth": -1},
            {"max_depth": True},
        ]
        for profile in invalid_profiles:
            status, problem = _request(
                base + "/api/v1/sessions",
                method="POST",
                token=info.token,
                payload={
                    "role": "role-assistant",
                    "cwd": str(tmp_path),
                    "profile": profile,
                },
            )
            assert status == 400, profile
            assert problem["code"] == "bad_request"

        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path), "profile": None},
        )
        assert status == 201
        assert created["profile"] is not None
    finally:
        runtime.stop()


async def test_max_agent_depth_config_capabilities_and_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert info.max_agent_depth == 4
        assert ready_payload(info)["max_agent_depth"] == 4
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["max_agent_depth"] == 4
        assert capabilities["config"]["max_agent_depth"] == 4  # type: ignore[index]
        assert "profiles" in capabilities["capabilities"]  # type: ignore[operator]
    finally:
        runtime.stop()

    monkeypatch.setenv("HELLEN_MAX_AGENT_DEPTH", "0")
    env_runtime = Runtime(tmp_path / "env")
    env_info = await env_runtime.start()
    try:
        assert env_info.max_agent_depth == 0
        status, capabilities = _request(
            env_info.api_url + "/api/v1/capabilities",
            token=env_info.token,
        )
        assert status == 200
        assert capabilities["max_agent_depth"] == 0
    finally:
        env_runtime.stop()

    arg_runtime = Runtime(tmp_path / "arg", max_agent_depth=2)
    arg_info = await arg_runtime.start()
    try:
        assert arg_info.max_agent_depth == 2
        assert ready_payload(arg_info)["max_agent_depth"] == 2
    finally:
        arg_runtime.stop()


async def test_spawn_depth_cap_runtime_and_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    cap_runtime = Runtime(tmp_path / "cap", max_agent_depth=0)
    cap_info = await cap_runtime.start()
    try:
        assert cap_info.max_agent_depth == 0
        status, denied = _request(
            cap_info.api_url + "/api/v1/agents",
            method="POST",
            token=cap_info.token,
            payload={
                "mode": "subagent",
                "role": "role-assistant",
                "task": "too deep",
            },
        )
        assert status == 403
        assert denied["code"] == "policy_denied"
    finally:
        cap_runtime.stop()

    one_runtime = Runtime(tmp_path / "one", max_agent_depth=1)
    one_info = await one_runtime.start()
    try:
        status, child = _request(
            one_info.api_url + "/api/v1/agents",
            method="POST",
            token=one_info.token,
            payload={
                "mode": "subagent",
                "role": "role-assistant",
                "task": "depth one",
            },
        )
        assert status == 201
        assert child["status"] == "done"
        child_session = str(child["session_id"])
        status, child_session_payload = _request(
            one_info.api_url + f"/api/v1/sessions/{child_session}",
            token=one_info.token,
        )
        assert status == 200
        child_profile = child_session_payload["profile"]
        assert isinstance(child_profile, dict)
        assert child_profile["max_depth"] == 1

        status, denied = _request(
            one_info.api_url + "/api/v1/agents",
            method="POST",
            token=one_info.token,
            payload={
                "mode": "subagent",
                "role": "role-assistant",
                "parent_session_id": child_session,
                "task": "depth two",
            },
        )
        assert status == 403
        assert denied["code"] == "policy_denied"
    finally:
        one_runtime.stop()

    # Session profile max_depth=0 caps spawning even when runtime default is 4.
    profile_runtime = Runtime(tmp_path / "profile")
    profile_info = await profile_runtime.start()
    try:
        status, parent = _request(
            profile_info.api_url + "/api/v1/sessions",
            method="POST",
            token=profile_info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "profile": {"max_depth": 0},
            },
        )
        assert status == 201
        parent_id = str(parent["id"])
        status, denied = _request(
            profile_info.api_url + "/api/v1/agents",
            method="POST",
            token=profile_info.token,
            payload={
                "mode": "subagent",
                "role": "role-assistant",
                "parent_session_id": parent_id,
                "task": "blocked by profile",
            },
        )
        assert status == 403
        assert denied["code"] == "policy_denied"
    finally:
        profile_runtime.stop()
