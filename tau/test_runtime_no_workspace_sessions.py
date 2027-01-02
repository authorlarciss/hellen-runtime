"""tau: no-workspace (cwd=None) sessions over runtime HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import ContextMode, PolicySpec
from hellen_harness.psi.contracts.beta import (
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
)

from hellen_runtime.runtime import Runtime


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
        monkeypatch.delenv(name, raising=False)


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


class FakeNoCwdSandbox(SandboxBackend):
    @property
    def name(self) -> str:
        return "fake-no-cwd-sandbox"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        del request
        return SandboxResult(exit_code=0, stdout="")

    async def close(self) -> None:
        return None


def _session_ids(payload: dict[str, Any]) -> list[str]:
    sessions = payload["sessions"]
    assert isinstance(sessions, list)
    return [str(item["id"]) for item in sessions]


async def test_no_cwd_session_create_messages_history_regenerate_topics_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url
        status, omitted = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant"},
        )
        assert status == 201, omitted
        assert omitted["cwd"] is None
        sid = str(omitted["id"])
        status, null_cwd = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": None},
        )
        assert status == 201, null_cwd
        assert null_cwd["cwd"] is None
        for bad_cwd in ("", "   ", 123, ["/tmp"]):
            status, problem = _request(
                base + "/api/v1/sessions",
                method="POST",
                token=info.token,
                payload={"role": "role-assistant", "cwd": bad_cwd},
            )
            assert status == 400, bad_cwd
            assert problem["code"] == "bad_request"

        status, detail = _request(base + f"/api/v1/sessions/{sid}", token=info.token)
        assert status == 200
        assert detail["cwd"] is None
        status, listed = _request(base + "/api/v1/sessions", token=info.token)
        assert status == 200
        match = next(item for item in listed["sessions"] if item["id"] == sid)
        assert match["cwd"] is None

        status, sent = _request(
            base + f"/api/v1/sessions/{sid}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello without workspace"},
        )
        assert status == 200, sent
        assert sent["user_turn"]["text"] == "hello without workspace"
        assert sent["agent_turn"]["text"] == "echo: hello without workspace"
        status, history = _request(base + f"/api/v1/sessions/{sid}/history", token=info.token)
        assert status == 200
        assert [turn["text"] for turn in history["turns"]] == [
            "hello without workspace",
            "echo: hello without workspace",
        ]
        agent_turn_id = str(sent["agent_turn"]["id"])
        status, regenerated = _request(
            base + f"/api/v1/sessions/{sid}/turns/{agent_turn_id}/regenerate",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200, regenerated
        assert regenerated["agent_turn"]["text"] == "echo: hello without workspace"
        status, after_regen = _request(
            base + f"/api/v1/sessions/{sid}/history",
            token=info.token,
        )
        assert status == 200
        assert len(after_regen["turns"]) >= 3

        # Topics/pins work for no-cwd sessions.
        status, topic = _request(
            base + "/api/v1/session-topics",
            method="POST",
            token=info.token,
            payload={"title": "No Workspace", "topic_id": "topic-noworkspace"},
        )
        assert status == 201, topic
        status, moved = _request(
            base + f"/api/v1/sessions/{sid}/topic",
            method="POST",
            token=info.token,
            payload={"topic_id": "topic-noworkspace"},
        )
        assert status == 200
        assert moved["cwd"] is None
        assert moved["topic_id"] == "topic-noworkspace"
        status, pinned = _request(
            base + f"/api/v1/sessions/{sid}/pin",
            method="POST",
            token=info.token,
            payload={"pin_order": 1},
        )
        assert status == 200
        assert pinned["cwd"] is None
        assert pinned["pinned"] is True
        assert pinned["pin_order"] == 1
        status, filtered = _request(
            base + "/api/v1/sessions?topic=topic-noworkspace&pinned=true",
            token=info.token,
        )
        assert status == 200
        assert sid in _session_ids(filtered)
    finally:
        runtime.stop()

    # Reopen preserves cwd=None, history, topic and pin state.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url
        status, detail = _request(
            base + f"/api/v1/sessions/{sid}",
            token=reopened_info.token,
        )
        assert status == 200
        assert detail["cwd"] is None
        assert detail["topic_id"] == "topic-noworkspace"
        assert detail["pinned"] is True
        assert detail["pin_order"] == 1
        status, history = _request(
            base + f"/api/v1/sessions/{sid}/history",
            token=reopened_info.token,
        )
        assert status == 200
        assert history["turns"]
        status, topics = _request(
            base + "/api/v1/session-topics",
            token=reopened_info.token,
        )
        assert status == 200
        assert any(item["id"] == "topic-noworkspace" for item in topics["topics"])
    finally:
        reopened.stop()


async def test_no_cwd_workspace_and_shell_job_endpoints_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(
        tmp_path / "data",
        shell_sandbox=FakeNoCwdSandbox(),
        shell_root=tmp_path,
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant"},
        )
        assert status == 201, created
        assert created["cwd"] is None
        sid = str(created["id"])

        workspace_requests: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
            ("GET", f"/api/v1/sessions/{sid}/workspace", None),
            ("GET", f"/api/v1/sessions/{sid}/workspace/file?path=a.txt", None),
            (
                "PUT",
                f"/api/v1/sessions/{sid}/workspace/file?path=a.txt",
                {"content": "hello"},
            ),
            ("DELETE", f"/api/v1/sessions/{sid}/workspace/file?path=a.txt", None),
            (
                "POST",
                f"/api/v1/sessions/{sid}/workspace/move",
                {"source_path": "a.txt", "destination_path": "b.txt"},
            ),
        )
        for method, path, payload in workspace_requests:
            status, problem = _request(
                base + path,
                method=method,
                token=info.token,
                payload=payload,
            )
            assert status == 400, (method, path, problem)
            assert problem["code"] == "workspace_root_invalid"
            assert "session workspace root" in problem["message"]

        shell_requests: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
            ("GET", f"/api/v1/sessions/{sid}/shell-jobs", None),
            ("GET", f"/api/v1/sessions/{sid}/shell-jobs/job_x", None),
            ("GET", f"/api/v1/sessions/{sid}/shell-jobs/job_x/output", None),
            ("POST", f"/api/v1/sessions/{sid}/shell-jobs/job_x/kill", {}),
            (
                "POST",
                f"/api/v1/sessions/{sid}/shell-jobs/job_x/input",
                {"data": "x"},
            ),
            (
                "POST",
                f"/api/v1/sessions/{sid}/shell-jobs/job_x/resize",
                {"rows": 24, "cols": 80},
            ),
            (
                "POST",
                f"/api/v1/sessions/{sid}/shell-jobs/job_x/termios",
                {"raw": True},
            ),
        )
        for method, path, payload in shell_requests:
            status, problem = _request(
                base + path,
                method=method,
                token=info.token,
                payload=payload,
            )
            assert status == 409, (method, path, problem)
            assert problem["code"] == "session_workspace_unavailable"
    finally:
        runtime.stop()


async def test_no_cwd_approvals_payload_cwd_null(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert runtime._agent is not None
        await runtime._agent.put_policy(
            PolicySpec(
                id="policy-no-cwd-approval",
                role="role-assistant",
                actor=Actor.USER,
                allow=True,
                requires_approval=True,
            )
        )
        base = info.api_url
        status, required = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant"},
        )
        assert status == 409, required
        assert required["code"] == "approval_required"
        approval_id = str(required["approval_id"])
        status, listed = _request(base + "/api/v1/approvals", token=info.token)
        assert status == 200
        approval = next(item for item in listed["approvals"] if item["id"] == approval_id)
        assert approval["cwd"] is None
        status, detail = _request(
            base + f"/api/v1/approvals/{approval_id}",
            token=info.token,
        )
        assert status == 200
        assert detail["cwd"] is None
        status, approved = _request(
            base + f"/api/v1/approvals/{approval_id}/approve",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert approved["cwd"] is None
        assert approved["status"] == "approved"
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "approval_id": approval_id, "cwd": None},
        )
        assert status == 201, created
        assert created["cwd"] is None

        tool_approval = await runtime._agent.request(
            role="role-assistant",
            cwd=None,
            actor=Actor.USER,
            project=None,
            context_mode=ContextMode.DYNAMIC,
            tool_name="workspace.write",
            tool_call_id="call-no-cwd",
            input_hash="sha256:no-cwd",
        )
        status, tool_payload = _request(
            base + f"/api/v1/approvals/{tool_approval.id}",
            token=info.token,
        )
        assert status == 200
        assert tool_payload["cwd"] is None
        assert tool_payload["tool_name"] == "workspace.write"
        assert tool_payload["tool_call_id"] == "call-no-cwd"
        assert tool_payload["input_hash"] == "sha256:no-cwd"
    finally:
        runtime.stop()
