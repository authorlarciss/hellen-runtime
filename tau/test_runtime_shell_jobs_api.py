"""tau: runtime HTTP API over harness JobManager shell jobs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import SessionId
from hellen_harness.psi.contracts.beta import (
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
)

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import (
    SCOPE_BLOBS_READ,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


class FakeJobSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.run_commands: list[str] = []

    @property
    def name(self) -> str:
        return "fake-http-jobs"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.run_commands.append(request.command)
        if request.command.startswith("hold"):
            await asyncio.sleep(60)
        return SandboxResult(exit_code=0, stdout="job-output\n", stderr="job-err\n")


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"X-Hellen-Api": "1"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            body = response.read()
            return response.status, json.loads(body.decode("utf-8")) if body else {}
    except HTTPError as error:
        body = error.read()
        return error.code, json.loads(body.decode("utf-8")) if body else {}


def _headers(info: RuntimeInfo) -> dict[str, str]:
    return {"Authorization": f"Bearer {info.token}", "X-Hellen-Api": "1"}


async def _create_session(runtime: Runtime, tmp_path: Path) -> SessionId:
    assert runtime._agent is not None
    session = await runtime._agent.create_session("role-assistant", cwd=str(tmp_path))
    return session.id


async def _wait_job(
    runtime: Runtime,
    session_id: SessionId,
    owner: str,
    job_id: str,
    target: str = "completed",
) -> Any:
    manager = runtime.shell_job_manager
    assert manager is not None
    for _ in range(100):
        job = manager.get(session_id, owner, job_id)
        if job is not None:
            status = getattr(getattr(job, "status", None), "value", getattr(job, "status", None))
            if str(status) == target:
                return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach {target}")


async def test_shell_jobs_http_list_get_output_owner_session_isolation(
    tmp_path: Path,
) -> None:
    sandbox = FakeJobSandbox()
    runtime = Runtime(tmp_path, shell_sandbox=sandbox, shell_root=tmp_path)
    info = await runtime.start()
    try:
        manager = runtime.shell_job_manager
        assert manager is not None
        assert "shell.jobs.http" in info.capabilities
        assert "shell.jobs.api" in info.capabilities
        api_meta = info.shell_jobs_api
        assert api_meta["enabled"] is True
        assert api_meta["scopes"] == {
            "read": SCOPE_SESSIONS_READ,
            "kill": SCOPE_SESSIONS_WRITE,
            "input": SCOPE_SESSIONS_WRITE,
            "resize": SCOPE_SESSIONS_WRITE,
            "termios": SCOPE_SESSIONS_WRITE,
        }
        endpoints = api_meta["endpoints"]
        assert isinstance(endpoints, dict)
        assert endpoints["input"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/input"
        )
        assert endpoints["resize"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/resize"
        )
        assert endpoints["termios"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/termios"
        )
        assert api_meta["owner_default"] == "shared"
        assert json.dumps(api_meta).find("secret") == -1
        assert ready_payload(info)["shell_jobs_api"] == api_meta
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["shell_jobs_api"] == api_meta
        assert capabilities["config"]["shell_jobs_api"] == api_meta
        capability_list = capabilities["capabilities"]
        assert isinstance(capability_list, list)
        assert "shell.jobs.http" in capability_list
        assert "shell.jobs.api" in capability_list

        session1 = await _create_session(runtime, tmp_path)
        session2 = await _create_session(runtime, tmp_path)
        started_shared = await manager.start(
            session1,
            "shared",
            "echo shared",
            timeout_s=5,
        )
        started_alice = await manager.start(
            session1,
            "participant:alice",
            "echo alice",
            timeout_s=5,
        )
        started_other = await manager.start(
            session2,
            "shared",
            "echo other",
            timeout_s=5,
        )
        await _wait_job(runtime, session1, "shared", started_shared.id)
        await _wait_job(runtime, session1, "participant:alice", started_alice.id)
        await _wait_job(runtime, session2, "shared", started_other.id)
        base1 = info.api_url + f"/api/v1/sessions/{session1}/shell-jobs"

        # Default owner=shared; other session/job owner isolated.
        status, listed = _request(base1, token=info.token)
        assert status == 200
        assert listed["session_id"] == str(session1)
        assert listed["owner"] == "shared"
        assert listed["count"] == 1
        assert [item["id"] for item in listed["jobs"]] == [started_shared.id]
        job_payload = listed["jobs"][0]
        assert job_payload["job_id"] == started_shared.id
        assert job_payload["session_id"] == str(session1)
        assert job_payload["owner"] == "shared"
        assert job_payload["status"] == "completed"
        assert job_payload["command"] == "echo shared"
        assert job_payload["cwd"] == str(tmp_path)
        assert job_payload["exit_code"] == 0
        assert job_payload["truncated"] is False
        assert job_payload["timed_out"] is False
        assert isinstance(job_payload["created_at"], str)
        for forbidden in ("env", "stdout", "stderr", "root"):
            assert forbidden not in job_payload

        status, filtered = _request(base1 + "?status=completed", token=info.token)
        assert status == 200
        assert filtered["count"] == 1
        status, empty = _request(base1 + "?status=running", token=info.token)
        assert status == 200
        assert empty["count"] == 0
        status, invalid = _request(base1 + "?status=bogus", token=info.token)
        assert status == 400
        assert invalid["code"] == "bad_request"

        status, alice_listed = _request(base1 + "?participant_id=alice", token=info.token)
        assert status == 200
        assert alice_listed["owner"] == "participant:alice"
        assert alice_listed["count"] == 1
        assert alice_listed["jobs"][0]["id"] == started_alice.id
        status, alice_owner = _request(
            base1 + "?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert alice_owner["count"] == 1
        status, conflict = _request(
            base1 + "?owner=shared&participant_id=alice",
            token=info.token,
        )
        assert status == 400
        assert conflict["code"] == "bad_request"
        status, bad_owner = _request(base1 + "?owner=bogus", token=info.token)
        assert status == 400
        assert bad_owner["code"] == "bad_request"

        # Get job respects session and owner isolation.
        status, detail = _request(base1 + f"/{started_shared.id}", token=info.token)
        assert status == 200
        assert detail["id"] == started_shared.id
        assert detail["status"] == "completed"
        status, hidden = _request(
            base1 + f"/{started_alice.id}",
            token=info.token,
        )
        assert status == 404
        assert hidden["code"] == "not_found"
        status, alice_detail = _request(
            base1 + f"/{started_alice.id}?participant_id=alice",
            token=info.token,
        )
        assert status == 200
        assert alice_detail["owner"] == "participant:alice"
        base2 = info.api_url + f"/api/v1/sessions/{session2}/shell-jobs"
        status, cross_session = _request(
            base2 + f"/{started_shared.id}",
            token=info.token,
        )
        assert status == 404
        assert cross_session["code"] == "not_found"
        status, unknown_session = _request(
            info.api_url + "/api/v1/sessions/unknown-session/shell-jobs",
            token=info.token,
        )
        assert status == 404
        assert unknown_session["code"] == "session_not_found"
        status, unknown_job = _request(base1 + "/job-missing", token=info.token)
        assert status == 404
        assert unknown_job["code"] == "not_found"
        status, invalid_job = _request(base1 + "/bad%20id", token=info.token)
        assert status == 400
        assert invalid_job["code"] == "bad_request"

        # Bounded output with offset/limit and truncated flag.
        status, output_full = _request(
            base1 + f"/{started_shared.id}/output",
            token=info.token,
        )
        assert status == 200
        assert output_full["stdout"] == "job-output\n"
        assert output_full["stderr"] == "job-err\n"
        assert output_full["offset"] == 0
        assert output_full["limit"] is None
        assert output_full["truncated"] is False
        status, output_slice = _request(
            base1 + f"/{started_shared.id}/output?offset=0&limit=4",
            token=info.token,
        )
        assert status == 200
        assert output_slice["stdout"] == "job-"
        assert output_slice["stderr"] == "job-"
        assert output_slice["offset"] == 0
        assert output_slice["limit"] == 4
        assert output_slice["truncated"] is True
        for query in (
            "offset=-1",
            "offset=abc",
            "offset=1.5",
            "offset=",
            "limit=0",
            "limit=-2",
            "limit=abc",
            "limit=",
        ):
            status, problem = _request(
                base1 + f"/{started_shared.id}/output?{query}",
                token=info.token,
            )
            assert status == 400, query
            assert problem["code"] == "bad_request"
        # Wrong owner output -> 404.
        status, missing = _request(
            base1 + f"/{started_alice.id}/output",
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "not_found"

        # Kill running jobs with owner/session isolation, 409 on non-running.
        running = await manager.start(
            session1,
            "shared",
            "hold shared",
            timeout_s=60,
        )
        status, killed = _request(
            base1 + f"/{running.id}/kill",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert killed["id"] == running.id
        assert killed["status"] == "killed"
        status, again = _request(
            base1 + f"/{running.id}/kill",
            method="POST",
            token=info.token,
        )
        assert status == 409
        assert again["code"] == "shell_job_not_running"
        status, status_after = _request(
            base1 + f"/{running.id}",
            token=info.token,
        )
        assert status == 200
        assert status_after["status"] == "killed"

        alice_running = await manager.start(
            session1,
            "participant:alice",
            "hold alice",
            timeout_s=60,
        )
        status, hidden_kill = _request(
            base1 + f"/{alice_running.id}/kill",
            method="POST",
            token=info.token,
        )
        assert status == 404
        assert hidden_kill["code"] == "not_found"
        status, alice_kill = _request(
            base1 + f"/{alice_running.id}/kill?participant_id=alice",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert alice_kill["status"] == "killed"
        other_running = await manager.start(
            session2,
            "shared",
            "hold other",
            timeout_s=60,
        )
        status, cross_kill = _request(
            base2 + f"/{other_running.id}/kill",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert cross_kill["status"] == "killed"
        status, wrong_method = _request(
            base1 + f"/{running.id}/kill",
            token=info.token,
        )
        assert status == 405
        assert wrong_method["code"] == "method_not_allowed"
        status, wrong_method = _request(
            base1,
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 405
        assert wrong_method["code"] == "method_not_allowed"
    finally:
        runtime.stop()


async def test_shell_jobs_http_auth_scopes_unavailable_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELLEN_SHELL_SANDBOX", raising=False)
    reader = "jobs-reader"
    writer = "jobs-writer"
    blobs = "blobs-reader"
    sandbox = FakeJobSandbox()
    runtime = Runtime(
        tmp_path / "auth",
        shell_sandbox=sandbox,
        shell_root=tmp_path,
        client_tokens={
            reader: ClientToken("jr", "user:jr", frozenset({SCOPE_SESSIONS_READ})),
            writer: ClientToken("jw", "user:jw", frozenset({SCOPE_SESSIONS_WRITE})),
            blobs: ClientToken("br", "user:br", frozenset({SCOPE_BLOBS_READ})),
        },
    )
    info = await runtime.start()
    try:
        manager = runtime.shell_job_manager
        assert manager is not None
        session = await _create_session(runtime, tmp_path)
        running = await manager.start(session, "shared", "hold auth", timeout_s=60)
        base = info.api_url + f"/api/v1/sessions/{session}/shell-jobs"

        # Reader scope can list/get/output but cannot kill.
        status, listed = _request(base, token=reader)
        assert status == 200
        assert listed["count"] == 1
        status, detail = _request(base + f"/{running.id}", token=reader)
        assert status == 200
        status, output = _request(base + f"/{running.id}/output", token=reader)
        assert status == 200
        assert output["offset"] == 0
        status, forbidden = _request(
            base + f"/{running.id}/kill",
            method="POST",
            token=reader,
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        # Writer has kill scope but no read scope for GET endpoints.
        status, forbidden = _request(base, token=writer)
        assert status == 403
        assert forbidden["code"] == "forbidden"
        status, forbidden = _request(base + f"/{running.id}", token=writer)
        assert status == 403
        status, forbidden = _request(
            base + f"/{running.id}/output",
            token=writer,
        )
        assert status == 403

        # Sessions.write can kill; missing/wrong scope tokens denied/unauthorized.
        status, killed = _request(
            base + f"/{running.id}/kill",
            method="POST",
            token=writer,
        )
        assert status == 200
        assert killed["status"] == "killed"
        status, forbidden = _request(base, token=blobs)
        assert status == 403
        status, unauthorized = _request(base, token="wrong")
        assert status == 401
        assert unauthorized["code"] == "unauthorized"
        status, unauthorized = _request(base)
        assert status == 401
    finally:
        runtime.stop()

    # Reopen: fresh in-memory JobManager, old jobs gone, cleanup done.
    reopened = Runtime(
        tmp_path / "auth",
        shell_sandbox=FakeJobSandbox(),
        shell_root=tmp_path,
    )
    reopened_info = await reopened.start()
    try:
        session = await _create_session(reopened, tmp_path)
        # Existing persisted sessions from first runtime are still usable.
        status, listed = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session}/shell-jobs",
            token=reopened_info.token,
        )
        assert status == 200
        assert listed["jobs"] == []
        assert listed["count"] == 0
        status, missing = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session}/shell-jobs/{running.id}",
            token=reopened_info.token,
        )
        assert status == 404
        assert missing["code"] == "not_found"
        assert reopened.shell_job_manager is not None
        assert reopened.shell_job_manager.jobs == ()
    finally:
        reopened.stop()

    # Shell sandbox off: endpoint unavailable.
    off = Runtime(tmp_path / "off", shell_sandbox="off")
    off_info = await off.start()
    try:
        assert "shell.jobs.http" not in off_info.capabilities
        assert off_info.shell_jobs_api["enabled"] is False
        session = await _create_session(off, tmp_path)
        status, unavailable = _request(
            off_info.api_url + f"/api/v1/sessions/{session}/shell-jobs",
            token=off_info.token,
        )
        assert status == 503
        assert unavailable["code"] == "shell_jobs_unavailable"
    finally:
        off.stop()
