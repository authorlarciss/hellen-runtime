"""tau: runtime HTTP stdin input for running shell jobs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.beta import (
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_BLOBS_READ,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_SHELL_SANDBOX",
        "HELLEN_SHELL_ROOT",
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


class FakeInteractiveSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.close_calls = 0
        self.release = asyncio.Event()
        self.run_stream_calls = 0
        self.last_request: SandboxCommand | None = None

    @property
    def name(self) -> str:
        return "fake-interactive-sandbox"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        return True

    @property
    def supports_job_streaming(self) -> bool:
        return True

    async def run_stream(
        self,
        request: SandboxCommand,
        on_output: Any,
        stdin_queue: asyncio.Queue[str | None] | None = None,
    ) -> SandboxResult:
        self.run_stream_calls += 1
        self.last_request = request
        if request.command == "cat":
            if stdin_queue is None:
                return SandboxResult(exit_code=1, stderr="no stdin")
            while True:
                chunk = await stdin_queue.get()
                if chunk is None:
                    break
                on_output("stdout", chunk)
            return SandboxResult(exit_code=0)
        if request.command.startswith("echo"):
            return SandboxResult(exit_code=0, stdout=request.command)
        if request.command.startswith("hold"):
            await self.release.wait()
            return SandboxResult(exit_code=0)
        return SandboxResult(exit_code=0)

    async def run(self, request: SandboxCommand) -> SandboxResult:
        return SandboxResult(exit_code=0, stdout=request.command)

    async def close(self) -> None:
        self.close_calls += 1


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _start_job(
    runtime: Runtime,
    session_id: str,
    command: str,
    *,
    owner: str = "shared",
    interactive: bool = False,
    one_shot_stdin: str | None = None,
) -> Any:
    manager = runtime.shell_job_manager
    assert manager is not None
    return await runtime._call_on_loop(
        manager.start(
            session_id,
            owner,
            command,
            timeout_s=30,
            stdin_open=interactive,
            stdin=one_shot_stdin,
        )
    )


async def _wait_job(
    runtime: Runtime,
    session_id: str,
    owner: str,
    job_id: str,
    *,
    target: str = "completed",
    timeout_s: float = 5.0,
) -> Any:
    async def get_job() -> Any:
        manager = runtime.shell_job_manager
        assert manager is not None
        return manager.get(session_id, owner, job_id)

    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        job: Any = await runtime._call_on_loop(get_job())
        if job is not None:
            status = getattr(getattr(job, "status", None), "value", getattr(job, "status", None))
            if str(status) == target:
                return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {target}")


async def test_shell_job_input_http_cat_eof_owner_scope_metadata_and_global_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "shell-input-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "reader"
    writer = "writer"
    blobs = "blobs-reader"
    restricted_other = "restricted-other"
    restricted_legacy = "restricted-legacy"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_SESSIONS_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_SESSIONS_WRITE})),
        blobs: ClientToken("b", "user:b", frozenset({SCOPE_BLOBS_READ})),
        restricted_other: ClientToken(
            "ro",
            "user:ro",
            frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
            archive_ids=frozenset({"arc-other"}),
        ),
        restricted_legacy: ClientToken(
            "rl",
            "user:rl",
            frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
    }
    sandbox = FakeInteractiveSandbox()
    runtime = Runtime(
        tmp_path,
        shell_sandbox=sandbox,
        shell_root=tmp_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        api_meta = info.shell_jobs_api
        endpoints = api_meta["endpoints"]
        assert isinstance(endpoints, dict)
        assert endpoints["input"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/input"
        )
        scopes_meta = api_meta["scopes"]
        assert isinstance(scopes_meta, dict)
        assert scopes_meta["input"] == SCOPE_SESSIONS_WRITE
        assert json.dumps(api_meta).find("secret") == -1

        session1 = await _create_session(info, tmp_path)
        session2 = await _create_session(info, tmp_path)
        cat = await _start_job(runtime, session1, "cat", interactive=True)
        base1 = info.api_url + f"/api/v1/sessions/{session1}/shell-jobs"
        input_url = base1 + f"/{cat.id}/input"

        # Reader scope cannot input; writer can.
        status, forbidden = _request(
            input_url,
            method="POST",
            token=reader,
            payload={"data": "nope\n"},
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"
        for token in (blobs, restricted_other):
            status, forbidden = _request(
                input_url,
                method="POST",
                token=token,
                payload={"data": "nope\n"},
            )
            assert status == 403, token
        status, forbidden_global = _request(
            info.api_url + f"/api/v1/shell/jobs/{cat.id}/input",
            method="POST",
            token=reader,
            payload={"data": "nope\n"},
        )
        assert status == 403
        status, unauthorized = _request(
            input_url,
            method="POST",
            token="wrong",
            payload={"data": "nope\n"},
        )
        assert status == 401

        status, sent = _request(
            input_url,
            method="POST",
            token=writer,
            payload={"data": "hello\n"},
        )
        assert status == 200
        assert sent["id"] == cat.id
        assert sent["status"] == "running"
        assert sent["has_stdin"] is True
        assert sent["stdin_open"] is True
        assert sent["pty"] is False
        for forbidden_key in ("data", "stdin", "stdout", "stderr", "input"):
            assert forbidden_key not in sent
        assert "hello" not in json.dumps(sent)
        assert secret not in json.dumps(sent)

        status, sent2 = _request(
            input_url,
            method="POST",
            token=restricted_legacy,
            payload={"data": "world\n"},
        )
        assert status == 200
        assert sent2["stdin_open"] is True
        await asyncio.sleep(0.05)
        status, output_before_eof = _request(
            base1 + f"/{cat.id}/output",
            token=reader,
        )
        assert status == 200
        assert output_before_eof["stdout"] == "hello\nworld\n"

        status, eof_response = _request(
            input_url,
            method="POST",
            token=writer,
            payload={"eof": True},
        )
        assert status == 200
        assert eof_response["id"] == cat.id
        assert eof_response["stdin_open"] is False
        assert eof_response["has_stdin"] is True
        await _wait_job(runtime, session1, "shared", cat.id)
        status, output = _request(base1 + f"/{cat.id}/output", token=reader)
        assert status == 200
        assert output["stdout"] == "hello\nworld\n"
        assert output["status"] == "completed"
        assert output["exit_code"] == 0

        # Input + eof in one request via global alias path.
        cat2 = await _start_job(runtime, session1, "cat", interactive=True)
        status, combined = _request(
            info.api_url + f"/api/v1/shell/jobs/{cat2.id}/input",
            method="POST",
            token=writer,
            payload={"data": "combined\n", "eof": True},
        )
        assert status == 200
        assert combined["id"] == cat2.id
        assert combined["stdin_open"] is False
        await _wait_job(runtime, session1, "shared", cat2.id)
        status, combined_output = _request(
            base1 + f"/{cat2.id}/output",
            token=reader,
        )
        assert status == 200
        assert combined_output["stdout"] == "combined\n"

        # Owner isolation: participant job only accepts matching participant query.
        alice_cat = await _start_job(
            runtime,
            session1,
            "cat",
            owner="participant:alice",
            interactive=True,
        )
        status, hidden = _request(
            base1 + f"/{alice_cat.id}/input",
            method="POST",
            token=writer,
            payload={"data": "hidden\n"},
        )
        assert status == 404
        assert hidden["code"] == "not_found"
        status, hidden_global = _request(
            info.api_url + f"/api/v1/shell/jobs/{alice_cat.id}/input",
            method="POST",
            token=writer,
            payload={"data": "hidden\n"},
        )
        assert status == 404
        status, alice_ok = _request(
            base1 + f"/{alice_cat.id}/input?participant_id=alice",
            method="POST",
            token=writer,
            payload={"data": "alice\n", "eof": True},
        )
        assert status == 200
        assert alice_ok["owner"] == "participant:alice"
        await _wait_job(runtime, session1, "participant:alice", alice_cat.id)
        status, owner_conflict = _request(
            base1 + f"/{alice_cat.id}/input?owner=shared&participant_id=alice",
            method="POST",
            token=writer,
            payload={"data": "x"},
        )
        assert status == 400
        assert owner_conflict["code"] == "bad_request"
        # Cross-session path cannot address session1 job.
        status, cross_session = _request(
            info.api_url + f"/api/v1/sessions/{session2}/shell-jobs/{alice_cat.id}/input",
            method="POST",
            token=writer,
            payload={"data": "x"},
        )
        assert status == 404
        assert cross_session["code"] == "not_found"

        # Not running / stdin closed conflicts.
        echo = await _start_job(runtime, session1, "echo done")
        await _wait_job(runtime, session1, "shared", echo.id)
        status, not_running = _request(
            base1 + f"/{echo.id}/input",
            method="POST",
            token=writer,
            payload={"data": "late"},
        )
        assert status == 409
        assert not_running["code"] == "shell_job_not_running"
        hold = await _start_job(
            runtime,
            session1,
            "hold-no-stdin",
            one_shot_stdin="init",
        )
        status, closed = _request(
            base1 + f"/{hold.id}/input",
            method="POST",
            token=writer,
            payload={"data": "x"},
        )
        assert status == 409
        assert closed["code"] == "shell_job_stdin_closed"

        # Invalid payloads.
        bad_payloads: tuple[dict[str, Any], ...] = (
            {},
            {"unknown": 1},
            {"data": 123},
            {"data": None},
            {"eof": "yes"},
            {"eof": 1},
            {"data": "bad\ud800"},
            {"data": "x" * (1024 * 1024 + 1)},
        )
        for payload in bad_payloads:
            status, problem = _request(
                input_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        # Exactly 1 MiB accepted (then EOF to finish test job).
        max_cat = await _start_job(runtime, session1, "cat", interactive=True)
        status, max_data = _request(
            base1 + f"/{max_cat.id}/input",
            method="POST",
            token=writer,
            payload={"data": "y" * (1024 * 1024), "eof": True},
        )
        assert status == 200
        assert max_data["id"] == max_cat.id
        await _wait_job(runtime, session1, "shared", max_cat.id, target="completed")

        # Missing/unknown jobs and invalid job ids; wrong methods.
        status, unknown = _request(
            base1 + "/job-missing/input",
            method="POST",
            token=writer,
            payload={"data": "x"},
        )
        assert status == 404
        assert unknown["code"] == "not_found"
        status, invalid_id = _request(
            base1 + "/bad%20id/input",
            method="POST",
            token=writer,
            payload={"data": "x"},
        )
        assert status == 400
        assert invalid_id["code"] == "bad_request"
        status, wrong_method = _request(
            base1 + f"/{cat.id}/input",
            token=info.token,
        )
        assert status == 405
        assert wrong_method["code"] == "method_not_allowed"
        status, wrong_global_method = _request(
            info.api_url + f"/api/v1/shell/jobs/{cat.id}/input",
            token=info.token,
        )
        assert status == 405
        assert wrong_global_method["code"] == "method_not_allowed"

        # Session archive allowlist preserved on both path variants.
        status, allowlist_denied = _request(
            input_url,
            method="POST",
            token=restricted_other,
            payload={"data": "x"},
        )
        assert status == 403
        status, global_allowlist_denied = _request(
            info.api_url + f"/api/v1/shell/jobs/{cat.id}/input",
            method="POST",
            token=restricted_other,
            payload={"data": "x"},
        )
        assert status == 403

        # Cleanup holding job.
        await runtime._call_on_loop(
            runtime.shell_job_manager.kill(session1, "shared", hold.id)  # type: ignore[union-attr]
        )
    finally:
        runtime.stop()
