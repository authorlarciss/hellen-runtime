"""tau: runtime HTTP PTY resize/termios control for running shell jobs."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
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


class FakePtySandbox(SandboxBackend):
    def __init__(
        self,
        *,
        pty_backend: str = "helper",
        close_control: bool = False,
    ) -> None:
        self.pty_backend = pty_backend
        self.close_control = close_control
        self.close_calls = 0
        self.requests: list[SandboxCommand] = []

    @property
    def name(self) -> str:
        return "fake-pty-sandbox"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        return True

    @property
    def supports_job_streaming(self) -> bool:
        return True

    def _start_control(
        self,
        control_fd: int,
        request: SandboxCommand,
    ) -> tuple[threading.Thread, threading.Event]:
        sock = socket.socket(fileno=os.dup(control_fd))
        state = {
            "rows": request.pty_rows if request.pty_rows is not None else 24,
            "cols": request.pty_cols if request.pty_cols is not None else 80,
            "raw": request.pty_raw,
            "echo": True,
            "canonical": True,
        }
        stop = threading.Event()

        def serve() -> None:
            sock.settimeout(0.05)
            buffer = b""
            try:
                while not stop.is_set():
                    try:
                        chunk = sock.recv(4096)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        control = json.loads(line.decode("utf-8"))
                        op = control.get("op")
                        if op == "resize":
                            rows = control.get("rows", state["rows"])
                            cols = control.get("cols", state["cols"])
                            if isinstance(rows, int) and not isinstance(rows, bool):
                                state["rows"] = rows
                            if isinstance(cols, int) and not isinstance(cols, bool):
                                state["cols"] = cols
                            response = {
                                "ok": True,
                                "op": "resize",
                                "rows": state["rows"],
                                "cols": state["cols"],
                            }
                        elif op == "termios":
                            raw = control.get("raw")
                            echo = control.get("echo")
                            canonical = control.get("canonical")
                            if raw is True:
                                state["raw"] = True
                                state["echo"] = False
                                state["canonical"] = False
                            elif raw is False:
                                state["raw"] = False
                            if echo is not None:
                                state["echo"] = bool(echo)
                            if canonical is not None:
                                state["canonical"] = bool(canonical)
                            response = {
                                "ok": True,
                                "op": "termios",
                                "raw": raw,
                                "echo": state["echo"],
                                "canonical": state["canonical"],
                                "is_raw": (not state["echo"] and not state["canonical"]),
                            }
                        else:
                            response = {"ok": False, "error": "unknown control op"}
                        try:
                            sock.sendall((json.dumps(response) + "\n").encode("utf-8"))
                        except OSError:
                            return
            finally:
                sock.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        return thread, stop

    async def run_stream(
        self,
        request: SandboxCommand,
        *,
        on_output: Any,
        stdin_queue: asyncio.Queue[str | None] | None = None,
        control_fd: int | None = None,
    ) -> SandboxResult:
        self.requests.append(request)
        control_thread: tuple[threading.Thread, threading.Event] | None = None
        if request.pty and control_fd is not None:
            if self.close_control:
                sock = socket.socket(fileno=os.dup(control_fd))
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                finally:
                    sock.close()
            elif not self.close_control and self.pty_backend == "helper":
                control_thread = self._start_control(control_fd, request)
        try:
            if request.command.startswith("echo"):
                return SandboxResult(exit_code=0, stdout="echo done")
            if stdin_queue is not None:
                while True:
                    item = await stdin_queue.get()
                    if item is None:
                        break
                    on_output("stdout", item)
                return SandboxResult(exit_code=0)
            await asyncio.sleep(3600)
            return SandboxResult(exit_code=0)
        finally:
            if control_thread is not None:
                thread, stop = control_thread
                stop.set()
                thread.join(timeout=0.5)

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
    pty: bool = False,
    interactive: bool = False,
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
            pty=pty,
            pty_rows=24 if pty else None,
            pty_cols=80 if pty else None,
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
            status = getattr(
                getattr(job, "status", None),
                "value",
                getattr(job, "status", None),
            )
            if str(status) == target:
                return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {target}")


async def test_pty_resize_termios_http_success_ack_isolation_metadata_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "pty-control-secret"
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
    sandbox = FakePtySandbox()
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
        assert endpoints["resize"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/resize"
        )
        assert endpoints["termios"] == (
            "POST /api/v1/sessions/{session_id}/shell-jobs/{job_id}/termios"
        )
        scopes_meta = api_meta["scopes"]
        assert isinstance(scopes_meta, dict)
        assert scopes_meta["resize"] == SCOPE_SESSIONS_WRITE
        assert scopes_meta["termios"] == SCOPE_SESSIONS_WRITE
        assert json.dumps(api_meta).find("secret") == -1

        session1 = await _create_session(info, tmp_path)
        session2 = await _create_session(info, tmp_path)
        pty_job = await _start_job(runtime, session1, "hold-pty", pty=True)
        base1 = info.api_url + f"/api/v1/sessions/{session1}/shell-jobs"
        resize_url = base1 + f"/{pty_job.id}/resize"
        termios_url = base1 + f"/{pty_job.id}/termios"

        # Scope/auth/allowlist checks on both endpoints and both path variants.
        for url, payload in (
            (resize_url, {"rows": 30, "cols": 90}),
            (termios_url, {"raw": True}),
        ):
            status, forbidden = _request(
                url,
                method="POST",
                token=reader,
                payload=payload,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
            for token in (blobs, restricted_other):
                status, _ = _request(
                    url,
                    method="POST",
                    token=token,
                    payload=payload,
                )
                assert status == 403
            status, _ = _request(
                url,
                method="POST",
                token="wrong-token",
                payload=payload,
            )
            assert status == 401
        global_resize = info.api_url + f"/api/v1/shell/jobs/{pty_job.id}/resize"
        global_termios = info.api_url + f"/api/v1/shell/jobs/{pty_job.id}/termios"
        for url, payload in (
            (global_resize, {"rows": 30, "cols": 90}),
            (global_termios, {"raw": True}),
        ):
            status, _ = _request(
                url,
                method="POST",
                token=restricted_other,
                payload=payload,
            )
            assert status == 403
            status, _ = _request(
                url,
                method="POST",
                token=reader,
                payload=payload,
            )
            assert status == 403

        # Resize via session-scoped path with legacy-restricted token.
        status, resized = _request(
            resize_url,
            method="POST",
            token=restricted_legacy,
            payload={"rows": 40, "cols": 120},
        )
        assert status == 200
        assert resized["id"] == pty_job.id
        assert resized["status"] == "running"
        assert resized["pty"] is True
        assert resized["pty_rows"] == 40
        assert resized["pty_cols"] == 120
        assert resized["pty_raw"] is False
        assert resized["pty_backend"] == "helper"
        for forbidden_key in ("data", "stdin", "stdout", "stderr", "input"):
            assert forbidden_key not in resized
        assert secret not in json.dumps(resized)

        # Global alias resize + termios ack metadata.
        status, resized_global = _request(
            global_resize,
            method="POST",
            token=writer,
            payload={"rows": 30, "cols": 90},
        )
        assert status == 200
        assert resized_global["pty_rows"] == 30
        assert resized_global["pty_cols"] == 90
        assert resized_global["pty_backend"] == "helper"

        status, termios = _request(
            termios_url,
            method="POST",
            token=writer,
            payload={"raw": True, "echo": False, "canonical": False},
        )
        assert status == 200
        assert termios["pty"] is True
        assert termios["pty_rows"] == 30
        assert termios["pty_cols"] == 90
        assert termios["pty_raw"] is True
        assert termios["pty_backend"] == "helper"
        assert termios["status"] == "running"
        for forbidden_key in ("data", "stdin", "stdout", "stderr", "input"):
            assert forbidden_key not in termios

        # Global termios alias, partial flags, null flag with another non-null flag.
        status, termios_global = _request(
            global_termios,
            method="POST",
            token=writer,
            payload={"raw": False},
        )
        assert status == 200
        assert termios_global["pty_raw"] is False
        status, termios_partial = _request(
            termios_url,
            method="POST",
            token=writer,
            payload={"raw": None, "echo": True},
        )
        assert status == 200
        assert isinstance(termios_partial["pty_raw"], bool)
        assert termios_partial["pty_backend"] == "helper"

        # Owner/participant isolation and cross-session path.
        alice_pty = await _start_job(
            runtime,
            session1,
            "hold-alice",
            owner="participant:alice",
            pty=True,
        )
        for suffix, payload in (
            ("resize", {"rows": 25, "cols": 85}),
            ("termios", {"raw": True}),
        ):
            status, hidden = _request(
                base1 + f"/{alice_pty.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 404
            assert hidden["code"] == "not_found"
            status, hidden_global = _request(
                info.api_url + f"/api/v1/shell/jobs/{alice_pty.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 404
        status, alice_resized = _request(
            base1 + f"/{alice_pty.id}/resize?participant_id=alice",
            method="POST",
            token=writer,
            payload={"rows": 25, "cols": 85},
        )
        assert status == 200
        assert alice_resized["owner"] == "participant:alice"
        assert alice_resized["pty_rows"] == 25
        status, alice_termios = _request(
            info.api_url + f"/api/v1/shell/jobs/{alice_pty.id}/termios?participant_id=alice",
            method="POST",
            token=writer,
            payload={"raw": True},
        )
        assert status == 200
        assert alice_termios["pty_raw"] is True
        status, owner_conflict = _request(
            base1 + f"/{alice_pty.id}/resize?owner=shared&participant_id=alice",
            method="POST",
            token=writer,
            payload={"rows": 25, "cols": 85},
        )
        assert status == 400
        assert owner_conflict["code"] == "bad_request"
        status, cross_session = _request(
            info.api_url + f"/api/v1/sessions/{session2}/shell-jobs/{alice_pty.id}/resize",
            method="POST",
            token=writer,
            payload={"rows": 25, "cols": 85},
        )
        assert status == 404
        status, missing = _request(
            base1 + "/job-missing/termios",
            method="POST",
            token=writer,
            payload={"raw": True},
        )
        assert status == 404
        status, invalid_job = _request(
            base1 + "/bad%20id/resize",
            method="POST",
            token=writer,
            payload={"rows": 25, "cols": 85},
        )
        assert status == 400

        # Invalid payload validation.
        bad_resize: tuple[dict[str, Any], ...] = (
            {},
            {"rows": 24},
            {"cols": 80},
            {"rows": 24, "cols": 80, "extra": 1},
            {"rows": 0, "cols": 80},
            {"rows": 1001, "cols": 80},
            {"rows": -1, "cols": 80},
            {"rows": True, "cols": 80},
            {"rows": 1.5, "cols": 80},
            {"rows": "24", "cols": 80},
            {"rows": None, "cols": 80},
            {"rows": 24, "cols": 0},
            {"rows": 24, "cols": 1001},
            {"rows": 24, "cols": -1},
            {"rows": 24, "cols": False},
            {"rows": 24, "cols": 80.0},
            {"rows": 24, "cols": "80"},
            {"rows": 24, "cols": None},
        )
        for payload in bad_resize:
            status, problem = _request(
                resize_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        bad_termios: tuple[dict[str, Any], ...] = (
            {},
            {"extra": 1},
            {"raw": "yes"},
            {"raw": 1},
            {"echo": 0},
            {"canonical": "false"},
            {"raw": None},
            {"raw": None, "echo": None},
            {"raw": None, "echo": None, "canonical": None},
        )
        for payload in bad_termios:
            status, problem = _request(
                termios_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        status, boundary = _request(
            resize_url,
            method="POST",
            token=writer,
            payload={"rows": 1, "cols": 1000},
        )
        assert status == 200
        assert boundary["pty_rows"] == 1
        assert boundary["pty_cols"] == 1000

        # Non-PTY conflict.
        non_pty = await _start_job(runtime, session1, "hold-nonpty", pty=False)
        for suffix, payload in (
            ("resize", {"rows": 30, "cols": 90}),
            ("termios", {"raw": True}),
        ):
            status, problem = _request(
                base1 + f"/{non_pty.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 409
            assert problem["code"] == "shell_job_not_pty"

        # Not running conflict (completed ordinary job and killed PTY job).
        echo = await _start_job(runtime, session1, "echo done", pty=False)
        await _wait_job(runtime, session1, "shared", echo.id)
        status, not_running = _request(
            base1 + f"/{echo.id}/resize",
            method="POST",
            token=writer,
            payload={"rows": 30, "cols": 90},
        )
        assert status == 409
        assert not_running["code"] == "shell_job_not_running"
        status, killed = _request(
            base1 + f"/{pty_job.id}/kill",
            method="POST",
            token=writer,
        )
        assert status == 200
        assert killed["status"] == "killed"
        for suffix, payload in (
            ("resize", {"rows": 30, "cols": 90}),
            ("termios", {"raw": True}),
        ):
            status, closed = _request(
                base1 + f"/{pty_job.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 409
            assert closed["code"] == "shell_job_not_running"

        # Wrong methods (405) on both variants.
        for method, url in (
            ("GET", resize_url),
            ("GET", termios_url),
            ("GET", global_resize),
            ("PUT", global_termios),
        ):
            status, method_problem = _request(
                url,
                method=method,
                token=info.token,
            )
            assert status == 405
            assert method_problem["code"] == "method_not_allowed"

        # Capabilities/ready metadata safe and complete.
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        assert caps["shell_jobs_api"] == api_meta
        assert caps["config"]["shell_jobs_api"] == api_meta
    finally:
        runtime.stop()

    # PTY control unavailable when backend cannot serve control (script fallback).
    script_runtime = Runtime(
        tmp_path / "script-data",
        shell_sandbox=FakePtySandbox(pty_backend="script"),
        shell_root=tmp_path,
        client_tokens=client_tokens,
    )
    script_info = await script_runtime.start()
    try:
        session = await _create_session(script_info, tmp_path)
        pty_job = await _start_job(script_runtime, session, "hold-script", pty=True)
        base = script_info.api_url + f"/api/v1/sessions/{session}/shell-jobs"
        for suffix, payload in (
            ("resize", {"rows": 30, "cols": 90}),
            ("termios", {"raw": True}),
        ):
            status, unavailable = _request(
                base + f"/{pty_job.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 409
            assert unavailable["code"] == "shell_job_pty_control_unavailable"
    finally:
        script_runtime.stop()

    # PTY control unavailable when control peer is closed while job still runs.
    closed_runtime = Runtime(
        tmp_path / "closed-data",
        shell_sandbox=FakePtySandbox(close_control=True),
        shell_root=tmp_path,
        client_tokens=client_tokens,
    )
    closed_info = await closed_runtime.start()
    try:
        session = await _create_session(closed_info, tmp_path)
        pty_job = await _start_job(closed_runtime, session, "hold-closed", pty=True)
        base = closed_info.api_url + f"/api/v1/sessions/{session}/shell-jobs"
        for suffix, payload in (
            ("resize", {"rows": 30, "cols": 90}),
            ("termios", {"raw": True}),
        ):
            status, unavailable = _request(
                base + f"/{pty_job.id}/{suffix}",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 409
            assert unavailable["code"] == "shell_job_pty_control_unavailable"
    finally:
        closed_runtime.stop()
