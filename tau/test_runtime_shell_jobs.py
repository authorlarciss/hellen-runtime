"""tau: runtime shell job tools, metadata, capabilities and cleanup."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import SessionId, ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import (
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
)

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

ENV_KEYS = (
    "HELLEN_SHELL_SANDBOX",
    "HELLEN_SHELL_ROOT",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_TOOL_AUDIT_LOG",
)
JOB_TOOLS = {
    "shell.job_start",
    "shell.job_status",
    "shell.job_input",
    "shell.job_resize",
    "shell.job_termios",
    "shell.job_output",
    "shell.job_kill",
    "shell.job_list",
}
SHELL_TOOLS = {"shell.exec", *JOB_TOOLS}


class FakeJobSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.close_calls = 0
        self.run_commands: list[str] = []
        self.instances = 0

    @property
    def name(self) -> str:
        return "fake-job-sandbox"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        self.instances += 1
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.run_commands.append(request.command)
        if request.command.startswith("hold"):
            await asyncio.sleep(60)
        return SandboxResult(exit_code=0, stdout="job-output\n", stderr="job-err\n")

    async def close(self) -> None:
        self.close_calls += 1


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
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


async def _call_job_tool(
    runtime: Runtime,
    name: str,
    arguments: dict[str, Any],
    *,
    session_id: str,
    cwd: Path,
) -> Any:
    async def call() -> Any:
        assert runtime._agent is not None
        registry = runtime._agent.tool_registry
        assert registry is not None
        registration = registry.get(name)
        handler = registration.handler
        assert handler is not None
        context = ToolContext(
            actor=Actor.USER,
            scopes=frozenset({"shell.jobs", "shell.exec"}),
            session_id=SessionId(session_id),
            cwd=str(cwd),
            metadata={},
        )
        result = handler(
            ToolCall(id=f"call-{name}", name=name, arguments=arguments),
            context,
        )
        if inspect.isawaitable(result):
            return await result
        return result

    return await runtime._call_on_loop(call())


async def _wait_job_done(
    runtime: Runtime,
    job_id: str,
    *,
    session_id: str,
    cwd: Path,
    target: str = "completed",
) -> dict[str, Any]:
    for _ in range(100):
        result = await _call_job_tool(
            runtime,
            "shell.job_status",
            {"job_id": job_id},
            session_id=session_id,
            cwd=cwd,
        )
        assert result.ok is True
        assert isinstance(result.output, dict)
        if result.output["status"] == target:
            return result.output
        if result.output["status"] != "running":
            raise AssertionError(f"unexpected job status: {result.output}")
        await runtime._call_on_loop(asyncio.sleep(0.02))
    raise AssertionError(f"job {job_id} did not reach {target}")


async def test_shell_jobs_tools_capabilities_metadata_lifecycle_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    sandbox = FakeJobSandbox()
    runtime = Runtime(tmp_path / "data", shell_sandbox=sandbox, shell_root=tmp_path)
    info = await runtime.start()
    try:
        tool_names = {item["name"] for item in info.tools}
        assert tool_names >= SHELL_TOOLS
        assert {"shell.jobs", *SHELL_TOOLS} <= set(info.capabilities)
        assert runtime.shell_job_manager is not None
        assert runtime.job_manager is runtime.shell_job_manager

        expected_job_tools = sorted(JOB_TOOLS)
        expected_shell_tools = tuple(sorted(SHELL_TOOLS))
        assert info.shell_jobs == {
            "enabled": True,
            "manifest": "shell.jobs",
            "tools": expected_job_tools,
            "cleanup_on_stop": True,
        }
        assert info.shell_tools == expected_shell_tools

        ready = ready_payload(info)
        assert ready["shell_jobs"] == info.shell_jobs
        assert ready["shell_tools"] == list(info.shell_tools)
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["shell_jobs"] == info.shell_jobs
        assert capabilities["shell_tools"] == list(info.shell_tools)
        assert capabilities["config"]["shell_jobs"] == info.shell_jobs
        assert capabilities["config"]["shell_tools"] == list(info.shell_tools)
        assert {"shell.jobs", *SHELL_TOOLS} <= set(capabilities["capabilities"])
        assert {item["name"] for item in capabilities["tools"]} >= SHELL_TOOLS
        for surface in (
            json.dumps(info.shell_jobs),
            json.dumps(ready),
            json.dumps(capabilities),
            repr(info),
        ):
            assert "command" not in json.dumps(info.shell_jobs)
            assert "env" not in surface

        # Start a quick job, poll status, read bounded output, list jobs.
        started = await _call_job_tool(
            runtime,
            "shell.job_start",
            {"command": "echo job"},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert started.ok is True
        assert isinstance(started.output, dict)
        job_id = str(started.output["job_id"])
        assert started.output["session_id"] == "s-jobs"
        assert started.output["owner"] == "shared"
        assert started.output["command"] == "echo job"
        completed = await _wait_job_done(
            runtime,
            job_id,
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert completed["status"] == "completed"
        assert completed["exit_code"] == 0
        assert completed["stdout"] == "job-output\n"
        assert completed["stderr"] == "job-err\n"
        output = await _call_job_tool(
            runtime,
            "shell.job_output",
            {"job_id": job_id, "offset": 0, "limit": 4},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert output.ok is True
        assert isinstance(output.output, dict)
        assert output.output["stdout"] == "job-"
        assert output.output["stderr"] == "job-"
        listed = await _call_job_tool(
            runtime,
            "shell.job_list",
            {},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert listed.ok is True
        assert isinstance(listed.output, dict)
        assert [item["job_id"] for item in listed.output["jobs"]] == [job_id]
        assert listed.output["count"] == 1

        # Long-running job is cancelled by stop cleanup; shared sandbox is not closed.
        holding = await _call_job_tool(
            runtime,
            "shell.job_start",
            {"command": "hold forever"},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert holding.ok is True
        hold_job_id = str(holding.output["job_id"])
        status_result = await _call_job_tool(
            runtime,
            "shell.job_status",
            {"job_id": hold_job_id},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert status_result.ok is True
        assert status_result.output["status"] == "running"
        killed = await _call_job_tool(
            runtime,
            "shell.job_kill",
            {"job_id": hold_job_id},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert killed.ok is True
        assert killed.output["status"] == "killed"

        holding2 = await _call_job_tool(
            runtime,
            "shell.job_start",
            {"command": "hold until stop"},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert holding2.ok is True
        assert runtime.shell_job_manager.jobs
    finally:
        runtime.stop()
    assert sandbox.close_calls == 0
    assert runtime.shell_job_manager is not None
    assert runtime.shell_job_manager.jobs == ()

    # Reopen with the same shared sandbox: jobs are in-memory/empty, tools work again.
    reopened = Runtime(
        tmp_path / "reopen",
        shell_sandbox=sandbox,
        shell_root=tmp_path,
    )
    reopened_info = await reopened.start()
    try:
        assert {item["name"] for item in reopened_info.tools} >= SHELL_TOOLS
        assert reopened_info.shell_jobs["enabled"] is True
        assert reopened_info.shell_jobs["tools"] == expected_job_tools
        assert reopened.shell_job_manager is not None
        assert reopened.shell_job_manager.jobs == ()
        started2 = await _call_job_tool(
            reopened,
            "shell.job_start",
            {"command": "echo reopened"},
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert started2.ok is True
        job2 = str(started2.output["job_id"])
        assert job2 != job_id
        completed2 = await _wait_job_done(
            reopened,
            job2,
            session_id="s-jobs",
            cwd=tmp_path,
        )
        assert completed2["status"] == "completed"
        assert completed2["stdout"] == "job-output\n"
    finally:
        reopened.stop()
    assert sandbox.close_calls == 0
    assert reopened.shell_job_manager is not None
    assert reopened.shell_job_manager.jobs == ()


async def test_shell_jobs_absent_without_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "off", shell_sandbox="off")
    info = await runtime.start()
    try:
        tool_names = {item["name"] for item in info.tools}
        assert not (JOB_TOOLS & tool_names)
        assert "shell.exec" not in tool_names
        assert "shell.jobs" not in info.capabilities
        assert not (JOB_TOOLS & set(info.capabilities))
        assert info.shell_jobs == {
            "enabled": False,
            "manifest": "shell.jobs",
            "tools": [],
            "cleanup_on_stop": True,
        }
        assert info.shell_tools == ()
        assert runtime.shell_job_manager is None
        ready = ready_payload(info)
        assert ready["shell_jobs"] == info.shell_jobs
        assert ready["shell_tools"] == []
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["shell_jobs"] == info.shell_jobs
        assert capabilities["shell_tools"] == []
        assert "shell.jobs" not in capabilities["capabilities"]
    finally:
        runtime.stop()
