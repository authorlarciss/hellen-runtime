"""tau: runtime shell mode, danger opt-in and rlimits config wiring."""

from __future__ import annotations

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
    DEFAULT_RLIMITS,
    SandboxBackend,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
)

from hellen_runtime import runtime as runtime_module
from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime, ShellConfigError

ENV_KEYS = (
    "HELLEN_SHELL_SANDBOX",
    "HELLEN_SHELL_ROOT",
    "HELLEN_SHELL_MODE",
    "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
    "HELLEN_SHELL_RLIMITS",
    "HELLEN_SHELL_RLIMIT_CPU",
    "HELLEN_SHELL_RLIMIT_AS",
    "HELLEN_SHELL_RLIMIT_NPROC",
    "HELLEN_SHELL_RLIMIT_NOFILE",
    "HELLEN_SHELL_RLIMITS_CPU",
    "HELLEN_SHELL_RLIMITS_AS",
    "HELLEN_SHELL_RLIMITS_NPROC",
    "HELLEN_SHELL_RLIMITS_NOFILE",
    "HELLEN_SHELL_CPU",
    "HELLEN_SHELL_AS",
    "HELLEN_SHELL_NPROC",
    "HELLEN_SHELL_NOFILE",
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_DESCRIPTION_MODEL",
    "HELLEN_TOOL_MAX_RESULT_TOKENS",
)
DEFAULT_RLIMITS_DICT = DEFAULT_RLIMITS.to_dict()


class FakeControlSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.requests: list[SandboxCommand] = []

    @property
    def name(self) -> str:
        return "fake-control"

    def available(self) -> bool:
        return True

    def probe(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.requests.append(request)
        return SandboxResult(exit_code=0, stdout="ok\n", stderr="")


class CapturingBwrap(SandboxBackend):
    instances: list[CapturingBwrap] = []

    def __init__(
        self,
        *,
        mode: SandboxMode | str = SandboxMode.WORKSPACE_WRITE,
        allow_danger_full_access: bool = False,
        rlimits: SandboxRlimits | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.init_mode = mode
        self.init_allow = allow_danger_full_access
        self.init_rlimits = rlimits
        CapturingBwrap.instances.append(self)

    @property
    def name(self) -> str:
        return "bwrap"

    def probe(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        del request
        return SandboxResult(exit_code=0, stdout="ok")


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
) -> tuple[int, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    request = Request(url, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _tool_context(tmp_path: Path) -> ToolContext:
    return ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"shell.exec", "shell.jobs"}),
        session_id=SessionId("shell-controls"),
        role="role-assistant",
        cwd=str(tmp_path),
        metadata={},
    )


async def _call_tool(
    runtime: Runtime,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
) -> Any:
    async def call() -> Any:
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        registration = runtime._agent.tool_registry.get(name)
        handler = registration.handler
        assert handler is not None
        result = handler(
            ToolCall(id=f"call-{name}", name=name, arguments=arguments),
            context,
        )
        if inspect.isawaitable(result):
            return await result
        return result

    return await runtime._call_on_loop(call())


async def test_shell_mode_defaults_precedence_validation_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    off = Runtime(tmp_path / "off")
    off_info = await off.start()
    try:
        assert off.shell_sandbox is None
        assert off.shell_mode == "workspace-write"
        assert off.shell_sandbox_mode == "workspace-write"
        assert off.shell_allow_danger_full_access is False
        assert off.shell_rlimits == DEFAULT_RLIMITS
        assert off_info.shell_mode == "workspace-write"
        assert off_info.shell_allow_danger_full_access is False
        assert off_info.shell_rlimits == DEFAULT_RLIMITS_DICT
        assert off_info.shell["mode"] == "workspace-write"
        assert off_info.shell["allow_danger_full_access"] is False
        assert off_info.shell["rlimits"] == DEFAULT_RLIMITS_DICT
        ready = ready_payload(off_info)
        assert ready["shell_mode"] == "workspace-write"
        assert ready["shell_allow_danger_full_access"] is False
        assert ready["shell_rlimits"] == DEFAULT_RLIMITS_DICT
        assert _dict(ready["shell"])["mode"] == "workspace-write"
        status, caps = _request(off_info.api_url + "/api/v1/capabilities", token=off_info.token)
        assert status == 200
        assert caps["shell_mode"] == "workspace-write"
        assert caps["shell_allow_danger_full_access"] is False
        assert caps["shell_rlimits"] == DEFAULT_RLIMITS_DICT
        cap_shell = _dict(caps["shell"])
        assert cap_shell["mode"] == "workspace-write"
        assert cap_shell["allow_danger_full_access"] is False
        assert cap_shell["rlimits"] == DEFAULT_RLIMITS_DICT
        cap_config = _dict(caps["config"])
        assert cap_config["shell_mode"] == "workspace-write"
        assert cap_config["shell_rlimits"] == DEFAULT_RLIMITS_DICT
        assert "shell.exec" not in off_info.capabilities
    finally:
        off.stop()

    # Env mode/allow/rlimits.
    monkeypatch.setenv("HELLEN_SHELL_MODE", "read-only")
    monkeypatch.setenv("HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS", "true")
    monkeypatch.setenv(
        "HELLEN_SHELL_RLIMITS",
        json.dumps({"cpu": 7, "as_mb": 64, "nproc": 32, "nofile": 16}),
    )
    env_runtime = Runtime(tmp_path / "env", shell_sandbox="off")
    assert env_runtime.shell_mode == "read-only"
    assert env_runtime.shell_allow_danger_full_access is True
    assert env_runtime.shell_rlimits == SandboxRlimits(
        cpu_seconds=7,
        address_space_bytes=64 * 1024 * 1024,
        max_processes=32,
        open_files=16,
    )
    assert env_runtime._shell_rlimits_metadata == {
        "cpu_seconds": 7,
        "address_space_bytes": 64 * 1024 * 1024,
        "max_processes": 32,
        "open_files": 16,
    }

    # Explicit args override env for all shell controls.
    arg_runtime = Runtime(
        tmp_path / "args",
        shell_sandbox="off",
        shell_sandbox_mode="workspace-write",
        shell_allow_danger_full_access=False,
        shell_rlimits={"cpu": 9, "as": 2048, "nproc": 8, "nofile": 4},
    )
    assert arg_runtime.shell_mode == "workspace-write"
    assert arg_runtime.shell_allow_danger_full_access is False
    assert arg_runtime.shell_rlimits == SandboxRlimits(
        cpu_seconds=9,
        address_space_bytes=2048,
        max_processes=8,
        open_files=4,
    )

    rlimits_obj = SandboxRlimits(cpu=3, as_bytes=4096, nproc=2, nofile=1)
    obj_runtime = Runtime(
        tmp_path / "obj",
        shell_sandbox="off",
        shell_rlimits=rlimits_obj,
    )
    assert obj_runtime.shell_rlimits == rlimits_obj

    # Explicit None rlimits resets to defaults, overriding env.
    default_runtime = Runtime(tmp_path / "reset", shell_sandbox="off", shell_rlimits=None)
    assert default_runtime.shell_rlimits == DEFAULT_RLIMITS

    # Separate env variables (both supported prefixes) and JSON merge/conflict.
    for name in (
        "HELLEN_SHELL_RLIMITS",
        "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
        "HELLEN_SHELL_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HELLEN_SHELL_RLIMIT_CPU", "11")
    monkeypatch.setenv("HELLEN_SHELL_RLIMIT_AS", "8192")
    monkeypatch.setenv("HELLEN_SHELL_RLIMIT_NPROC", "22")
    monkeypatch.setenv("HELLEN_SHELL_RLIMIT_NOFILE", "33")
    separate = Runtime(tmp_path / "separate", shell_sandbox="off")
    assert separate.shell_rlimits == SandboxRlimits(
        cpu_seconds=11,
        address_space_bytes=8192,
        max_processes=22,
        open_files=33,
    )
    for name in (
        "HELLEN_SHELL_RLIMIT_CPU",
        "HELLEN_SHELL_RLIMIT_AS",
        "HELLEN_SHELL_RLIMIT_NPROC",
        "HELLEN_SHELL_RLIMIT_NOFILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HELLEN_SHELL_CPU", "12")
    monkeypatch.setenv("HELLEN_SHELL_NOFILE", "44")
    short = Runtime(tmp_path / "short-env", shell_sandbox="off")
    assert short.shell_rlimits == SandboxRlimits(cpu_seconds=12, open_files=44)

    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_SHELL_RLIMITS", "{}")
    empty = Runtime(tmp_path / "empty-limits", shell_sandbox="off")
    assert empty.shell_rlimits == SandboxRlimits()

    _clear_env(monkeypatch)
    for bad_mode in ("docker", "read_write", 123):
        with pytest.raises(ShellConfigError, match="shell_sandbox_mode"):
            Runtime(
                tmp_path / "bad-mode",
                shell_sandbox="off",
                shell_sandbox_mode=bad_mode,  # type: ignore[arg-type]
            )
    monkeypatch.setenv("HELLEN_SHELL_MODE", "bogus")
    with pytest.raises(ShellConfigError, match="shell_sandbox_mode"):
        Runtime(tmp_path / "bad-env-mode", shell_sandbox="off")
    monkeypatch.delenv("HELLEN_SHELL_MODE")
    monkeypatch.setenv("HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS", "maybe")
    with pytest.raises(ShellConfigError, match="HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS"):
        Runtime(tmp_path / "bad-env-bool", shell_sandbox="off")
    monkeypatch.delenv("HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS")
    with pytest.raises(ShellConfigError, match="shell_allow_danger_full_access"):
        Runtime(
            tmp_path / "bad-arg-bool",
            shell_sandbox="off",
            shell_allow_danger_full_access="yes",  # type: ignore[arg-type]
        )

    bad_rlimits_env = [
        "not-json",
        "[]",
        '"string"',
        json.dumps({"unknown": 1}),
        json.dumps({"cpu": 0}),
        json.dumps({"cpu": -1}),
        json.dumps({"cpu": True}),
        json.dumps({"cpu": 1.5}),
    ]
    for raw in bad_rlimits_env:
        monkeypatch.setenv("HELLEN_SHELL_RLIMITS", raw)
        with pytest.raises(ShellConfigError):
            Runtime(tmp_path / "bad-env-limits", shell_sandbox="off")
    monkeypatch.delenv("HELLEN_SHELL_RLIMITS")
    for bad_rlimits in (["cpu"], {"cpu": 0}, {"cpu": True}, {"unknown": 1}):
        with pytest.raises(ShellConfigError):
            Runtime(
                tmp_path / "bad-arg-limits",
                shell_sandbox="off",
                shell_rlimits=bad_rlimits,  # type: ignore[arg-type]
            )
    monkeypatch.setenv("HELLEN_SHELL_RLIMIT_CPU", "nope")
    with pytest.raises(ShellConfigError, match="HELLEN_SHELL_RLIMIT_CPU"):
        Runtime(tmp_path / "bad-sep-env", shell_sandbox="off")


async def test_shell_runtime_passes_controls_to_build_runtime_only_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    captured: list[dict[str, Any]] = []
    runtime_module_any: Any = runtime_module
    original = runtime_module_any.build_runtime

    async def spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(dict(kwargs))
        return await original(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "build_runtime", spy)

    off = Runtime(tmp_path / "off", shell_sandbox="off")
    await off.start()
    try:
        assert captured
        assert "shell_sandbox_mode" not in captured[-1]
        assert "shell_allow_danger_full_access" not in captured[-1]
        assert "shell_rlimits" not in captured[-1]
    finally:
        off.stop()

    sandbox = FakeControlSandbox()
    enabled = Runtime(
        tmp_path / "enabled",
        shell_sandbox=sandbox,
        shell_root=tmp_path,
        shell_sandbox_mode="read-only",
        shell_allow_danger_full_access=True,
        shell_rlimits={"cpu": 5, "as": 65536, "nproc": 8, "nofile": 16},
    )
    info = await enabled.start()
    try:
        assert captured
        kwargs = captured[-1]
        assert kwargs["shell_sandbox_mode"] == SandboxMode.READ_ONLY
        assert kwargs["shell_allow_danger_full_access"] is True
        assert kwargs["shell_rlimits"] == SandboxRlimits(
            cpu_seconds=5,
            address_space_bytes=65536,
            max_processes=8,
            open_files=16,
        )
        assert enabled.shell_job_manager is not None
        assert enabled.shell_job_manager.mode == SandboxMode.READ_ONLY
        assert enabled.shell_job_manager.allow_danger_full_access is True
        assert enabled.shell_job_manager.rlimits == kwargs["shell_rlimits"]
        assert info.shell["mode"] == "read-only"
        assert info.shell["allow_danger_full_access"] is True
        assert info.shell["rlimits"] == {
            "cpu_seconds": 5,
            "address_space_bytes": 65536,
            "max_processes": 8,
            "open_files": 16,
        }
    finally:
        enabled.stop()

    # BwrapSandbox gets mode/allow/rlimits when constructed for shell_sandbox=bwrap.
    CapturingBwrap.instances = []
    monkeypatch.setattr(runtime_module, "BwrapSandbox", CapturingBwrap)
    bwrap = Runtime(
        tmp_path / "bwrap",
        shell_sandbox="bwrap",
        shell_root=tmp_path,
        shell_sandbox_mode="workspace-write",
        shell_allow_danger_full_access=True,
        shell_rlimits={"cpu": 4},
    )
    bwrap_info = await bwrap.start()
    try:
        assert CapturingBwrap.instances
        instance = CapturingBwrap.instances[0]
        assert instance.init_mode == SandboxMode.WORKSPACE_WRITE
        assert instance.init_allow is True
        assert instance.init_rlimits == SandboxRlimits(cpu_seconds=4)
        assert bwrap_info.shell_mode == "workspace-write"
    finally:
        bwrap.stop()


@pytest.mark.parametrize("mode_value", ["read-only", "workspace-write"])
async def test_shell_mode_read_only_and_workspace_write_execute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str,
) -> None:
    _clear_env(monkeypatch)
    sandbox = FakeControlSandbox()
    rlimits = SandboxRlimits(cpu_seconds=6, address_space_bytes=4096, max_processes=4, open_files=8)
    runtime = Runtime(
        tmp_path / mode_value,
        shell_sandbox=sandbox,
        shell_root=tmp_path,
        shell_sandbox_mode=mode_value,
        shell_rlimits=rlimits,
    )
    info = await runtime.start()
    try:
        assert info.shell["mode"] == mode_value
        result = await _call_tool(
            runtime,
            "shell.exec",
            {"command": "echo hi"},
            _tool_context(tmp_path),
        )
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["sandbox_mode"] == mode_value
        assert sandbox.requests
        assert sandbox.requests[-1].mode == SandboxMode(mode_value)
        assert sandbox.requests[-1].rlimits == rlimits
    finally:
        runtime.stop()


async def test_shell_danger_full_access_denied_by_default_and_explicit_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    denied_sandbox = FakeControlSandbox()
    denied = Runtime(
        tmp_path / "denied",
        shell_sandbox=denied_sandbox,
        shell_root=tmp_path,
        shell_sandbox_mode="danger-full-access",
    )
    denied_info = await denied.start()
    try:
        assert denied.shell_mode == "danger-full-access"
        assert denied.shell_allow_danger_full_access is False
        assert denied_info.shell["mode"] == "danger-full-access"
        assert denied_info.shell["allow_danger_full_access"] is False
        result = await _call_tool(
            denied,
            "shell.exec",
            {"command": "echo danger"},
            _tool_context(tmp_path),
        )
        assert result.ok is False
        assert result.error_code == "danger_full_access_denied"
        assert not denied_sandbox.requests
        job_result = await _call_tool(
            denied,
            "shell.job_start",
            {"command": "echo danger"},
            _tool_context(tmp_path),
        )
        assert job_result.ok is False
        assert job_result.error_code == "danger_full_access_denied"
        assert not denied_sandbox.requests
    finally:
        denied.stop()

    explicit_sandbox = FakeControlSandbox()
    explicit = Runtime(
        tmp_path / "explicit",
        shell_sandbox=explicit_sandbox,
        shell_root=tmp_path,
        shell_sandbox_mode="danger-full-access",
        shell_allow_danger_full_access=True,
    )
    explicit_info = await explicit.start()
    try:
        assert explicit.shell_mode == "danger-full-access"
        assert explicit.shell_allow_danger_full_access is True
        assert explicit_info.shell["allow_danger_full_access"] is True
        assert explicit.shell_job_manager is not None
        assert explicit.shell_job_manager.mode == SandboxMode.DANGER_FULL_ACCESS
        assert explicit.shell_job_manager.allow_danger_full_access is True
        result = await _call_tool(
            explicit,
            "shell.exec",
            {"command": "echo danger"},
            _tool_context(tmp_path),
        )
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["sandbox_mode"] == "danger-full-access"
        assert explicit_sandbox.requests
        assert explicit_sandbox.requests[-1].mode == SandboxMode.DANGER_FULL_ACCESS
    finally:
        explicit.stop()


def test_shell_cli_parser_shell_mode_allow_and_rlimits(tmp_path: Path) -> None:
    parsed = _parser().parse_args(
        [
            "--data-dir",
            str(tmp_path),
            "--shell-mode",
            "read-only",
            "--shell-allow-danger-full-access",
            "--shell-rlimits",
            '{"cpu": 5, "nofile": 10}',
        ]
    )
    assert parsed.shell_sandbox_mode == "read-only"
    assert parsed.shell_allow_danger_full_access is True
    assert parsed.shell_rlimits == '{"cpu": 5, "nofile": 10}'

    default = _parser().parse_args(["--data-dir", str(tmp_path)])
    assert default.shell_sandbox_mode is not None
    assert not isinstance(default.shell_sandbox_mode, str)
    assert default.shell_allow_danger_full_access is not None
    assert not isinstance(default.shell_allow_danger_full_access, bool)
    assert not isinstance(default.shell_rlimits, str)

    denied = _parser().parse_args(
        [
            "--data-dir",
            str(tmp_path),
            "--shell-sandbox-mode",
            "danger-full-access",
            "--no-shell-allow-danger-full-access",
        ]
    )
    assert denied.shell_sandbox_mode == "danger-full-access"
    assert denied.shell_allow_danger_full_access is False

    with pytest.raises(SystemExit):
        _parser().parse_args(["--data-dir", str(tmp_path), "--shell-mode", "docker"])


async def test_shell_metadata_capabilities_redaction_no_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "shell-controls-secret-key"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    monkeypatch.setenv("HELLEN_SHELL_SANDBOX", "off")
    monkeypatch.setenv("HELLEN_SHELL_MODE", "workspace-write")
    monkeypatch.setenv(
        "HELLEN_SHELL_RLIMITS",
        json.dumps({"cpu": 8, "as": 1024, "nproc": 5, "nofile": 6}),
    )
    runtime = Runtime(tmp_path / "redact")
    info = await runtime.start()
    try:
        ready = ready_payload(info)
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        for surface in (
            json.dumps(info.shell),
            json.dumps(ready),
            json.dumps(caps),
            repr(info),
            repr(runtime.shell_rlimits),
        ):
            assert secret not in surface
        assert info.shell["rlimits"] == {
            "cpu_seconds": 8,
            "address_space_bytes": 1024,
            "max_processes": 5,
            "open_files": 6,
        }
    finally:
        runtime.stop()
