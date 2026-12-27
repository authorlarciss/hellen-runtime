"""tau: opt-in shell sandbox config, fail-closed probe and registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.beta import (
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
)

from hellen_runtime import runtime as runtime_module
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime, ShellConfigError

ENV_KEYS = (
    "HELLEN_SHELL_SANDBOX",
    "HELLEN_SHELL_ROOT",
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_DESCRIPTION_MODEL",
    "HELLEN_TOOL_MAX_RESULT_TOKENS",
)


class FakeBwrapSandbox(SandboxBackend):
    ready = True
    probe_error: str | None = None
    raise_on_probe = False
    instances: list[FakeBwrapSandbox] = []
    probe_calls = 0

    def __init__(self) -> None:
        self.probe_calls = 0
        self.last_probe_error: str | None = None
        FakeBwrapSandbox.instances.append(self)

    @property
    def name(self) -> str:
        return "bwrap"

    def available(self) -> bool:
        return FakeBwrapSandbox.ready

    def probe(self) -> bool:
        self.probe_calls += 1
        FakeBwrapSandbox.probe_calls += 1
        if FakeBwrapSandbox.raise_on_probe:
            raise RuntimeError("bwrap probe exploded")
        if not FakeBwrapSandbox.ready:
            self.last_probe_error = FakeBwrapSandbox.probe_error or "probe false"
            return False
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        del request
        return SandboxResult(exit_code=0, stdout="fake ok")


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _install_fake(monkeypatch: pytest.MonkeyPatch) -> type[FakeBwrapSandbox]:
    FakeBwrapSandbox.ready = True
    FakeBwrapSandbox.probe_error = None
    FakeBwrapSandbox.raise_on_probe = False
    FakeBwrapSandbox.instances = []
    FakeBwrapSandbox.probe_calls = 0
    monkeypatch.setattr(runtime_module, "BwrapSandbox", FakeBwrapSandbox)
    return FakeBwrapSandbox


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


async def test_shell_sandbox_off_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)

    def forbidden_bwrap() -> BwrapSandbox:
        raise AssertionError("BwrapSandbox must not be created when shell is off")

    monkeypatch.setattr(runtime_module, "BwrapSandbox", forbidden_bwrap)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime.shell_sandbox is None
        assert runtime.shell_root is None
        assert info.shell_sandbox is None
        assert info.shell_root is None
        assert "shell.exec" not in info.capabilities
        assert "shell.exec" not in [item["name"] for item in info.tools]
        ready = ready_payload(info)
        assert ready["shell_sandbox"] is None
        assert ready["shell_root"] is None
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["shell_sandbox"] is None
        assert capabilities["shell_root"] is None
        assert capabilities["shell"]["enabled"] is False
        assert capabilities["config"]["shell_sandbox"] is None
        assert "shell.exec" not in capabilities["capabilities"]
    finally:
        runtime.stop()


async def test_shell_sandbox_bwrap_env_registers_shell_exec_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake(monkeypatch)
    monkeypatch.setenv("HELLEN_SHELL_SANDBOX", "bwrap")
    monkeypatch.setenv("HELLEN_SHELL_ROOT", str(tmp_path))
    secret = "shell-config-secret"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)

    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert fake.instances
        assert fake.instances[0].probe_calls == 1
        assert runtime.shell_sandbox == "bwrap"
        assert runtime.shell_root == tmp_path.resolve()
        assert info.shell_sandbox == "bwrap"
        assert info.shell_root == str(tmp_path.resolve())
        assert "shell.exec" in info.capabilities
        assert "shell.exec" in [item["name"] for item in info.tools]
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        assert "shell.exec" in runtime._agent.tool_registry

        ready = ready_payload(info)
        assert ready["shell_sandbox"] == "bwrap"
        assert ready["shell_root"] == str(tmp_path.resolve())
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["shell_sandbox"] == "bwrap"
        assert capabilities["shell_root"] == str(tmp_path.resolve())
        assert capabilities["shell"] == {
            "enabled": True,
            "sandbox": "bwrap",
            "root": str(tmp_path.resolve()),
            "mode": "workspace-write",
            "allow_danger_full_access": False,
            "rlimits": {
                "cpu_seconds": 30,
                "address_space_bytes": 1024 * 1024 * 1024,
                "max_processes": 256,
                "open_files": 256,
            },
        }
        assert capabilities["config"]["shell_sandbox"] == "bwrap"
        assert capabilities["config"]["shell_root"] == str(tmp_path.resolve())
        assert "shell.exec" in capabilities["capabilities"]
        for surface in (
            json.dumps(ready),
            repr(info),
            json.dumps(capabilities),
            repr(runtime._image_config),
        ):
            assert secret not in surface
    finally:
        runtime.stop()


async def test_shell_sandbox_args_override_env_and_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake(monkeypatch)
    monkeypatch.setenv("HELLEN_SHELL_SANDBOX", "bwrap")
    monkeypatch.setenv("HELLEN_SHELL_ROOT", "/env-root")

    off = Runtime(tmp_path / "off", shell_sandbox="off")
    off_info = await off.start()
    try:
        assert not fake.instances
        assert off.shell_sandbox is None
        assert off_info.shell_sandbox is None
        assert "shell.exec" not in off_info.capabilities
    finally:
        off.stop()

    arg_root = tmp_path / "arg-root"
    arg_root.mkdir()
    enabled = Runtime(
        tmp_path / "on",
        shell_sandbox="bwrap",
        shell_root=arg_root,
    )
    enabled_info = await enabled.start()
    try:
        assert fake.instances
        assert enabled_info.shell_sandbox == "bwrap"
        assert enabled_info.shell_root == str(arg_root.resolve())
        assert "shell.exec" in enabled_info.capabilities
    finally:
        enabled.stop()

    with pytest.raises(ShellConfigError):
        Runtime(tmp_path / "invalid", shell_sandbox="docker")
    with pytest.raises(ShellConfigError):
        Runtime(tmp_path / "invalid-type", shell_sandbox=123)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ["probe-false", "probe-raise"])
async def test_shell_bwrap_unavailable_fails_closed_on_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake(monkeypatch)
    if mode == "probe-false":
        fake.ready = False
        fake.probe_error = "namespaces are not permitted"
    else:
        fake.raise_on_probe = True
    monkeypatch.setenv("HELLEN_SHELL_SANDBOX", "bwrap")
    runtime = Runtime(tmp_path)
    with pytest.raises(ShellConfigError, match="bwrap.*unavailable|sandbox_unavailable"):
        await runtime.start()
    assert runtime.info is None
    assert fake.instances
    assert fake.instances[0].probe_calls == 1


async def test_custom_sandbox_backend_probe_validation(
    tmp_path: Path,
) -> None:
    class ProbeBackend(SandboxBackend):
        def __init__(self, ready: bool) -> None:
            self.ready = ready
            self.last_probe_error = None if ready else "custom unavailable"

        def probe(self) -> bool:
            return self.ready

        async def run(self, request: SandboxCommand) -> SandboxResult:
            del request
            return SandboxResult(exit_code=0, stdout="ok")

    ok = Runtime(tmp_path / "ok", shell_sandbox=ProbeBackend(True))
    ok_info = await ok.start()
    try:
        assert ok_info.shell_sandbox == "ProbeBackend"
        assert "shell.exec" in [item["name"] for item in ok_info.tools]
    finally:
        ok.stop()

    bad = Runtime(tmp_path / "bad", shell_sandbox=ProbeBackend(False))
    with pytest.raises(ShellConfigError, match="unavailable"):
        await bad.start()
    assert bad.info is None
