"""tau: opt-in runtime browser and MCP configuration."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import (
    BrowserUnavailableError,
    McpServerNotAllowedError,
)

from hellen_runtime import runtime as runtime_module
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import (
    BrowserConfigError,
    McpConfigError,
    Runtime,
)

SCRIPT = Path(__file__).parent / "fixtures" / "mcp_fake_server.py"
ENV_KEYS = (
    "HELLEN_BROWSER_ALLOWED_DOMAINS",
    "HELLEN_BROWSER_ALLOW_PRIVATE",
    "HELLEN_MCP_SERVERS",
    "HELLEN_MCP_CONFIG",
    "HELLEN_MCP_SERVERS_FILE",
    "HELLEN_MODEL_API_KEY",
)


class FakeBrowserBackend:
    instances: list[FakeBrowserBackend] = []

    def __init__(
        self,
        *,
        driver: Any | None = None,
        allowed_domains: Any = None,
        timeout_s: float = 30.0,
        allow_private: bool = False,
        resolver: Any = None,
    ) -> None:
        self.allowed_domains = tuple(allowed_domains or ())
        self.allow_private = allow_private
        self.timeout_s = timeout_s
        self.resolver = resolver
        self.navigate_calls: list[str] = []
        self.closed = False
        self.unavailable = False
        FakeBrowserBackend.instances.append(self)

    async def ensure_available(self) -> None:
        if self.unavailable:
            raise BrowserUnavailableError("fake browser unavailable")

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        self.navigate_calls.append(url)
        return {"url": url, "session_id": session_id}

    async def close_session(self, session_id: str) -> None:
        del session_id

    async def close(self) -> None:
        self.closed = True


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _install_fake_browser(monkeypatch: pytest.MonkeyPatch) -> type[FakeBrowserBackend]:
    FakeBrowserBackend.instances = []
    monkeypatch.setattr(runtime_module, "PlaywrightBrowserBackend", FakeBrowserBackend)
    return FakeBrowserBackend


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


async def _browser_call(
    tool: Any,
    url: str,
    tmp_path: Path,
) -> Any:
    return await tool.call(
        ToolCall(
            id="browser-call",
            name="browser.navigate",
            arguments={"url": url},
        ),
        ToolContext(scopes=frozenset({"browser"}), cwd=str(tmp_path)),
    )


def _pid_alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    try:
        return stat.read_text(encoding="utf-8").split()[2] != "Z"
    except (OSError, IndexError):
        return False


async def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.05)
    return not _pid_alive(pid)


def _mcp_config(
    tmp_path: Path,
    pid_file: Path,
    *,
    allowed: bool | None = True,
) -> dict[str, object]:
    return {
        "server_id": "runtime-fake",
        "command": [sys.executable, str(SCRIPT), str(pid_file)],
        "allowed": allowed,
        "timeout": 5,
        "env": {"MCP_SECRET": "mcp-super-secret"},
        "cwd": str(tmp_path),
    }


async def test_browser_off_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)

    def forbidden_backend(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("browser backend must not be created when browser is off")

    monkeypatch.setattr(runtime_module, "PlaywrightBrowserBackend", forbidden_backend)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert runtime.browser_tool is None
        assert info.browser == {
            "enabled": False,
            "allowed_domains": [],
            "allow_private": False,
        }
        assert "browser" not in info.capabilities
        assert not any(str(item["name"]).startswith("browser.") for item in info.tools)
        ready = ready_payload(info)
        assert ready["browser"] == info.browser
        assert ready["browser_enabled"] is False
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["browser"] == info.browser
        assert capabilities["browser_enabled"] is False
        assert "browser" not in capabilities["capabilities"]
        assert capabilities["config"]["browser"] == info.browser
    finally:
        runtime.stop()


async def test_browser_env_registration_allowlist_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake_browser(monkeypatch)
    monkeypatch.setenv("HELLEN_BROWSER_ALLOWED_DOMAINS", "example.com, *.Example.org")
    monkeypatch.setenv("HELLEN_BROWSER_ALLOW_PRIVATE", "1")
    secret = "browser-config-secret"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)

    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert fake.instances
        backend = fake.instances[0]
        assert backend.allowed_domains == ("example.com", "*.example.org")
        assert backend.allow_private is True
        assert runtime.browser_tool is not None
        assert runtime.browser_tool._blob_store is runtime.blob_store
        assert info.browser == {
            "enabled": True,
            "allowed_domains": ["example.com", "*.example.org"],
            "allow_private": True,
            "tools": sorted(
                [
                    "browser.click",
                    "browser.close",
                    "browser.navigate",
                    "browser.read_text",
                    "browser.screenshot",
                    "browser.snapshot",
                    "browser.type",
                ]
            ),
        }
        assert "browser" in info.capabilities
        browser_tools = [
            str(item["name"]) for item in info.tools if str(item["name"]).startswith("browser.")
        ]
        assert len(browser_tools) >= 7
        ready = ready_payload(info)
        assert ready["browser"] == info.browser
        assert ready["browser_enabled"] is True
        assert ready["browser_allowed_domains"] == ["example.com", "*.example.org"]
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["browser"] == info.browser
        assert capabilities["browser_enabled"] is True
        assert capabilities["browser_allowed_domains"] == ["example.com", "*.example.org"]
        assert capabilities["browser_allow_private"] is True
        assert capabilities["config"]["browser"] == info.browser
        assert "browser" in capabilities["capabilities"]
        for surface in (json.dumps(ready), repr(info), json.dumps(capabilities)):
            assert secret not in surface
    finally:
        runtime.stop()
        assert fake.instances[0].closed is True


async def test_browser_default_deny_and_unavailable_fail_closed_at_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake_browser(monkeypatch)
    runtime = Runtime(
        tmp_path / "deny",
        browser_allowed_domains=(),
        browser_allow_private=False,
    )
    info = await runtime.start()
    try:
        assert info.browser["enabled"] is True
        assert info.browser["allowed_domains"] == []
        assert runtime.browser_tool is not None
        result = await _browser_call(
            runtime.browser_tool,
            "https://example.com/",
            tmp_path,
        )
        assert result.ok is False
        assert result.error_code == "permission_denied"
        assert "allowlist" in (result.error or "")
        assert not fake.instances[0].navigate_calls
    finally:
        runtime.stop()

    _clear_env(monkeypatch)
    fake2 = _install_fake_browser(monkeypatch)
    unavailable_runtime = Runtime(
        tmp_path / "unavailable",
        browser_allowed_domains=("example.com",),
        # DNS for example.com may resolve to benchmark/private space in CI;
        # this branch tests unavailable backend, not SSRF classification.
        browser_allow_private=True,
    )
    unavailable_info = await unavailable_runtime.start()
    try:
        assert unavailable_info.browser["enabled"] is True
        fake2.instances[0].unavailable = True
        assert unavailable_runtime.browser_tool is not None
        result = await _browser_call(
            unavailable_runtime.browser_tool,
            "https://example.com/",
            tmp_path,
        )
        assert result.ok is False
        assert result.error_code == "browser_unavailable"
    finally:
        unavailable_runtime.stop()


async def test_browser_args_override_env_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    fake = _install_fake_browser(monkeypatch)
    monkeypatch.setenv("HELLEN_BROWSER_ALLOWED_DOMAINS", "env.example")
    runtime = Runtime(
        tmp_path / "arg",
        browser_allowed_domains="arg.example,*.arg.example",
        browser_allow_private=False,
    )
    info = await runtime.start()
    try:
        assert info.browser["allowed_domains"] == ["arg.example", "*.arg.example"]
        assert info.browser["allow_private"] is False
        assert fake.instances[0].allowed_domains == ("arg.example", "*.arg.example")
    finally:
        runtime.stop()

    for kwargs in (
        {"browser_allowed_domains": [123]},
        {"browser_allowed_domains": "ok.example", "browser_allow_private": "yes"},
    ):
        with pytest.raises(BrowserConfigError):
            Runtime(tmp_path / "invalid", **kwargs)
    monkeypatch.setenv("HELLEN_BROWSER_ALLOW_PRIVATE", "sometimes")
    with pytest.raises(BrowserConfigError):
        Runtime(tmp_path / "invalid-env", browser_allowed_domains="example.com")


async def test_mcp_fake_server_tools_metadata_cleanup_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    pid_file = tmp_path / "mcp.pid"
    runtime = Runtime(
        tmp_path / "data",
        mcp_servers=[_mcp_config(tmp_path, pid_file, allowed=True)],
    )
    info = await runtime.start()
    try:
        assert pid_file.exists()
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert _pid_alive(pid)
        tool_names = [item["name"] for item in info.tools]
        assert "mcp.runtime-fake.echo" in tool_names
        assert "mcp" in info.capabilities
        metadata = info.mcp
        assert metadata["enabled"] is True
        assert metadata["tools"] == ["mcp.runtime-fake.echo"]
        servers = metadata["servers"]
        assert isinstance(servers, list)
        assert servers == [
            {
                "server_id": "runtime-fake",
                "allowed": True,
                "timeout_s": 5.0,
            }
        ]
        ready = ready_payload(info)
        assert ready["mcp"] == metadata
        assert ready["mcp_enabled"] is True
        assert "mcp-super-secret" not in json.dumps(ready)
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["mcp"] == metadata
        assert capabilities["mcp_enabled"] is True
        assert capabilities["mcp_servers"] == servers
        assert capabilities["config"]["mcp"] == metadata
        assert "mcp" in capabilities["capabilities"]
        for surface in (json.dumps(ready), repr(info), json.dumps(capabilities)):
            assert "mcp-super-secret" not in surface
        assert runtime.mcp_adapters
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        assert "mcp.runtime-fake.echo" in runtime._agent.tool_registry
    finally:
        runtime.stop()
    assert await _wait_dead(pid)


async def test_mcp_env_json_file_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    pid_file = tmp_path / "mcp-env.pid"
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        json.dumps({"servers": [_mcp_config(tmp_path, pid_file, allowed=True)]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HELLEN_MCP_SERVERS", str(config_path))
    runtime = Runtime(tmp_path / "env-file")
    info = await runtime.start()
    try:
        assert "mcp.runtime-fake.echo" in [item["name"] for item in info.tools]
        assert info.mcp["enabled"] is True
        assert list(info.mcp_servers) == [
            {
                "server_id": "runtime-fake",
                "allowed": True,
                "timeout_s": 5.0,
            }
        ]
    finally:
        runtime.stop()
    if pid_file.exists():
        assert await _wait_dead(int(pid_file.read_text(encoding="utf-8")))

    _clear_env(monkeypatch)
    pid_file2 = tmp_path / "mcp-inline.pid"
    inline = json.dumps([_mcp_config(tmp_path, pid_file2, allowed=True)])
    monkeypatch.setenv("HELLEN_MCP_SERVERS", inline)
    runtime2 = Runtime(tmp_path / "env-json")
    info2 = await runtime2.start()
    try:
        assert "mcp.runtime-fake.echo" in [item["name"] for item in info2.tools]
    finally:
        runtime2.stop()
    if pid_file2.exists():
        assert await _wait_dead(int(pid_file2.read_text(encoding="utf-8")))


async def test_mcp_allowlist_default_deny_without_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    pid_file = tmp_path / "denied.pid"
    runtime = Runtime(
        tmp_path / "denied",
        mcp_servers=[_mcp_config(tmp_path, pid_file, allowed=None)],
    )
    with pytest.raises(McpServerNotAllowedError, match="not allowlisted"):
        await runtime.start()
    assert not pid_file.exists()

    denied = Runtime(
        tmp_path / "false",
        mcp_servers=[_mcp_config(tmp_path, pid_file, allowed=False)],
    )
    with pytest.raises(McpServerNotAllowedError, match="not allowlisted"):
        await denied.start()
    assert not pid_file.exists()


async def test_mcp_config_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    bad_configs: list[object] = [
        "[not json",
        str(tmp_path / "missing.json"),
        [{"server_id": "x"}],
        [{"server_id": "x", "command": ["true"], "unknown": 1}],
        [{"server_id": "x", "command": ["true"], "timeout": 0}],
        [{"server_id": "x", "command": ["true"], "allowed": "yes"}],
        [{"server_id": "x", "command": ["true"], "args": "not-a-list"}],
        [
            {"server_id": "x", "command": ["true"]},
            {"server_id": "x", "command": ["true"]},
        ],
        {"servers": "not-a-list"},
    ]
    for config in bad_configs:
        with pytest.raises(McpConfigError):
            Runtime(tmp_path / "invalid", mcp_servers=config)  # type: ignore[arg-type]
