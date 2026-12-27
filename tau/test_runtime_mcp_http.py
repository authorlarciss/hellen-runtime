"""tau: runtime MCP HTTP/HTTPS config, discovery/call, redaction and cleanup."""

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
from hellen_harness.psi.contracts.beta import McpServerNotAllowedError

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import McpConfigError, McpServerConfig, Runtime

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
import mcp_fake_http_server as fake_http  # noqa: E402

STDIO_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_fake_server.py"
ENV_KEYS = (
    "HELLEN_MCP_SERVERS",
    "HELLEN_MCP_CONFIG",
    "HELLEN_MCP_SERVERS_FILE",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_TOOL_AUDIT_LOG",
)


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


def _stdio_config(tmp_path: Path, pid_file: Path) -> dict[str, object]:
    return {
        "server_id": "runtime-fake",
        "command": [sys.executable, str(STDIO_SCRIPT), str(pid_file)],
        "allowed": True,
        "timeout": 5,
        "env": {"MCP_SECRET": "stdio-env-secret"},
        "cwd": str(tmp_path),
    }


def _http_config(server_url: str, *, allowed: bool | None = True) -> dict[str, object]:
    return {
        "server_id": "http-fake",
        "transport": "http",
        "endpoint": server_url + "?token=query-secret",
        "headers": {
            "X-Api-Key": "header-secret",
            "X-Custom": "custom-value",
        },
        "bearer_token": "bearer-secret",
        "max_redirects": 3,
        "allowed": allowed,
        "timeout": 5,
    }


async def test_mcp_http_config_validation_and_config_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    bad_configs: list[object] = [
        [{"server_id": "x", "transport": "http"}],
        [{"server_id": "x", "transport": "http", "url": "ftp://example.com/mcp"}],
        [{"server_id": "x", "transport": "https", "url": "http://example.com/mcp"}],
        [{"server_id": "x", "transport": "ws", "url": "http://example.com/mcp"}],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "command": ["true"],
            }
        ],
        [{"server_id": "x", "transport": "http", "url": "http://example.com/mcp", "args": []}],
        [{"server_id": "x", "transport": "stdio", "command": ["true"], "url": "http://x/mcp"}],
        [{"server_id": "x", "transport": "stdio", "command": ["true"], "bearer_token": "secret"}],
        [{"server_id": "x", "transport": "stdio", "command": ["true"], "headers": {"X": "y"}}],
        [{"server_id": "x", "transport": "stdio", "command": ["true"], "max_redirects": 1}],
        [{"server_id": "x", "transport": "stdio"}],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "headers": {"X-Bad": "a\r\nb"},
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "headers": {"Bad Name": "v"},
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "headers": {"X": 123},
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "headers": ["not", "object"],
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "bearer_token": "bad\ntoken",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "bearer_token": "one",
                "token": "two",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "bearer_token": " ",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "max_redirects": -1,
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "max_redirects": True,
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/mcp",
                "url2": "unknown",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "type": "https",
                "url": "http://example.com/mcp",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": "http://example.com/one",
                "endpoint": "http://example.com/two",
            }
        ],
        [
            {
                "server_id": "x",
                "transport": "http",
                "url": " http://example.com/mcp",
            }
        ],
    ]
    for config in bad_configs:
        with pytest.raises(McpConfigError):
            Runtime(tmp_path / "invalid", mcp_servers=config)  # type: ignore[arg-type]

    server = fake_http.FakeMcpHttpServer().start()
    try:
        config_obj = McpServerConfig(
            server_id="object-http",
            transport="http",
            url=server.url + "?token=object-query-secret",
            headers={"Authorization": "Bearer object-header-secret"},
            bearer_token="object-bearer-secret",
            max_redirects=2,
            allowed=True,
            timeout_s=5,
        )
        runtime = Runtime(tmp_path / "object", mcp_servers=[config_obj])
        info = await runtime.start()
        try:
            assert "mcp.object-http.echo" in [item["name"] for item in info.tools]
            entry = info.mcp["servers"][0]  # type: ignore[index]
            assert entry["transport"] == "http"
            assert entry["max_redirects"] == 2
            assert "object-query-secret" not in entry["url"]
            for secret in ("object-query-secret", "object-header-secret", "object-bearer-secret"):
                assert secret not in json.dumps(info.mcp)
                assert secret not in json.dumps(ready_payload(info))
                assert secret not in repr(info)
        finally:
            runtime.stop()
    finally:
        server.stop()


async def test_mcp_mixed_stdio_http_discovery_call_redaction_reopen_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    server = fake_http.FakeMcpHttpServer().start()
    pid_file = tmp_path / "mixed.pid"
    configs = [_stdio_config(tmp_path, pid_file), _http_config(server.url)]
    runtime = Runtime(tmp_path / "mixed", mcp_servers=configs)
    info = await runtime.start()
    try:
        assert pid_file.exists()
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert _pid_alive(pid)
        tool_names = [item["name"] for item in info.tools]
        assert "mcp.runtime-fake.echo" in tool_names
        assert "mcp.http-fake.echo" in tool_names
        assert "mcp" in info.capabilities

        metadata = info.mcp
        assert metadata["enabled"] is True
        assert metadata["tools"] == ["mcp.http-fake.echo", "mcp.runtime-fake.echo"]
        servers = metadata["servers"]
        assert isinstance(servers, list)
        stdio_entry = next(item for item in servers if item["server_id"] == "runtime-fake")
        http_entry = next(item for item in servers if item["server_id"] == "http-fake")
        assert stdio_entry == {
            "server_id": "runtime-fake",
            "allowed": True,
            "timeout_s": 5.0,
        }
        assert http_entry["transport"] == "http"
        assert http_entry["allowed"] is True
        assert http_entry["timeout_s"] == 5.0
        assert http_entry["max_redirects"] == 3
        assert "query-secret" not in http_entry["url"]
        assert http_entry["url"].startswith("http://127.0.0.1:")
        assert "/mcp" in http_entry["url"]
        assert "headers" not in http_entry
        assert "bearer_token" not in http_entry
        assert "token" not in http_entry

        secret_values = (
            "query-secret",
            "header-secret",
            "bearer-secret",
            "stdio-env-secret",
            "custom-value",
        )
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["mcp"] == metadata
        assert capabilities["mcp_servers"] == servers
        assert capabilities["config"]["mcp"] == metadata
        assert "mcp" in capabilities["capabilities"]
        ready = ready_payload(info)
        assert ready["mcp"] == metadata
        for surface in (
            json.dumps(info.mcp),
            json.dumps(info.mcp_servers),
            json.dumps(info.tools),
            json.dumps(ready),
            json.dumps(capabilities),
            repr(info),
        ):
            for secret in secret_values:
                assert secret not in surface

        # Mixed discovery: both stdio and HTTP adapters expose tools and calls work.
        assert runtime.mcp_adapters
        adapter = runtime.mcp_adapters[0]
        http_call = await runtime._call_on_loop(
            adapter.call(
                ToolCall(
                    id="http-call",
                    name="mcp.http-fake.echo",
                    arguments={"text": "over http"},
                ),
                ToolContext(),
            )
        )
        assert http_call.ok is True
        assert isinstance(http_call.output, dict)
        assert http_call.output["text"] == "echo: over http"
        assert http_call.output["content"] == [{"type": "text", "text": "echo: over http"}]
        stdio_call = await runtime._call_on_loop(
            adapter.call(
                ToolCall(
                    id="stdio-call",
                    name="mcp.runtime-fake.echo",
                    arguments={"text": "over stdio"},
                ),
                ToolContext(),
            )
        )
        assert stdio_call.ok is True
        assert isinstance(stdio_call.output, dict)
        assert stdio_call.output["text"] == "echo: over stdio"

        with server.state.lock:
            requests = list(server.state.requests)
        initialize = next(
            item
            for item in requests
            if item["method"] == "POST"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "initialize"
        )
        assert initialize["headers"].get("authorization") == "Bearer bearer-secret"
        assert initialize["headers"].get("x-api-key") == "header-secret"
        assert initialize["headers"].get("x-custom") == "custom-value"
        call_request = next(
            item
            for item in requests
            if item["method"] == "POST"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "tools/call"
        )
        assert call_request["body"]["params"] == {
            "name": "echo",
            "arguments": {"text": "over http"},
        }
    finally:
        runtime.stop()
    assert await _wait_dead(pid)
    with server.state.lock:
        deleted = list(server.state.deleted_sessions)
    assert "sess-http-1" in deleted

    # Reopen runtime with the same mixed config; new HTTP session + stdio process.
    reopened = Runtime(tmp_path / "mixed-reopen", mcp_servers=configs)
    info2 = await reopened.start()
    try:
        assert "mcp.http-fake.echo" in [item["name"] for item in info2.tools]
        assert "mcp.runtime-fake.echo" in [item["name"] for item in info2.tools]
    finally:
        reopened.stop()
    with server.state.lock:
        assert len(server.state.deleted_sessions) >= 2
    pid2 = int(pid_file.read_text(encoding="utf-8"))
    assert await _wait_dead(pid2)
    server.stop()


async def test_mcp_http_allowlist_fail_closed_no_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    server = fake_http.FakeMcpHttpServer().start()
    try:
        for allowed in (None, False):
            runtime = Runtime(
                tmp_path / f"denied-{allowed}",
                mcp_servers=[_http_config(server.url, allowed=allowed)],
            )
            with pytest.raises(McpServerNotAllowedError, match="not allowlisted"):
                await runtime.start()
        with server.state.lock:
            assert server.state.requests == []
    finally:
        server.stop()
