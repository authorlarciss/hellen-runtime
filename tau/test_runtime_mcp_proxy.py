"""tau: runtime MCP proxy_url config, safe metadata and fake proxy runtime."""

from __future__ import annotations

import json
import shutil
import ssl
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import McpConfigError, McpServerConfig, Runtime

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
import mcp_fake_oauth_server as fake_oauth  # noqa: E402
import mcp_fake_proxy as fake_proxy  # noqa: E402

ECHO_TOOL = {
    "name": "echo",
    "description": "Proxy echo tool",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def _target_server(*, require_oauth: bool = False) -> fake_oauth.FakeMcpHttpServer:
    return fake_oauth.start_fake_http_server(
        tools=[ECHO_TOOL],
        require_oauth=require_oauth,
        oauth_clients={"client-id": "client-secret"} if require_oauth else {},
    )


def _base_config(
    target: fake_oauth.FakeMcpHttpServer,
    *,
    server_id: str = "proxy-fake",
) -> dict[str, object]:
    return {
        "server_id": server_id,
        "transport": "http",
        "url": target.url,
        "allowed": True,
        "timeout": 5,
    }


def _basic_auth(username: str, password: str) -> str:
    return fake_proxy.basic_auth(username, password)


async def _call_echo(
    runtime: Runtime,
    server_id: str = "proxy-fake",
    text: str = "through proxy",
) -> Any:
    assert runtime.mcp_adapters
    adapter = runtime.mcp_adapters[0]
    return await runtime._call_on_loop(
        adapter.call(
            ToolCall(
                id="proxy-call",
                name=f"mcp.{server_id}.echo",
                arguments={"text": text},
            ),
            ToolContext(),
        )
    )


async def test_runtime_mcp_proxy_http_discovery_call_metadata_redaction_cleanup(
    tmp_path: Path,
) -> None:
    target = _target_server()
    expected_auth = _basic_auth("proxy-user-xyz", "proxy-pass-xyz")
    proxy = fake_proxy.start_fake_proxy(fake_proxy.FakeProxyState(expected_auth))
    raw_proxy = (
        proxy.url.replace(
            "http://",
            "http://proxy-user-xyz:proxy-pass-xyz@",
        )
        + "/proxy?token=proxy-query-secret-xyz"
    )
    runtime = Runtime(
        tmp_path / "http-proxy",
        mcp_servers=[
            {
                **_base_config(target),
                "proxy_url": raw_proxy,
            }
        ],
    )
    info = await runtime.start()
    try:
        assert "mcp.proxy-fake.echo" in [item["name"] for item in info.tools]
        assert "mcp.proxy" in info.capabilities
        entry = info.mcp["servers"][0]  # type: ignore[index]
        assert isinstance(entry["proxy_url"], str)
        assert entry["proxy_url"].startswith("http://127.0.0.1:")
        for secret in (
            "proxy-user-xyz",
            "proxy-pass-xyz",
            "proxy-query-secret-xyz",
        ):
            assert secret not in entry["proxy_url"]
            assert secret not in json.dumps(info.mcp)
            assert secret not in json.dumps(info.mcp_servers)
            assert secret not in json.dumps(info.tools)
            assert secret not in json.dumps(ready_payload(info))
            assert secret not in json.dumps(info.capabilities)
            assert secret not in repr(runtime._mcp_configs[0])
        result = await _call_echo(runtime, text="through proxy")
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["text"] == "echo: through proxy"
        with proxy.proxy_state.lock:
            proxy_requests = list(proxy.proxy_state.requests)
        assert proxy_requests
        assert all(
            record["headers"].get("proxy-authorization") == expected_auth
            for record in proxy_requests
        )
        assert any("/mcp HTTP/1.1" in record["line"] for record in proxy_requests)
        with target.state.lock:
            target_requests = list(target.state.requests)
        initialize = next(
            item
            for item in target_requests
            if item["path"] == "/mcp"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "initialize"
        )
        assert initialize["headers"].get("proxy-authorization") is None
    finally:
        runtime.stop()
    with target.state.lock:
        assert "sess-http-1" in target.state.deleted_sessions
    with proxy.proxy_state.lock:
        assert any(record["method"] == "DELETE" for record in proxy.proxy_state.requests)
    proxy.stop()
    target.stop()

    # Each proxy alias is accepted and maps to McpServerConfig.proxy_url.
    for alias in ("proxy", "http_proxy", "https_proxy"):
        aliased = Runtime(
            tmp_path / f"alias-{alias}",
            mcp_servers=[
                {
                    **_base_config(target, server_id="alias-proxy"),
                    alias: raw_proxy,
                }
            ],
        )
        assert aliased._mcp_configs[0].proxy_url == raw_proxy
        assert aliased._mcp_configs[0].safe_proxy_url is not None
        assert "proxy-user-xyz" not in aliased._mcp_configs[0].safe_proxy_url

    # Direct McpServerConfig object with proxy_url.
    direct = McpServerConfig(
        server_id="direct-proxy",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        allowed=True,
        proxy_url=raw_proxy,
    )
    assert direct.proxy_url == raw_proxy
    assert direct.safe_proxy_url is not None
    assert "proxy-pass-xyz" not in direct.safe_proxy_url

    # Default HTTP metadata includes proxy_url=None.
    plain_target = _target_server()
    plain_runtime = Runtime(
        tmp_path / "plain",
        mcp_servers=[_base_config(plain_target, server_id="plain-fake")],
    )
    plain_info = await plain_runtime.start()
    try:
        assert plain_info.mcp["servers"][0]["proxy_url"] is None  # type: ignore[index]
    finally:
        plain_runtime.stop()
    plain_target.stop()


async def test_runtime_mcp_proxy_validation_conflicts_stdio_and_redaction(
    tmp_path: Path,
) -> None:
    base: dict[str, object] = {
        "server_id": "validation-proxy",
        "transport": "http",
        "url": "http://127.0.0.1:1/mcp",
        "allowed": True,
        "timeout": 5,
    }
    proxy_url = "http://proxy-user:proxy-pass@127.0.0.1:8080/proxy?token=proxy-secret"

    invalid_proxy_values: list[object] = [
        123,
        True,
        ["http://127.0.0.1:8080"],
        "",
        "   ",
        "http://127.0.0.1:8080/proxy path",
        "http://127.0.0.1:8080/proxy\npath",
        "http://127.0.0.1:8080/proxy\x00path",
        "ftp://127.0.0.1:8080/proxy",
        "http://",
        "http://127.0.0.1:0/proxy",
        "http://127.0.0.1:70000/proxy",
        "http://127.0.0.1:bad/proxy",
    ]
    for value in invalid_proxy_values:
        with pytest.raises(McpConfigError):
            Runtime(
                tmp_path / "invalid",
                mcp_servers=[{**base, "proxy_url": value}],
            )

    conflict_cases: list[dict[str, object]] = [
        {"proxy_url": proxy_url, "proxy": proxy_url},
        {"proxy_url": proxy_url, "http_proxy": proxy_url},
        {"proxy": proxy_url, "https_proxy": proxy_url},
        {
            "proxy_url": "http://127.0.0.1:8080/a",
            "proxy": "http://127.0.0.1:8081/b",
        },
    ]
    for fields in conflict_cases:
        with pytest.raises(McpConfigError, match="proxy"):
            Runtime(
                tmp_path / "conflict",
                mcp_servers=[{**base, **fields}],
            )

    stdio_proxy_cases: list[dict[str, object]] = [
        {"proxy_url": proxy_url},
        {"proxy": proxy_url},
        {"http_proxy": proxy_url},
        {"https_proxy": proxy_url},
    ]
    for stdio_fields in stdio_proxy_cases:
        with pytest.raises(McpConfigError, match="proxy"):
            Runtime(
                tmp_path / "stdio-proxy",
                mcp_servers=[
                    {
                        "server_id": "stdio-proxy",
                        "command": ["true"],
                        "allowed": True,
                        **stdio_fields,
                    }
                ],
            )
        with pytest.raises(McpConfigError, match="proxy"):
            Runtime(
                tmp_path / "stdio-proxy-explicit",
                mcp_servers=[
                    {
                        "server_id": "stdio-proxy",
                        "transport": "stdio",
                        "command": ["true"],
                        "allowed": True,
                        **stdio_fields,
                    }
                ],
            )

    # Validation errors do not echo proxy credentials or query secrets.
    bad_with_secrets = (
        "ftp://proxy-user-secret:proxy-pass-secret@127.0.0.1:8080/p?q=proxy-query-secret"
    )
    with pytest.raises(McpConfigError) as error:
        Runtime(
            tmp_path / "secret-error",
            mcp_servers=[{**base, "proxy_url": bad_with_secrets}],
        )
    message = str(error.value)
    assert "proxy-user-secret" not in message
    assert "proxy-pass-secret" not in message
    assert "proxy-query-secret" not in message


def _make_cert(tmp_path: Path) -> tuple[Path, Path] | None:
    openssl = shutil.which("openssl")
    if openssl is None:
        return None
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    try:
        result = subprocess.run(
            [
                openssl,
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-nodes",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost,IP:127.0.0.1",
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not cert.exists() or not key.exists():
        return None
    return cert, key


class _TlsTarget:
    def __init__(self, server: fake_oauth.FakeMcpHttpServer, thread: threading.Thread) -> None:
        self.server = server
        self.thread = thread
        self.state = server.state
        port = int(server.server_address[1])
        self.base_url = f"https://127.0.0.1:{port}"
        self.url = self.base_url + "/mcp"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _start_tls_oauth_target(cert: Path, key: Path) -> _TlsTarget:
    state = fake_oauth.FakeMcpHttpState(
        tools=[ECHO_TOOL],
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
    )
    server = fake_oauth.FakeMcpHttpServer(state=state)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert), keyfile=str(key))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return _TlsTarget(server, thread)


async def test_runtime_mcp_proxy_https_connect_oauth_metadata_redaction_cleanup(
    tmp_path: Path,
) -> None:
    cert_pair = _make_cert(tmp_path)
    if cert_pair is None:
        pytest.skip("openssl unavailable for proxy CONNECT TLS/OAuth test")
    cert, key = cert_pair
    target = _start_tls_oauth_target(cert, key)
    expected_auth = _basic_auth("proxy-user", "proxy-pass")
    proxy = fake_proxy.start_fake_proxy(fake_proxy.FakeProxyState(expected_auth))
    raw_proxy = (
        proxy.url.replace("http://", "http://proxy-user:proxy-pass@")
        + "/proxy?token=proxy-query-secret"
    )
    runtime = Runtime(
        tmp_path / "https-proxy",
        mcp_servers=[
            {
                "server_id": "proxy-fake",
                "transport": "https",
                "url": target.url,
                "allowed": True,
                "timeout": 5,
                "ca_bundle": str(cert),
                "tls_verify": True,
                "proxy_url": raw_proxy,
                "oauth": {
                    "client_id": "client-id",
                    "client_secret": "client-secret",
                    "token_url": target.base_url + "/token",
                    "scopes": ["read"],
                },
            }
        ],
    )
    info = await runtime.start()
    try:
        assert "mcp.proxy-fake.echo" in [item["name"] for item in info.tools]
        assert "mcp.proxy" in info.capabilities
        assert "mcp.tls" in info.capabilities
        assert "mcp.oauth" in info.capabilities
        entry = info.mcp["servers"][0]  # type: ignore[index]
        assert entry["proxy_url"] == runtime._mcp_configs[0].safe_proxy_url
        for surface in (
            json.dumps(info.mcp),
            json.dumps(ready_payload(info)),
            json.dumps(info.capabilities),
            repr(runtime._mcp_configs[0]),
        ):
            for secret in (
                "proxy-user",
                "proxy-pass",
                "proxy-query-secret",
                "client-secret",
                "access-1",
            ):
                assert secret not in surface
        result = await _call_echo(runtime, text="tunneled")
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["text"] == "echo: tunneled"
        with proxy.proxy_state.lock:
            proxy_requests = list(proxy.proxy_state.requests)
            connects = list(proxy.proxy_state.connects)
        assert connects
        assert len(proxy_requests) == len(connects)
        for record in proxy_requests:
            assert record["method"] == "CONNECT"
            assert record["line"].startswith("CONNECT 127.0.0.1:")
            assert record["headers"].get("proxy-authorization") == expected_auth
        with target.state.lock:
            target_requests = list(target.state.requests)
        initialize = next(
            item
            for item in target_requests
            if item["path"] == "/mcp"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "initialize"
        )
        assert initialize["headers"].get("proxy-authorization") is None
        assert initialize["headers"].get("authorization") == "Bearer access-1"
        with target.state.lock:
            assert target.state.oauth_requests
    finally:
        runtime.stop()
    with target.state.lock:
        assert "sess-http-1" in target.state.deleted_sessions
    proxy.stop()
    target.stop()
