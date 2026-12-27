"""tau: runtime MCP TLS config, warning, safe metadata and HTTPS OAuth."""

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

ECHO_TOOL = {
    "name": "echo",
    "description": "TLS echo tool",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def _oauth_server(*, require_oauth: bool = True) -> fake_oauth.FakeMcpHttpServer:
    return fake_oauth.start_fake_http_server(
        tools=[ECHO_TOOL],
        require_oauth=require_oauth,
        oauth_clients={"client-id": "client-secret"},
    )


def _oauth_config(server: fake_oauth.FakeMcpHttpServer) -> dict[str, object]:
    return {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "token_url": server.base_url + "/token",
        "scopes": ["read"],
        "token_headers": {"X-Token-Header": "token-header-secret"},
    }


def _base_config(server: fake_oauth.FakeMcpHttpServer) -> dict[str, object]:
    return {
        "server_id": "tls-fake",
        "transport": "http",
        "url": server.url,
        "allowed": True,
        "timeout": 5,
        "oauth": _oauth_config(server),
    }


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


class _TlsServer:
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


def _start_tls_server(
    cert: Path,
    key: Path,
    *,
    require_oauth: bool = True,
) -> _TlsServer:
    state = fake_oauth.FakeMcpHttpState(
        tools=[ECHO_TOOL],
        require_oauth=require_oauth,
        oauth_clients={"client-id": "client-secret"} if require_oauth else {},
    )
    server = fake_oauth.FakeMcpHttpServer(state=state)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert), keyfile=str(key))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return _TlsServer(server, thread)


async def _call_echo(runtime: Runtime, server_id: str = "tls-fake", text: str = "hello") -> Any:
    assert runtime.mcp_adapters
    adapter = runtime.mcp_adapters[0]
    return await runtime._call_on_loop(
        adapter.call(
            ToolCall(
                id="tls-call",
                name=f"mcp.{server_id}.echo",
                arguments={"text": text},
            ),
            ToolContext(),
        )
    )


async def test_runtime_mcp_tls_metadata_aliases_warning_and_validation(
    tmp_path: Path,
) -> None:
    server = _oauth_server()
    cert_path = tmp_path / "ca.pem"
    cert_path.write_text("dummy CA file for metadata/validation test\n", encoding="utf-8")

    default_runtime = Runtime(
        tmp_path / "default",
        mcp_servers=[
            {
                **_base_config(server),
                "caBundle": str(cert_path),
                "tlsVerify": True,
            }
        ],
    )
    default_info = await default_runtime.start()
    try:
        entry = default_info.mcp["servers"][0]  # type: ignore[index]
        assert entry["ca_bundle"] == str(cert_path)
        assert entry["tls_verify"] is True
        assert entry["tls_insecure"] is False
        assert "mcp.tls" in default_info.capabilities
        with server.state.lock:
            assert server.state.oauth_requests
    finally:
        default_runtime.stop()

    insecure_runtime: Runtime | None = None
    with pytest.warns(RuntimeWarning, match="tls_verify=False"):
        insecure_runtime = Runtime(
            tmp_path / "insecure",
            mcp_servers=[
                {
                    **_base_config(server),
                    "ca_file": str(cert_path),
                    "verify_tls": False,
                }
            ],
        )
    assert insecure_runtime is not None
    insecure_info = await insecure_runtime.start()
    try:
        entry = insecure_info.mcp["servers"][0]  # type: ignore[index]
        assert entry["ca_bundle"] == str(cert_path)
        assert entry["tls_verify"] is False
        assert entry["tls_insecure"] is True
        assert isinstance(entry["oauth"], dict)
        assert "mcp.tls" in insecure_info.capabilities
        assert "mcp.oauth" in insecure_info.capabilities
        ready = ready_payload(insecure_info)
        assert ready["mcp"] == insecure_info.mcp
        for surface in (
            json.dumps(insecure_info.mcp),
            json.dumps(ready),
            repr(insecure_runtime._mcp_configs[0]),
        ):
            for secret in (
                "client-secret",
                "token-header-secret",
                "access-1",
            ):
                assert secret not in surface
    finally:
        insecure_runtime.stop()

    invalid_tls_values: list[dict[str, object]] = [
        {"ca_bundle": 123},
        {"ca_bundle": True},
        {"ca_bundle": ""},
        {"ca_bundle": "bad\npath"},
        {"ca_bundle": "bad\x00path"},
        {"ca_bundle": ["bad"]},
        {"ca_bundle": "a.pem", "ca_file": "b.pem"},
        {"caBundle": "a.pem", "cafile": "b.pem"},
        {"tls_verify": "false"},
        {"tls_verify": 0},
        {"tls_verify": None},
        {"tls_verify": True, "verify_tls": False},
        {"tlsVerify": True, "verifyTls": False},
    ]
    for tls_fields in invalid_tls_values:
        with pytest.raises(McpConfigError):
            Runtime(
                tmp_path / "invalid",
                mcp_servers=[{**_base_config(server), **tls_fields}],
            )

    stdio_tls_cases: list[dict[str, object]] = [
        {"ca_bundle": str(cert_path)},
        {"tls_verify": False},
    ]
    for tls_case in stdio_tls_cases:
        with pytest.raises(McpConfigError, match="TLS"):
            Runtime(
                tmp_path / "stdio-tls",
                mcp_servers=[
                    {
                        "server_id": "stdio-tls",
                        "command": ["true"],
                        "allowed": True,
                        **tls_case,
                    }
                ],
            )
        with pytest.raises(McpConfigError, match="TLS"):
            Runtime(
                tmp_path / "stdio-tls-explicit",
                mcp_servers=[
                    {
                        "server_id": "stdio-tls",
                        "transport": "stdio",
                        "command": ["true"],
                        "allowed": True,
                        **tls_case,
                    }
                ],
            )

    # Direct McpServerConfig object keeps TLS metadata/redaction.
    object_config = McpServerConfig(
        server_id="tls-fake",
        transport="http",
        url=server.url,
        allowed=True,
        timeout_s=5,
        ca_bundle=cert_path,
        tls_verify=True,
        oauth=server_oauth(server),
    )
    object_runtime = Runtime(
        tmp_path / "object",
        mcp_servers=[object_config],
    )
    object_info = await object_runtime.start()
    try:
        entry = object_info.mcp["servers"][0]  # type: ignore[index]
        assert entry["ca_bundle"] == str(cert_path)
        assert entry["tls_verify"] is True
        assert entry["tls_insecure"] is False
        assert "client-secret" not in json.dumps(object_info.mcp)
    finally:
        object_runtime.stop()
    server.stop()


def server_oauth(server: fake_oauth.FakeMcpHttpServer) -> Any:
    from hellen_harness.psi.contracts.beta import McpOAuthConfig

    return McpOAuthConfig(
        client_id="client-id",
        client_secret="client-secret",
        token_url=server.base_url + "/token",
        scopes=("read",),
    )


async def test_runtime_mcp_tls_local_https_oauth_ca_and_invalid_ca(
    tmp_path: Path,
) -> None:
    cert_pair = _make_cert(tmp_path)
    if cert_pair is None:
        pytest.skip("openssl unavailable for TLS test")
    cert, key = cert_pair
    tls_server = _start_tls_server(cert, key, require_oauth=True)
    try:
        runtime = Runtime(
            tmp_path / "https-ok",
            mcp_servers=[
                {
                    "server_id": "tls-fake",
                    "transport": "https",
                    "url": tls_server.url,
                    "allowed": True,
                    "timeout": 5,
                    "ca_bundle": str(cert),
                    "tls_verify": True,
                    "oauth": {
                        "client_id": "client-id",
                        "client_secret": "client-secret",
                        "token_url": tls_server.base_url + "/token",
                        "scopes": ["read"],
                    },
                }
            ],
        )
        info = await runtime.start()
        try:
            assert "mcp.tls-fake.echo" in [item["name"] for item in info.tools]
            assert "mcp.tls" in info.capabilities
            assert "mcp.oauth" in info.capabilities
            entry = info.mcp["servers"][0]  # type: ignore[index]
            assert entry["transport"] == "https"
            assert entry["ca_bundle"] == str(cert)
            assert entry["tls_verify"] is True
            assert entry["tls_insecure"] is False
            result = await _call_echo(runtime, "tls-fake", "secure")
            assert result.ok is True
            assert isinstance(result.output, dict)
            assert result.output["text"] == "echo: secure"
            with tls_server.state.lock:
                assert tls_server.state.oauth_requests
                assert tls_server.state.requests
        finally:
            runtime.stop()
        with tls_server.state.lock:
            assert "sess-http-1" in tls_server.state.deleted_sessions

        # Missing CA bundle fails closed while creating TLS context.
        missing_runtime = Runtime(
            tmp_path / "https-missing-ca",
            mcp_servers=[
                {
                    "server_id": "tls-fake",
                    "transport": "https",
                    "url": tls_server.url,
                    "allowed": True,
                    "timeout": 5,
                    "ca_bundle": str(tmp_path / "missing-ca.pem"),
                    "tls_verify": True,
                    "oauth": {
                        "client_id": "client-id",
                        "client_secret": "client-secret",
                        "token_url": tls_server.base_url + "/token",
                    },
                }
            ],
        )
        with pytest.raises(Exception, match="CA bundle"):
            await missing_runtime.start()
        missing_runtime.stop()

        # Garbage CA file fails closed too.
        garbage = tmp_path / "garbage-ca.pem"
        garbage.write_text("this is not a certificate\n", encoding="utf-8")
        garbage_runtime = Runtime(
            tmp_path / "https-garbage-ca",
            mcp_servers=[
                {
                    "server_id": "tls-fake",
                    "transport": "https",
                    "url": tls_server.url,
                    "allowed": True,
                    "timeout": 5,
                    "ca_bundle": str(garbage),
                    "tls_verify": True,
                    "oauth": {
                        "client_id": "client-id",
                        "client_secret": "client-secret",
                        "token_url": tls_server.base_url + "/token",
                    },
                }
            ],
        )
        with pytest.raises(Exception, match="CA bundle"):
            await garbage_runtime.start()
        garbage_runtime.stop()

        # Explicit tls_verify=false bypasses CA and warns.
        with pytest.warns(RuntimeWarning, match="tls_verify=False"):
            insecure = Runtime(
                tmp_path / "https-insecure",
                mcp_servers=[
                    {
                        "server_id": "tls-fake",
                        "transport": "https",
                        "url": tls_server.url,
                        "allowed": True,
                        "timeout": 5,
                        "tls_verify": False,
                        "oauth": {
                            "client_id": "client-id",
                            "client_secret": "client-secret",
                            "token_url": tls_server.base_url + "/token",
                        },
                    }
                ],
            )
        insecure_info = await insecure.start()
        try:
            assert "mcp.tls-fake.echo" in [item["name"] for item in insecure_info.tools]
            entry = insecure_info.mcp["servers"][0]  # type: ignore[index]
            assert entry["ca_bundle"] is None
            assert entry["tls_verify"] is False
            assert entry["tls_insecure"] is True
            result = await _call_echo(insecure, "tls-fake", "insecure")
            assert result.ok is True
        finally:
            insecure.stop()
    finally:
        tls_server.stop()
