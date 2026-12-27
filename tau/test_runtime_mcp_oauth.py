"""tau: runtime MCP OAuth config, metadata, 401 refresh and cleanup."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import McpOAuthError

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import McpConfigError, McpServerConfig, Runtime

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
import mcp_fake_oauth_server as fake_oauth  # noqa: E402

ECHO_TOOL = {
    "name": "echo",
    "description": "OAuth echo tool",
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _list(value: object) -> list[Any]:
    assert isinstance(value, list)
    return value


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


def _oauth_server(
    *,
    fail_status: int | None = None,
    fail_body: str = "",
    ttl: float = 3600.0,
) -> fake_oauth.FakeMcpHttpServer:
    return fake_oauth.start_fake_http_server(
        tools=[ECHO_TOOL],
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
        oauth_token_ttl_s=ttl,
        oauth_fail_status=fail_status,
        oauth_fail_body=fail_body,
    )


def _oauth_mapping(server: fake_oauth.FakeMcpHttpServer) -> dict[str, object]:
    return {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "token_url": server.base_url + "/token",
        "scopes": ["read", "write"],
        "token_headers": {"X-Token-Header": "token-header-secret"},
        "leeway": 0.5,
    }


def _http_config(
    server: fake_oauth.FakeMcpHttpServer,
    oauth: object,
    *,
    server_id: str = "oauth-fake",
) -> dict[str, object]:
    return {
        "server_id": server_id,
        "transport": "http",
        "url": server.url,
        "allowed": True,
        "timeout": 5,
        "oauth": oauth,
    }


async def _call_echo(runtime: Runtime, call_id: str, text: str = "hello") -> Any:
    assert runtime.mcp_adapters
    adapter = runtime.mcp_adapters[0]
    return await runtime._call_on_loop(
        adapter.call(
            ToolCall(
                id=call_id,
                name="mcp.oauth-fake.echo",
                arguments={"text": text},
            ),
            ToolContext(),
        )
    )


async def test_runtime_mcp_oauth_discovery_call_401_refresh_metadata_cleanup(
    tmp_path: Path,
) -> None:
    server = _oauth_server()
    runtime = Runtime(
        tmp_path / "oauth",
        mcp_servers=[_http_config(server, _oauth_mapping(server))],
    )
    info = await runtime.start()
    try:
        tool_names = [item["name"] for item in info.tools]
        assert "mcp.oauth-fake.echo" in tool_names
        assert "mcp" in info.capabilities
        assert "mcp.oauth" in info.capabilities
        mcp_meta = info.mcp
        assert mcp_meta["enabled"] is True
        servers = mcp_meta["servers"]
        assert isinstance(servers, list)
        entry = servers[0]
        oauth_meta = entry["oauth"]
        assert oauth_meta == {
            "enabled": True,
            "client_id": "client-id",
            "token_url": server.base_url + "/token",
            "scopes": ["read", "write"],
            "grant_type": "client_credentials",
            "client_auth": True,
            "refreshable": False,
            "cached_access": False,
            "custom_headers": True,
            "expiry": None,
            "leeway": 0.5,
        }
        assert "client_secret" not in entry
        assert "refresh_token" not in entry
        assert "access_token" not in entry
        assert "token_headers" not in entry
        for surface in (
            json.dumps(info.mcp),
            json.dumps(info.mcp_servers),
            json.dumps(info.tools),
            json.dumps(ready_payload(info)),
            json.dumps(info.capabilities),
            repr(runtime._mcp_configs[0]),
        ):
            assert "client-secret" not in surface
            assert "token-header-secret" not in surface
            assert "access-1" not in surface
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["mcp"] == mcp_meta
        assert capabilities["mcp_servers"] == servers
        assert "mcp.oauth" in capabilities["capabilities"]

        with server.state.lock:
            oauth_requests = list(server.state.oauth_requests)
            mcp_requests = list(server.state.requests)
        assert len(oauth_requests) == 1
        token_form = oauth_requests[0]["form"]
        assert token_form["grant_type"] == "client_credentials"
        assert token_form["client_id"] == "client-id"
        assert token_form["client_secret"] == "client-secret"
        assert token_form["scope"] == "read write"
        assert oauth_requests[0]["headers"]["x-token-header"] == "token-header-secret"
        initialize = next(
            item
            for item in mcp_requests
            if item["path"] == "/mcp"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "initialize"
        )
        assert initialize["headers"]["authorization"] == "Bearer access-1"

        result = await _call_echo(runtime, "oauth-call-1", "hello oauth")
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["text"] == "echo: hello oauth"

        # 401 on MCP call triggers token refresh and retry.
        with server.state.lock:
            server.state.oauth_tokens.clear()
            before_oauth = len(server.state.oauth_requests)
            before_calls = len(
                [
                    item
                    for item in server.state.requests
                    if item["path"] == "/mcp"
                    and isinstance(item.get("body"), dict)
                    and item["body"].get("method") == "tools/call"
                ]
            )
        refreshed = await _call_echo(runtime, "oauth-call-2", "after refresh")
        assert refreshed.ok is True
        assert isinstance(refreshed.output, dict)
        assert refreshed.output["text"] == "echo: after refresh"
        with server.state.lock:
            oauth_requests = list(server.state.oauth_requests)
            after_calls = len(
                [
                    item
                    for item in server.state.requests
                    if item["path"] == "/mcp"
                    and isinstance(item.get("body"), dict)
                    and item["body"].get("method") == "tools/call"
                ]
            )
        assert len(oauth_requests) == before_oauth + 1
        refresh_form = oauth_requests[-1]["form"]
        assert refresh_form["grant_type"] == "refresh_token"
        assert refresh_form["refresh_token"] == "refresh-1"
        assert after_calls == before_calls + 2
        with server.state.lock:
            calls = [
                item
                for item in server.state.requests
                if item["path"] == "/mcp"
                and isinstance(item.get("body"), dict)
                and item["body"].get("method") == "tools/call"
            ]
        assert calls[-1]["headers"]["authorization"] == "Bearer access-2"
    finally:
        runtime.stop()
    with server.state.lock:
        assert "sess-http-1" in server.state.deleted_sessions
    server.stop()


async def test_runtime_mcp_oauth_aliases_expiry_leeway_and_config_object(
    tmp_path: Path,
) -> None:
    server = _oauth_server()
    seed_refresh = "seed-refresh"
    with server.state.lock:
        server.state.oauth_refresh_tokens[seed_refresh] = {"client_id": "client-id"}
    oauth_alias = {
        "clientId": "client-id",
        "clientSecret": "client-secret",
        "tokenEndpoint": server.base_url + "/token",
        "scope": "read write",
        "refreshToken": seed_refresh,
        "accessToken": "expired-access-token",
        "expiresAt": "2000-01-01T00:00:00Z",
        "leeway": 1.0,
        "tokenHeaders": {"X-Token-Header": "token-header-secret"},
        "grantType": "refresh_token",
    }
    runtime = Runtime(
        tmp_path / "oauth-alias",
        mcp_servers=[
            {
                "server_id": "oauth-fake",
                "transport": "http",
                "url": server.url,
                "allowed": True,
                "timeout": 5,
                "oauth_config": oauth_alias,
            }
        ],
    )
    info = await runtime.start()
    try:
        assert runtime._mcp_configs[0].oauth is not None
        oauth = runtime._mcp_configs[0].oauth
        assert oauth.client_id == "client-id"
        assert oauth.token_url == server.base_url + "/token"
        assert oauth.scopes == ("read", "write")
        assert oauth.refresh_token == seed_refresh
        assert oauth.access_token == "expired-access-token"
        assert oauth.leeway == 1.0
        assert oauth.token_headers == {"X-Token-Header": "token-header-secret"}
        assert oauth.grant_type == "refresh_token"
        assert "mcp.oauth-fake.echo" in [item["name"] for item in info.tools]
        with server.state.lock:
            oauth_requests = list(server.state.oauth_requests)
            mcp_requests = list(server.state.requests)
        assert len(oauth_requests) == 1
        assert oauth_requests[0]["form"]["grant_type"] == "refresh_token"
        assert oauth_requests[0]["form"]["refresh_token"] == seed_refresh
        initialize = next(
            item
            for item in mcp_requests
            if item["path"] == "/mcp"
            and isinstance(item["body"], dict)
            and item["body"].get("method") == "initialize"
        )
        assert initialize["headers"]["authorization"] == "Bearer access-1"
        assert "expired-access-token" not in json.dumps(info.mcp)
        for surface in (json.dumps(info.mcp), repr(runtime._mcp_configs[0])):
            assert "seed-refresh" not in surface
            assert "expired-access-token" not in surface
            assert "client-secret" not in surface
            assert "token-header-secret" not in surface
    finally:
        runtime.stop()
    server.stop()

    # Future expiry invalidated by leeway also forces token refresh.
    server2 = _oauth_server()
    with server2.state.lock:
        server2.state.oauth_refresh_tokens["leeway-refresh"] = {"client_id": "client-id"}
    oauth_obj = fake_oauth_mcp_oauth_config(server2, "leeway-refresh")
    runtime2 = Runtime(
        tmp_path / "oauth-leeway",
        mcp_servers=[
            McpServerConfig(
                server_id="oauth-fake",
                transport="http",
                url=server2.url,
                allowed=True,
                timeout_s=5,
                oauth=oauth_obj,
            )
        ],
    )
    await runtime2.start()
    try:
        assert runtime2._mcp_configs[0].oauth is not None
        with server2.state.lock:
            oauth_requests = list(server2.state.oauth_requests)
        assert len(oauth_requests) == 1
        assert oauth_requests[0]["form"]["grant_type"] == "refresh_token"
        assert oauth_requests[0]["form"]["refresh_token"] == "leeway-refresh"
    finally:
        runtime2.stop()
    server2.stop()


def fake_oauth_mcp_oauth_config(
    server: fake_oauth.FakeMcpHttpServer,
    refresh_token: str,
) -> Any:
    # Imported lazily to keep test helper below the other imports readable.
    from hellen_harness.psi.contracts.beta import McpOAuthConfig

    return McpOAuthConfig(
        client_id="client-id",
        client_secret="client-secret",
        token_url=server.base_url + "/token",
        scopes=("read",),
        refresh_token=refresh_token,
        access_token="still-valid-looking-token",
        expiry=time.time() + 30.0,
        leeway=60.0,
        token_headers={"X-Token-Header": "token-header-secret"},
    )


async def test_runtime_mcp_oauth_failing_token_and_failing_refresh_redaction(
    tmp_path: Path,
) -> None:
    failing_server = _oauth_server(
        fail_status=503,
        fail_body="token failed client-secret refresh-secret",
    )
    with failing_server.state.lock:
        failing_server.state.oauth_refresh_tokens["refresh-secret"] = {"client_id": "client-id"}
    failing_oauth = {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "token_url": failing_server.base_url + "/token",
        "refresh_token": "refresh-secret",
        "token_headers": {"X-Token-Header": "token-header-secret"},
    }
    failing_runtime = Runtime(
        tmp_path / "fail-start",
        mcp_servers=[_http_config(failing_server, failing_oauth)],
    )
    with pytest.raises(McpOAuthError) as error:
        await failing_runtime.start()
    message = str(error.value)
    assert "client-secret" not in message
    assert "refresh-secret" not in message
    assert "token-header-secret" not in message
    assert "<redacted>" in message
    failing_runtime.stop()
    with failing_server.state.lock:
        assert len(failing_server.state.oauth_requests) == 1
        assert not [item for item in failing_server.state.requests if item["path"] == "/mcp"]
    failing_server.stop()

    server = _oauth_server()
    runtime = Runtime(
        tmp_path / "fail-refresh",
        mcp_servers=[_http_config(server, _oauth_mapping(server))],
    )
    await runtime.start()
    try:
        result = await _call_echo(runtime, "initial-ok", "ok")
        assert result.ok is True
        with server.state.lock:
            server.state.oauth_tokens.clear()
            server.state.oauth_fail_status = 503
            server.state.oauth_fail_body = (
                "refresh failed client-secret refresh-1 token-header-secret"
            )
            before_calls = len(
                [
                    item
                    for item in server.state.requests
                    if item["path"] == "/mcp"
                    and isinstance(item.get("body"), dict)
                    and item["body"].get("method") == "tools/call"
                ]
            )
        with pytest.raises(McpOAuthError) as refresh_error:
            await _call_echo(runtime, "refresh-fail", "fail")
        refresh_message = str(refresh_error.value)
        assert "client-secret" not in refresh_message
        assert "refresh-1" not in refresh_message
        assert "token-header-secret" not in refresh_message
        assert "<redacted>" in refresh_message
        with server.state.lock:
            after_calls = len(
                [
                    item
                    for item in server.state.requests
                    if item["path"] == "/mcp"
                    and isinstance(item.get("body"), dict)
                    and item["body"].get("method") == "tools/call"
                ]
            )
        assert after_calls == before_calls + 1
    finally:
        runtime.stop()
    with server.state.lock:
        assert "sess-http-1" in server.state.deleted_sessions
    server.stop()


async def test_runtime_mcp_oauth_validation_and_safe_metadata(
    tmp_path: Path,
) -> None:
    server = _oauth_server()
    base: dict[str, object] = {
        "server_id": "oauth-fake",
        "transport": "http",
        "url": server.url,
        "allowed": True,
        "timeout": 5,
    }
    valid_oauth = _oauth_mapping(server)

    def config(oauth: object) -> list[dict[str, object]]:
        return [{**base, "oauth": oauth}]

    invalid_oauth_values: list[object] = [
        "not-object",
        ["not", "object"],
        {},
        {**valid_oauth, "unknown": "x"},
        {**valid_oauth, "client_id": 123},
        {**valid_oauth, "clientId": "other"},
        {**valid_oauth, "client_secret": "bad\r\nsecret"},
        {**valid_oauth, "client_secret": ""},
        {**valid_oauth, "token_url": "ftp://example.com/token"},
        {**valid_oauth, "token_url": "http://example.com/token with space"},
        {**valid_oauth, "token_url": 123},
        {**valid_oauth, "tokenUrl": "http://other.example/token"},
        {**valid_oauth, "scopes": [123]},
        {**valid_oauth, "scopes": ["bad\r\nscope"]},
        {**valid_oauth, "scope": "other"},
        {**valid_oauth, "refresh_token": "bad\nrefresh"},
        {**valid_oauth, "refresh_token": "one", "refreshToken": "two"},
        {**valid_oauth, "access_token": "bad\x00access"},
        {**valid_oauth, "access_token": "one", "accessToken": "two"},
        {**valid_oauth, "expiry": True},
        {**valid_oauth, "expiry": "not-a-date"},
        {**valid_oauth, "expiry": 1.0, "expiresAt": 2.0},
        {**valid_oauth, "leeway": -1},
        {**valid_oauth, "leeway": True},
        {**valid_oauth, "leeway": "1"},
        {**valid_oauth, "token_headers": ["bad"]},
        {**valid_oauth, "token_headers": {"Bad Name": "v"}},
        {**valid_oauth, "token_headers": {"X-Ok": "bad\r\nvalue"}},
        {**valid_oauth, "tokenHeaders": {"X-Other": "v"}},
        {**valid_oauth, "grant_type": "password"},
        {**valid_oauth, "grant_type": 123},
        {**valid_oauth, "grant_type": "refresh_token", "grantType": "client_credentials"},
    ]
    for oauth in invalid_oauth_values:
        with pytest.raises(McpConfigError):
            Runtime(tmp_path / "invalid", mcp_servers=config(oauth))

    # OAuth conflicts with bearer token (including aliases) and stdio.
    for bearer_key in ("bearer_token", "bearer", "auth_token", "token"):
        with pytest.raises(McpConfigError, match="oauth"):
            Runtime(
                tmp_path / f"bearer-{bearer_key}",
                mcp_servers=[{**base, "oauth": valid_oauth, bearer_key: "bearer-secret"}],
            )
    with pytest.raises(McpConfigError, match="oauth"):
        Runtime(
            tmp_path / "stdio",
            mcp_servers=[
                {
                    "server_id": "stdio-oauth",
                    "command": ["true"],
                    "allowed": True,
                    "oauth": valid_oauth,
                }
            ],
        )
    with pytest.raises(McpConfigError, match="oauth"):
        Runtime(
            tmp_path / "stdio-transport",
            mcp_servers=[
                {
                    "server_id": "stdio-oauth",
                    "transport": "stdio",
                    "command": ["true"],
                    "allowed": True,
                    "oauth": valid_oauth,
                }
            ],
        )
    with pytest.raises(McpConfigError, match="oauth"):
        Runtime(
            tmp_path / "oauth-conflict",
            mcp_servers=[
                {**base, "oauth": valid_oauth, "oauth_config": {**valid_oauth, "leeway": 2}}
            ],
        )

    # Direct McpServerConfig/McpOAuthConfig object path and token_url redaction.
    from hellen_harness.psi.contracts.beta import McpOAuthConfig

    with server.state.lock:
        server.state.oauth_refresh_tokens["refresh-secret"] = {"client_id": "client-id"}
    secret_token_url = server.base_url + "/token?key=token-url-secret"
    oauth_obj = McpOAuthConfig(
        client_id="client-id",
        client_secret="client-secret",
        token_url=secret_token_url,
        scopes=("read",),
        refresh_token="refresh-secret",
        access_token="access-secret",
        expiry="2030-01-01T00:00:00Z",
        leeway=2.5,
        token_headers={"X-Token-Header": "token-header-secret"},
        grant_type="refresh_token",
    )
    object_runtime = Runtime(
        tmp_path / "object",
        mcp_servers=[
            McpServerConfig(
                server_id="oauth-object",
                transport="http",
                url=server.url,
                allowed=True,
                timeout_s=5,
                oauth=oauth_obj,
            )
        ],
    )
    info = await object_runtime.start()
    try:
        assert "mcp.oauth-object.echo" in [item["name"] for item in info.tools]
        assert "mcp.oauth" in info.capabilities
        servers_meta = _list(info.mcp["servers"])
        assert len(servers_meta) == 1
        entry = _dict(servers_meta[0])
        oauth_meta = _dict(entry["oauth"])
        assert oauth_meta["client_id"] == "client-id"
        assert oauth_meta["scopes"] == ["read"]
        assert oauth_meta["grant_type"] == "refresh_token"
        assert oauth_meta["client_auth"] is True
        assert oauth_meta["refreshable"] is True
        assert oauth_meta["cached_access"] is True
        assert oauth_meta["custom_headers"] is True
        assert oauth_meta["leeway"] == 2.5
        assert isinstance(oauth_meta["expiry"], (int, float))
        assert "token-url-secret" not in str(entry["oauth"]["token_url"])
        assert "<redacted>" in str(entry["oauth"]["token_url"])
        for surface in (
            json.dumps(info.mcp),
            json.dumps(info.mcp_servers),
            json.dumps(info.tools),
            json.dumps(ready_payload(info)),
            repr(object_runtime._mcp_configs[0]),
            repr(oauth_obj),
        ):
            for secret in (
                "client-secret",
                "refresh-secret",
                "access-secret",
                "token-header-secret",
                "token-url-secret",
            ):
                assert secret not in surface
    finally:
        object_runtime.stop()
    server.stop()
