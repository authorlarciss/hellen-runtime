"""tau: opt-in runtime web.fetch config, allowlist policy and metadata."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import WebFetchTool as RealWebFetchTool

from hellen_runtime import runtime as runtime_module
from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime, WebFetchConfigError

ENV_KEYS = (
    "HELLEN_WEB_ALLOWED_HOSTS",
    "HELLEN_WEB_BLOCKED_HOSTS",
    "HELLEN_WEB_MAX_BYTES",
    "HELLEN_WEB_TIMEOUT",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_TOOL_AUDIT_LOG",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    token: str,
) -> tuple[int, dict[str, Any]]:
    request = Request(
        url,
        headers={"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        scopes=frozenset({"web.read"}),
        session_id=SessionId("s-web"),
        role="role-assistant",
        cwd=str(tmp_path),
    )


def _web_spec(runtime: Runtime) -> Any:
    assert runtime._agent is not None
    assert runtime._agent.tool_registry is not None
    return runtime._agent.tool_registry.get_spec("web.fetch")


def _web_dispatcher(runtime: Runtime) -> Any:
    assert runtime._agent is not None
    assert runtime._agent.tool_loop is not None
    return runtime._agent.tool_loop.dispatcher


async def test_web_fetch_default_disabled_env_config_capabilities_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    disabled = Runtime(data_dir)
    disabled_info = await disabled.start()
    try:
        assert disabled.web_fetch_tool is None
        assert "web.fetch" not in disabled_info.capabilities
        assert "web.fetch" not in [item["name"] for item in disabled_info.tools]
        assert disabled_info.web_fetch == {
            "enabled": False,
            "allowed_hosts": [],
            "blocked_hosts": [],
            "max_bytes": 200_000,
            "timeout": 30.0,
            "approval_policy": "allowlist_first",
            "empty_allowlist_requires_approval": True,
            "ssrf_protection": True,
        }
        assert disabled_info.web_fetch_enabled is False
        assert disabled_info.web_fetch_allowed_hosts == ()
        assert disabled_info.web_fetch_blocked_hosts == ()
        ready = ready_payload(disabled_info)
        assert ready["web_fetch"] == disabled_info.web_fetch
        status, capabilities = _request(
            disabled_info.api_url + "/api/v1/capabilities",
            token=disabled_info.token,
        )
        assert status == 200
        assert capabilities["web_fetch"] == disabled_info.web_fetch
        assert capabilities["web_fetch_enabled"] is False
        assert capabilities["config"]["web_fetch"] == disabled_info.web_fetch
    finally:
        disabled.stop()

    monkeypatch.setenv("HELLEN_WEB_ALLOWED_HOSTS", "Example.COM., sub.example.org, example.com")
    monkeypatch.setenv("HELLEN_WEB_BLOCKED_HOSTS", "Blocked.Example.")
    monkeypatch.setenv("HELLEN_WEB_MAX_BYTES", "4096")
    monkeypatch.setenv("HELLEN_WEB_TIMEOUT", "2.5")
    enabled = Runtime(data_dir)
    info = await enabled.start()
    try:
        assert enabled.web_fetch_tool is not None
        tool = enabled.web_fetch_tool
        assert tool.timeout_s == 2.5
        assert tool.max_bytes == 4096
        assert tool.allowed_hosts == ("example.com", "sub.example.org")
        assert tool.blocked_hosts == ("blocked.example",)
        assert enabled.web_fetch_config.enabled is True
        assert "web.fetch" in info.capabilities
        tool_entry = next(item for item in info.tools if item["name"] == "web.fetch")
        assert tool_entry["risk"] == "network"
        assert tool_entry["scopes"] == ["web.read"]
        expected = {
            "enabled": True,
            "allowed_hosts": ["example.com", "sub.example.org"],
            "blocked_hosts": ["blocked.example"],
            "max_bytes": 4096,
            "timeout": 2.5,
            "approval_policy": "allowlist_first",
            "empty_allowlist_requires_approval": True,
            "ssrf_protection": True,
        }
        assert info.web_fetch == expected
        assert info.web_fetch_enabled is True
        assert info.web_fetch_allowed_hosts == ("example.com", "sub.example.org")
        assert info.web_fetch_blocked_hosts == ("blocked.example",)
        ready = ready_payload(info)
        assert ready["web_fetch"] == expected
        assert ready["web_fetch_allowed_hosts"] == ["example.com", "sub.example.org"]
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["web_fetch"] == expected
        assert capabilities["web_fetch_enabled"] is True
        assert capabilities["web_fetch_allowed_hosts"] == ["example.com", "sub.example.org"]
        assert capabilities["web_fetch_blocked_hosts"] == ["blocked.example"]
        assert capabilities["web_fetch_max_bytes"] == 4096
        assert capabilities["web_fetch_timeout"] == 2.5
        assert capabilities["config"]["web_fetch"] == expected
    finally:
        enabled.stop()

    # Reopen with the same env keeps web.fetch enabled and configured.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        assert reopened.web_fetch_tool is not None
        assert "web.fetch" in reopened_info.capabilities
        assert reopened_info.web_fetch["max_bytes"] == 4096
        assert reopened_info.web_fetch_allowed_hosts == ("example.com", "sub.example.org")
    finally:
        reopened.stop()

    _clear_env(monkeypatch)
    after = Runtime(data_dir)
    after_info = await after.start()
    try:
        assert after.web_fetch_tool is None
        assert "web.fetch" not in after_info.capabilities
        assert after_info.web_fetch["enabled"] is False
    finally:
        after.stop()


async def test_web_fetch_args_aliases_precedence_and_empty_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_WEB_ALLOWED_HOSTS", "env.example")
    monkeypatch.setenv("HELLEN_WEB_BLOCKED_HOSTS", "blocked.env")
    monkeypatch.setenv("HELLEN_WEB_MAX_BYTES", "999")
    monkeypatch.setenv("HELLEN_WEB_TIMEOUT", "9.0")

    runtime = Runtime(
        tmp_path / "args",
        web_allowed_hosts=("arg.example",),
        web_blocked_hosts="blocked.arg,other.arg",
        web_max_bytes=1234,
        web_timeout=1.25,
    )
    info = await runtime.start()
    try:
        assert runtime.web_fetch_tool is not None
        assert runtime.web_fetch_tool.allowed_hosts == ("arg.example",)
        assert runtime.web_fetch_tool.blocked_hosts == ("blocked.arg", "other.arg")
        assert runtime.web_fetch_tool.max_bytes == 1234
        assert runtime.web_fetch_tool.timeout_s == 1.25
        assert info.web_fetch_allowed_hosts == ("arg.example",)
        assert info.web_fetch_blocked_hosts == ("blocked.arg", "other.arg")
        assert info.web_fetch["max_bytes"] == 1234
        assert info.web_fetch["timeout"] == 1.25
    finally:
        runtime.stop()

    alias_runtime = Runtime(
        tmp_path / "aliases",
        web_fetch_allowed_hosts="fetch.example, *.fetch.example",
        web_fetch_blocked_hosts=["blocked.fetch"],
        web_fetch_max_bytes=2222,
        web_fetch_timeout=3.5,
    )
    alias_info = await alias_runtime.start()
    try:
        assert alias_runtime.web_fetch_tool is not None
        assert alias_runtime.web_fetch_tool.allowed_hosts == (
            "fetch.example",
            "*.fetch.example",
        )
        assert alias_runtime.web_fetch_tool.blocked_hosts == ("blocked.fetch",)
        assert alias_runtime.web_fetch_tool.max_bytes == 2222
        assert alias_runtime.web_fetch_tool.timeout_s == 3.5
        assert alias_info.web_fetch["enabled"] is True
    finally:
        alias_runtime.stop()

    # Explicit None disables even env config.
    disabled = Runtime(tmp_path / "disabled", web_allowed_hosts=None)
    disabled_info = await disabled.start()
    try:
        assert disabled.web_fetch_tool is None
        assert disabled_info.web_fetch["enabled"] is False
        assert "web.fetch" not in disabled_info.capabilities
    finally:
        disabled.stop()

    # Explicit empty allowlist enables opt-in tool with approval-required-all policy.
    empty = Runtime(tmp_path / "empty", web_allowed_hosts="")
    empty_info = await empty.start()
    try:
        assert empty.web_fetch_tool is not None
        assert empty_info.web_fetch["enabled"] is True
        assert empty_info.web_fetch["allowed_hosts"] == []
        assert "web.fetch" in empty_info.capabilities
        dispatcher = _web_dispatcher(empty)
        with pytest.raises(ApprovalRequiredError):
            await dispatcher.execute(
                ToolCall(
                    id="empty-allow",
                    name="web.fetch",
                    arguments={"url": "https://example.com/path"},
                ),
                _ctx(tmp_path),
            )
    finally:
        empty.stop()


async def test_web_fetch_allowlist_policy_outside_approval_block_and_ssrf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(
        tmp_path / "policy",
        web_allowed_hosts=("127.0.0.1", "example.com"),
        web_blocked_hosts=("blocked.example.com",),
    )
    await runtime.start()
    try:
        dispatcher = _web_dispatcher(runtime)
        policy = getattr(dispatcher, "_policy", None)
        assert policy is not None
        spec = _web_spec(runtime)
        ctx = _ctx(tmp_path)

        allowed = policy.decide(
            spec,
            ToolCall(
                id="allowed",
                name="web.fetch",
                arguments={"url": "https://EXAMPLE.com./path"},
            ),
            ctx,
        )
        assert allowed.allowed is True
        assert allowed.requires_approval is False
        assert "allowlist" in allowed.reason

        subdomain = policy.decide(
            spec,
            ToolCall(
                id="sub",
                name="web.fetch",
                arguments={"url": "https://sub.example.com/path"},
            ),
            ctx,
        )
        assert subdomain.allowed is True
        assert subdomain.requires_approval is False

        outside = policy.decide(
            spec,
            ToolCall(
                id="outside",
                name="web.fetch",
                arguments={"url": "https://outside.example.net/path"},
            ),
            ctx,
        )
        assert outside.allowed is True
        assert outside.requires_approval is True

        blocked = policy.decide(
            spec,
            ToolCall(
                id="blocked",
                name="web.fetch",
                arguments={"url": "https://blocked.example.com/secret"},
            ),
            ctx,
        )
        assert blocked.allowed is False
        assert "blocked" in blocked.reason

        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://user:pass@example.com/",
            "http://example.com:bad",
            "",
        ):
            denied = policy.decide(
                spec,
                ToolCall(
                    id="bad",
                    name="web.fetch",
                    arguments={"url": bad_url},
                ),
                ctx,
            )
            assert denied.allowed is False, bad_url

        # Non-web tools preserve their own approval semantics.
        echo = runtime._agent.tool_registry.get_spec("echo")  # type: ignore[union-attr]
        other = policy.decide(
            echo,
            ToolCall(id="echo", name="echo", arguments={"text": "x"}),
            ctx,
        )
        assert other.allowed is True
        assert other.requires_approval is None

        # Dispatcher: outside allowlist requires approval rather than deny.
        with pytest.raises(ApprovalRequiredError):
            await dispatcher.execute(
                ToolCall(
                    id="outside-call",
                    name="web.fetch",
                    arguments={"url": "https://outside.example.net/path"},
                ),
                ctx,
            )
        # Dispatcher: blocked host and invalid scheme are denied.
        with pytest.raises(PolicyDeniedError) as blocked_error:
            await dispatcher.execute(
                ToolCall(
                    id="blocked-call",
                    name="web.fetch",
                    arguments={"url": "https://blocked.example.com/x"},
                ),
                ctx,
            )
        assert "blocked" in str(blocked_error.value)
        with pytest.raises(PolicyDeniedError) as scheme_error:
            await dispatcher.execute(
                ToolCall(
                    id="scheme-call",
                    name="web.fetch",
                    arguments={"url": "file:///etc/passwd"},
                ),
                ctx,
            )
        assert "scheme" in str(scheme_error.value)

        # Allowlisted host still goes through SSRF checks in WebFetchTool.
        ssrf = await dispatcher.execute(
            ToolCall(
                id="ssrf",
                name="web.fetch",
                arguments={"url": "http://127.0.0.1:9/secret"},
            ),
            ctx,
        )
        assert ssrf.ok is False
        assert "SSRF" in (ssrf.error or "")
    finally:
        runtime.stop()


class _FetchHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:
        body = b"hello web fetch runtime"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


async def test_web_fetch_runtime_tool_fetch_allowlisted_with_fake_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FetchHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    calls: list[dict[str, object]] = []

    def factory(**kwargs: Any) -> RealWebFetchTool:
        calls.append(dict(kwargs))
        return RealWebFetchTool(allow_private=True, **kwargs)

    monkeypatch.setattr(runtime_module, "WebFetchTool", factory)
    runtime = Runtime(
        tmp_path / "fetch",
        web_allowed_hosts=("127.0.0.1",),
        web_max_bytes=5,
        web_timeout=2.0,
    )
    await runtime.start()
    try:
        dispatcher = _web_dispatcher(runtime)
        context = _ctx(tmp_path)
        result = await dispatcher.execute(
            ToolCall(
                id="local-fetch",
                name="web.fetch",
                arguments={"url": f"http://127.0.0.1:{port}/plain"},
            ),
            context,
        )
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["status"] == 200
        assert result.output["content_type"] == "text/plain"
        assert result.output["truncated"] is True
        assert result.output["untrusted"] is True
        assert calls
        kwargs = calls[-1]
        assert kwargs["allowed_hosts"] == ("127.0.0.1",)
        assert kwargs["blocked_hosts"] is None
        assert kwargs["max_bytes"] == 5
        assert kwargs["timeout_s"] == 2.0
    finally:
        runtime.stop()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def test_web_fetch_config_validation_and_cli_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    invalid_kwargs: list[dict[str, object]] = [
        {"web_allowed_hosts": 123},
        {"web_allowed_hosts": [""]},
        {"web_allowed_hosts": [123]},
        {"web_allowed_hosts": ["bad host"]},
        {"web_allowed_hosts": ["http://example.com"]},
        {"web_allowed_hosts": "ok.example", "web_fetch_allowed_hosts": "other.example"},
        {"web_blocked_hosts": [""]},
        {"web_blocked_hosts": ["http://bad.example"]},
        {"web_blocked_hosts": "a.example", "web_fetch_blocked_hosts": "b.example"},
        {"web_max_bytes": 0},
        {"web_max_bytes": -1},
        {"web_max_bytes": True},
        {"web_max_bytes": 1.5},
        {"web_max_bytes": "bad"},
        {"web_max_bytes": 10, "web_fetch_max_bytes": 20},
        {"web_timeout": 0},
        {"web_timeout": -1},
        {"web_timeout": True},
        {"web_timeout": "bad"},
        {"web_timeout": math.inf},
        {"web_timeout": math.nan},
        {"web_timeout": 1, "web_fetch_timeout": 2},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(WebFetchConfigError):
            Runtime(tmp_path / "invalid", **kwargs)  # type: ignore[arg-type]

    invalid_env: list[dict[str, str]] = [
        {"HELLEN_WEB_ALLOWED_HOSTS": "bad host"},
        {"HELLEN_WEB_ALLOWED_HOSTS": "http://example.com"},
        {"HELLEN_WEB_BLOCKED_HOSTS": "bad host"},
        {"HELLEN_WEB_MAX_BYTES": "0"},
        {"HELLEN_WEB_MAX_BYTES": "-1"},
        {"HELLEN_WEB_MAX_BYTES": "bad"},
        {"HELLEN_WEB_MAX_BYTES": "1.5"},
        {"HELLEN_WEB_TIMEOUT": "0"},
        {"HELLEN_WEB_TIMEOUT": "-1"},
        {"HELLEN_WEB_TIMEOUT": "bad"},
        {"HELLEN_WEB_TIMEOUT": "nan"},
        {"HELLEN_WEB_TIMEOUT": "inf"},
    ]
    for values in invalid_env:
        _clear_env(monkeypatch)
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        with pytest.raises(WebFetchConfigError):
            Runtime(tmp_path / "invalid-env")

    namespace = _parser().parse_args(
        [
            "--web-allowed-hosts",
            "example.com,*.example.org",
            "--web-blocked-hosts",
            "blocked.example.com",
            "--web-max-bytes",
            "123",
            "--web-timeout",
            "1.5",
        ]
    )
    assert namespace.web_allowed_hosts == "example.com,*.example.org"
    assert namespace.web_blocked_hosts == "blocked.example.com"
    assert namespace.web_max_bytes == 123
    assert namespace.web_timeout == 1.5
    alias_namespace = _parser().parse_args(
        [
            "--web-fetch-allowed-hosts",
            "alias.example",
            "--web-fetch-blocked-hosts",
            "blocked.alias",
            "--web-fetch-max-bytes",
            "321",
            "--web-fetch-timeout",
            "2.5",
        ]
    )
    assert alias_namespace.web_allowed_hosts == "alias.example"
    assert alias_namespace.web_blocked_hosts == "blocked.alias"
    assert alias_namespace.web_max_bytes == 321
    assert alias_namespace.web_timeout == 2.5
