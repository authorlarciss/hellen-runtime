"""tau: persisted tool_max_result_tokens in model.json/API and runtime wiring."""

from __future__ import annotations

import json
import stat
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

from hellen_runtime.main import ready_payload
from hellen_runtime.model_settings import (
    ModelSettings,
    ModelSettingsError,
    ModelSettingsStore,
)
from hellen_runtime.runtime import Runtime

ENV_KEYS = (
    "HELLEN_TOOL_MAX_RESULT_TOKENS",
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_TOOL_AUDIT_LOG",
)


class BigTool:
    manifest = ToolSpec(
        name="big_tool",
        description="Big result for persisted max_result_tokens spill test",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.output = {"payload": "x" * 5000, "small": "ok"}

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(call_id="c1", name="big_tool", ok=True, output=self.output)


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.replies = [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="big_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(
                text=reply.text,
                usage=reply.usage,
                tool_calls=reply.tool_calls,
            )

        return gen()

    def count_tokens(self, text: str) -> int | None:
        del text
        return None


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


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


def _dispatcher() -> ToolDispatcher:
    return ToolDispatcher(ToolRegistry(builtins=[BigTool()]))


async def test_tool_max_settings_save_load_restart_partial_and_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        status, initial = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert initial["tool_max_result_tokens"] == 4000
        assert runtime.max_result_tokens == 4000
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        assert runtime._agent.tool_loop.max_result_tokens == 4000

        # PUT only tool_max_result_tokens works on a fresh store.
        status, saved = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"tool_max_result_tokens": 1500},
        )
        assert status == 200
        assert saved["tool_max_result_tokens"] == 1500
        assert saved["saved"] is True
        assert saved["restart_required"] is True
        assert saved["applied"] is False
        assert runtime.max_result_tokens == 4000

        settings_path = tmp_path / "model.json"
        assert settings_path.exists()
        assert stat.S_IMODE(settings_path.stat().st_mode) == 0o600
        persisted = json.loads(settings_path.read_text(encoding="utf-8"))
        assert persisted["tool_max_result_tokens"] == 1500
        stored = ModelSettingsStore(tmp_path).load()
        assert stored is not None
        assert stored.tool_max_result_tokens == 1500

        # Partial PUT preserves tool_max and other fields independently.
        status, partial = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"description_max_chars": 90},
        )
        assert status == 200
        assert partial["tool_max_result_tokens"] == 1500
        assert partial["description_max_chars"] == 90
        status, partial2 = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"tool_max_result_tokens": 900},
        )
        assert status == 200
        assert partial2["tool_max_result_tokens"] == 900
        assert partial2["description_max_chars"] == 90
    finally:
        runtime.stop()

    restarted = Runtime(tmp_path)
    info2 = await restarted.start()
    try:
        assert restarted.max_result_tokens == 900
        assert info2.max_result_tokens == 900
        assert restarted._agent is not None
        assert restarted._agent.tool_loop is not None
        assert restarted._agent.tool_loop.max_result_tokens == 900
        assert ready_payload(info2)["max_result_tokens"] == 900
        status, capabilities = _request(
            info2.api_url + "/api/v1/capabilities",
            token=info2.token,
        )
        assert status == 200
        assert capabilities["max_result_tokens"] == 900
        assert capabilities["config"]["max_result_tokens"] == 900
        status, settings = _request(
            info2.api_url + "/api/v1/model-settings",
            token=info2.token,
        )
        assert status == 200
        assert settings["tool_max_result_tokens"] == 900
        assert settings["restart_required"] is False
        assert settings["applied"] is True

        # Clear via null persists and disables after restart.
        status, cleared = _request(
            info2.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info2.token,
            payload={"tool_max_result_tokens": None},
        )
        assert status == 200
        assert cleared["tool_max_result_tokens"] is None
        assert cleared["restart_required"] is True
        assert restarted.max_result_tokens == 900
    finally:
        restarted.stop()

    disabled = Runtime(tmp_path)
    disabled_info = await disabled.start()
    try:
        assert disabled.max_result_tokens is None
        assert disabled_info.max_result_tokens is None
        assert disabled._agent is not None
        assert disabled._agent.tool_loop is not None
        assert disabled._agent.tool_loop.max_result_tokens is None
        assert disabled.spill_sink is None
        status, settings = _request(
            disabled_info.api_url + "/api/v1/model-settings",
            token=disabled_info.token,
        )
        assert status == 200
        assert settings["tool_max_result_tokens"] is None
        assert settings["restart_required"] is False
        # Empty string / off / OFF also clear and persist null.
        for raw in ("", "off", "OFF", "none", "null"):
            status, cleared = _request(
                disabled_info.api_url + "/api/v1/model-settings",
                method="PUT",
                token=disabled_info.token,
                payload={"tool_max_result_tokens": raw},
            )
            assert status == 200, raw
            assert cleared["tool_max_result_tokens"] is None
            persisted = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
            assert persisted["tool_max_result_tokens"] is None
    finally:
        disabled.stop()


async def test_tool_max_settings_drive_runtime_spill_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "spill"
    ModelSettingsStore(data_dir).save(ModelSettings(tool_max_result_tokens=120))
    provider = ScriptedProvider()
    runtime = Runtime(
        data_dir,
        model_provider=provider,
        tool_dispatcher=_dispatcher(),
    )
    info = await runtime.start()
    try:
        assert runtime.max_result_tokens == 120
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        assert runtime._agent.tool_loop.max_result_tokens == 120
        assert runtime.spill_sink is not None
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "run big"},
        )
        assert status == 200
        model_copy = provider.requests[1].tool_results[0]
        assert model_copy.output["truncated"] is True
        spill_ref = model_copy.output["spill_ref"]
        assert isinstance(spill_ref, dict)
        assert spill_ref["media_type"] == "application/json"
        blob = await runtime.blob_store.stat(str(spill_ref["sha256"]))
        assert blob is not None
        assert blob.size == spill_ref["size"]
        assert sent["tool_steps"][0]["tool_result"]["output"]["payload"] == "x" * 5000
        status, settings = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert settings["tool_max_result_tokens"] == 120
        assert settings["restart_required"] is False
        sha = str(spill_ref["sha256"])
    finally:
        runtime.stop()

    reopened = Runtime(
        data_dir,
        model_provider=ScriptedProvider(),
        tool_dispatcher=_dispatcher(),
    )
    reopened_info = await reopened.start()
    try:
        assert reopened.max_result_tokens == 120
        assert reopened_info.max_result_tokens == 120
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=reopened_info.token,
        )
        assert status == 200
        agent_turn = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert agent_turn["steps"][0]["tool_result"]["output"]["payload"] == "x" * 5000
        assert await reopened.blob_store.stat(sha) is not None
    finally:
        reopened.stop()


async def test_tool_max_settings_validation_precedence_and_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "invalid")
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/model-settings"
        invalid_payloads: list[dict[str, object]] = [
            {"tool_max_result_tokens": 0},
            {"tool_max_result_tokens": -1},
            {"tool_max_result_tokens": True},
            {"tool_max_result_tokens": 1.5},
            {"tool_max_result_tokens": "bad"},
            {"tool_max_result_tokens": "4000"},
            {"tool_max_result_tokens": [4000]},
            {"tool_max_result_tokens": 100, "unknown_tool": 1},
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                base,
                method="PUT",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        status, settings = _request(base, token=info.token)
        assert status == 200
        assert settings["tool_max_result_tokens"] == 4000
    finally:
        runtime.stop()

    precedence_dir = tmp_path / "precedence"
    ModelSettingsStore(precedence_dir).save(ModelSettings(tool_max_result_tokens=800))
    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "555")
    env_runtime = Runtime(precedence_dir)
    await env_runtime.start()
    try:
        assert env_runtime.max_result_tokens == 555
        assert env_runtime.info is not None
        status, settings = _request(
            env_runtime.info.api_url + "/api/v1/model-settings",
            token=env_runtime.info.token,
        )
        assert status == 200
        assert settings["tool_max_result_tokens"] == 800
        assert settings["restart_required"] is True
    finally:
        env_runtime.stop()

    arg_runtime = Runtime(precedence_dir, max_result_tokens=333)
    arg_info = await arg_runtime.start()
    try:
        assert arg_runtime.max_result_tokens == 333
        assert arg_info.max_result_tokens == 333
        assert arg_runtime._agent is not None
        assert arg_runtime._agent.tool_loop is not None
        assert arg_runtime._agent.tool_loop.max_result_tokens == 333
    finally:
        arg_runtime.stop()

    off_runtime = Runtime(precedence_dir, max_result_tokens=None)
    off_info = await off_runtime.start()
    try:
        assert off_runtime.max_result_tokens is None
        assert off_info.max_result_tokens is None
        assert off_runtime.spill_sink is None
    finally:
        off_runtime.stop()

    monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "off")
    env_off = Runtime(precedence_dir)
    await env_off.start()
    try:
        assert env_off.max_result_tokens is None
    finally:
        env_off.stop()

    for bad_env in ("0", "-1", "bad"):
        monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", bad_env)
        with pytest.raises(ValueError, match="max_result_tokens"):
            Runtime(tmp_path / f"bad-env-{bad_env}")
    for bad_arg in (0, -1, True):
        monkeypatch.setenv("HELLEN_TOOL_MAX_RESULT_TOKENS", "555")
        with pytest.raises(ValueError, match="max_result_tokens"):
            Runtime(tmp_path / f"bad-arg-{bad_arg}", max_result_tokens=bad_arg)

    # Invalid persisted value in model.json fails explicitly.
    monkeypatch.delenv("HELLEN_TOOL_MAX_RESULT_TOKENS", raising=False)
    bad_file = tmp_path / "bad-file"
    bad_file.mkdir()
    (bad_file / "model.json").write_text(
        json.dumps({"tool_max_result_tokens": 0}),
        encoding="utf-8",
    )
    with pytest.raises(ModelSettingsError):
        Runtime(bad_file)

    # Safe metadata: api_key secret never leaked in model-settings/ready/info.
    secret = "tool-max-settings-secret"
    secret_runtime = Runtime(tmp_path / "secret")
    secret_info = await secret_runtime.start()
    try:
        status, saved = _request(
            secret_info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=secret_info.token,
            payload={
                "url": "http://127.0.0.1:1/v1/chat/completions",
                "model": "http-model",
                "api_key": secret,
                "tool_max_result_tokens": 700,
            },
        )
        assert status == 200
        assert saved["api_key_set"] is True
        assert saved["tool_max_result_tokens"] == 700
        assert "api_key" not in saved
        for surface in (
            json.dumps(saved),
            repr(secret_info),
            json.dumps(ready_payload(secret_info)),
            json.dumps(secret_info.max_result_tokens),
        ):
            assert secret not in surface
        persisted = (tmp_path / "secret" / "model.json").read_text(encoding="utf-8")
        assert secret in persisted
        status, loaded = _request(
            secret_info.api_url + "/api/v1/model-settings",
            token=secret_info.token,
        )
        assert status == 200
        assert loaded["tool_max_result_tokens"] == 700
        assert secret not in json.dumps(loaded)
    finally:
        secret_runtime.stop()
