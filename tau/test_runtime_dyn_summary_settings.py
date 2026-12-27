"""tau: persisted dyn summary generator settings in model.json/API."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DynStatus,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    TokenUsage,
    ToolCall,
)

from hellen_runtime.model_settings import ModelSettings, ModelSettingsStore
from hellen_runtime.runtime import Runtime

DYN_MODEL = "fake/dyn-1"


class DynProvider:
    manifest = ModelManifest(
        provider_id="fake",
        model="dyn-1",
        capabilities=("chat", "stream", "usage", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
        usage=True,
    )

    def __init__(self) -> None:
        self.summary_calls = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if "dynamic context summary" in request.prompt:
            self.summary_calls += 1
            return ResponderReply(
                text="persisted dyn summary",
                usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
            )
        if request.tool_results:
            return ResponderReply(text="done")
        return ResponderReply(
            text="",
            tool_calls=(ToolCall(id="call-1", name="echo", arguments={"text": "hi"}),),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return len(text.split())


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_TIMEOUT",
        "HELLEN_MODEL_CONTEXT_WINDOW",
        "HELLEN_MODEL_MAX_OUTPUT",
        "HELLEN_MODEL_TOKENIZER",
        "HELLEN_DESCRIPTION_MODEL",
        "HELLEN_DESCRIPTION_MAX_CHARS",
        "HELLEN_DESCRIPTION_TIMEOUT",
        "HELLEN_DYN_SUMMARY_MODEL",
        "HELLEN_DYN_SUMMARY_MAX_CHARS",
        "HELLEN_DYN_SUMMARY_TIMEOUT",
        "HELLEN_DYN_SUMMARY_TIMEOUT_S",
    ):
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


async def test_dyn_summary_settings_save_load_restart_partial_and_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = DynProvider()
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        status, initial = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert initial["dyn_summary_model"] is None
        assert initial["dyn_summary_max_chars"] == 800
        assert initial["dyn_summary_timeout"] == 30.0
        assert initial["dyn_summary_configured"] is False

        status, saved = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={
                "dyn_summary_model": DYN_MODEL,
                "dyn_summary_max_chars": 80,
                "dyn_summary_timeout": 2.5,
            },
        )
        assert status == 200
        assert saved["dyn_summary_model"] == DYN_MODEL
        assert saved["dyn_summary_max_chars"] == 80
        assert saved["dyn_summary_timeout"] == 2.5
        assert saved["dyn_summary_configured"] is True
        assert saved["saved"] is True
        assert saved["restart_required"] is True
        assert saved["applied"] is False
        assert runtime.dyn_generator is None

        settings_path = tmp_path / "model.json"
        assert settings_path.exists()
        assert stat.S_IMODE(settings_path.stat().st_mode) == 0o600
        persisted = json.loads(settings_path.read_text(encoding="utf-8"))
        assert persisted["dyn_summary_model"] == DYN_MODEL
        assert persisted["dyn_summary_max_chars"] == 80
        assert persisted["dyn_summary_timeout"] == 2.5
        stored = ModelSettingsStore(tmp_path).load()
        assert stored is not None
        assert stored.dyn_summary_model == DYN_MODEL
        assert stored.dyn_summary_max_chars == 80
        assert stored.dyn_summary_timeout == 2.5

        status, partial = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"dyn_summary_max_chars": 64},
        )
        assert status == 200
        assert partial["dyn_summary_model"] == DYN_MODEL
        assert partial["dyn_summary_max_chars"] == 64
        assert partial["dyn_summary_timeout"] == 2.5
    finally:
        runtime.stop()

    restarted = Runtime(tmp_path, model_provider=provider)
    info2 = await restarted.start()
    try:
        assert restarted.dyn_generator is not None
        assert restarted.dyn_summary_generator is restarted.dyn_generator
        assert restarted.dyn_summary_config.max_chars == 64
        assert restarted.dyn_summary_config.timeout_s == 2.5
        assert info2.dyn_generator == {
            "enabled": True,
            "model": DYN_MODEL,
            "max_chars": 64,
            "timeout": 2.5,
        }
        status, settings = _request(
            info2.api_url + "/api/v1/model-settings",
            token=info2.token,
        )
        assert status == 200
        assert settings["dyn_summary_model"] == DYN_MODEL
        assert settings["dyn_summary_max_chars"] == 64
        assert settings["dyn_summary_timeout"] == 2.5
        assert settings["restart_required"] is False
        assert settings["applied"] is True

        assert restarted._agent is not None
        session = await restarted._agent.create_session(
            "role-assistant",
            cwd=str(tmp_path),
        )
        result = await restarted._agent.send(session.id, "hello persisted")
        assert result.agent_turn.text == "done"
        summaries = await restarted._agent.summaries(session.id)
        assert len(summaries) == 1
        assert summaries[0].text == "persisted dyn summary"
        assert summaries[0].status is DynStatus.ACTIVE
        assert summaries[0].source == "model"
        assert summaries[0].usage == TokenUsage(4, 2, 6)
        assert provider.summary_calls == 1

        status, cleared = _request(
            info2.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info2.token,
            payload={"dyn_summary_model": None},
        )
        assert status == 200
        assert cleared["dyn_summary_model"] is None
        assert cleared["dyn_summary_max_chars"] == 64
        assert cleared["dyn_summary_timeout"] == 2.5
        assert cleared["dyn_summary_configured"] is False
        assert cleared["restart_required"] is True
    finally:
        restarted.stop()

    disabled = Runtime(tmp_path, model_provider=provider)
    info3 = await disabled.start()
    try:
        assert disabled.dyn_generator is None
        assert info3.dyn_generator["enabled"] is False
        assert info3.dyn_generator["model"] is None
        assert info3.dyn_generator["max_chars"] == 64
        assert info3.dyn_generator["timeout"] == 2.5
    finally:
        disabled.stop()


async def test_dyn_summary_settings_validation_partial_and_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path, model_provider=DynProvider())
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/model-settings"
        invalid: list[dict[str, object]] = [
            {"dyn_summary_model": 123},
            {"dyn_summary_model": ""},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_max_chars": 0},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_max_chars": -1},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_max_chars": True},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_max_chars": 1.5},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_timeout": 0},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_timeout": -1},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_timeout": True},
            {"dyn_summary_model": DYN_MODEL, "dyn_summary_timeout": "bad"},
            {"dyn_summary_model": DYN_MODEL, "unknown_dyn": 1},
        ]
        for payload in invalid:
            status, problem = _request(base, method="PUT", token=info.token, payload=payload)
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, saved = _request(
            base,
            method="PUT",
            token=info.token,
            payload={
                "dyn_summary_model": DYN_MODEL,
                "dyn_summary_max_chars": 90,
                "dyn_summary_timeout": 3.5,
            },
        )
        assert status == 200
        assert saved["dyn_summary_model"] == DYN_MODEL

        status, updated = _request(
            base,
            method="PUT",
            token=info.token,
            payload={"dyn_summary_timeout": 1.75},
        )
        assert status == 200
        assert updated["dyn_summary_model"] == DYN_MODEL
        assert updated["dyn_summary_max_chars"] == 90
        assert updated["dyn_summary_timeout"] == 1.75

        status, cleared = _request(
            base,
            method="PUT",
            token=info.token,
            payload={"dyn_summary_model": ""},
        )
        assert status == 200
        assert cleared["dyn_summary_model"] is None
        assert cleared["dyn_summary_max_chars"] == 90
        assert cleared["dyn_summary_timeout"] == 1.75
    finally:
        runtime.stop()


async def test_dyn_summary_settings_env_args_precedence_and_not_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    store = ModelSettingsStore(tmp_path)
    store.save(
        ModelSettings(
            dyn_summary_model=DYN_MODEL,
            dyn_summary_max_chars=80,
            dyn_summary_timeout=2.5,
        )
    )

    monkeypatch.setenv("HELLEN_DYN_SUMMARY_MODEL", DYN_MODEL)
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_MAX_CHARS", "55")
    monkeypatch.setenv("HELLEN_DYN_SUMMARY_TIMEOUT", "1.5")
    env_runtime = Runtime(tmp_path, model_provider=DynProvider())
    await env_runtime.start()
    try:
        assert env_runtime.dyn_generator is not None
        assert env_runtime.dyn_summary_config.max_chars == 55
        assert env_runtime.dyn_summary_config.timeout_s == 1.5
        assert env_runtime.info is not None
        assert env_runtime.info.dyn_generator["max_chars"] == 55
        status, settings = _request(
            env_runtime.info.api_url + "/api/v1/model-settings",
            token=env_runtime.info.token,
        )
        assert status == 200
        assert settings["dyn_summary_max_chars"] == 80
        assert settings["restart_required"] is True
    finally:
        env_runtime.stop()

    arg_runtime = Runtime(
        tmp_path,
        model_provider=DynProvider(),
        dyn_summary_model=DYN_MODEL,
        dyn_summary_max_chars=99,
        dyn_summary_timeout=3.0,
    )
    arg_info = await arg_runtime.start()
    try:
        assert arg_runtime.dyn_generator is not None
        assert arg_runtime.dyn_summary_config.max_chars == 99
        assert arg_runtime.dyn_summary_config.timeout_s == 3.0
        assert arg_info.dyn_generator["max_chars"] == 99
        assert arg_info.dyn_generator["timeout"] == 3.0
    finally:
        arg_runtime.stop()

    disabled_runtime = Runtime(
        tmp_path,
        model_provider=DynProvider(),
        dyn_summary_model="",
    )
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_runtime.dyn_generator is None
        assert disabled_info.dyn_generator["enabled"] is False
    finally:
        disabled_runtime.stop()

    _clear_env(monkeypatch)
    missing_dir = tmp_path / "missing"
    ModelSettingsStore(missing_dir).save(ModelSettings(dyn_summary_model="missing/model"))
    with pytest.raises(ValueError, match="not found"):
        Runtime(missing_dir, model_provider=DynProvider())

    rescued = Runtime(
        missing_dir,
        model_provider=DynProvider(),
        dyn_summary_model=DYN_MODEL,
    )
    await rescued.start()
    try:
        assert rescued.dyn_generator is not None
        assert rescued.info is not None
        assert rescued.info.dyn_generator["model"] == DYN_MODEL
    finally:
        rescued.stop()


async def test_dyn_summary_settings_safe_metadata_no_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "dyn-settings-secret"
    runtime = Runtime(tmp_path, model_provider=DynProvider())
    info = await runtime.start()
    try:
        status, saved = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={
                "url": "http://127.0.0.1:1/v1/chat/completions",
                "model": "http-model",
                "api_key": secret,
                "dyn_summary_model": DYN_MODEL,
                "dyn_summary_max_chars": 70,
                "dyn_summary_timeout": 2.0,
            },
        )
        assert status == 200
        assert saved["api_key_set"] is True
        assert "api_key" not in saved
        for surface in (
            json.dumps(saved),
            json.dumps(info.models),
            json.dumps(info.dyn_generator),
            json.dumps(info.dyn_summary),
        ):
            assert secret not in surface
        persisted = (tmp_path / "model.json").read_text(encoding="utf-8")
        assert secret in persisted
        status, loaded = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert loaded["dyn_summary_model"] == DYN_MODEL
        assert loaded["dyn_summary_max_chars"] == 70
        assert loaded["dyn_summary_timeout"] == 2.0
        assert secret not in json.dumps(loaded)
    finally:
        runtime.stop()
