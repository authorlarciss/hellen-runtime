"""tau: persisted description generator settings in model.json/API."""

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
    ModelManifest,
    ResponderReply,
    StreamChunk,
    TokenUsage,
    ToolCall,
)

from hellen_runtime.model_settings import ModelSettingsStore
from hellen_runtime.runtime import Runtime

DESCRIPTION_MODEL = "desc/desc-1"


class DescriptionProvider:
    manifest = ModelManifest(
        provider_id="desc",
        model="desc-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.desc_calls = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if "Write a short description of this tool call" in request.prompt:
            self.desc_calls += 1
            return ResponderReply(
                text="Persisted generated description",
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


async def test_description_settings_save_load_restart_and_partial_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = DescriptionProvider()
    runtime = Runtime(tmp_path, model_provider=provider)
    info = await runtime.start()
    try:
        status, initial = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert initial["description_model"] is None
        assert initial["description_max_chars"] == 120
        assert initial["description_timeout"] == 5.0
        assert initial["description_configured"] is False

        status, saved = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={
                "description_model": DESCRIPTION_MODEL,
                "description_max_chars": 80,
                "description_timeout": 2.5,
            },
        )
        assert status == 200
        assert saved["description_model"] == DESCRIPTION_MODEL
        assert saved["description_max_chars"] == 80
        assert saved["description_timeout"] == 2.5
        assert saved["description_configured"] is True
        assert saved["saved"] is True
        assert saved["restart_required"] is True
        assert saved["applied"] is False
        assert runtime.description_generator is None

        settings_path = tmp_path / "model.json"
        assert settings_path.exists()
        assert stat.S_IMODE(settings_path.stat().st_mode) == 0o600
        persisted = json.loads(settings_path.read_text(encoding="utf-8"))
        assert persisted["description_model"] == DESCRIPTION_MODEL
        assert persisted["description_max_chars"] == 80
        assert persisted["description_timeout"] == 2.5
        stored = ModelSettingsStore(tmp_path).load()
        assert stored is not None
        assert stored.description_model == DESCRIPTION_MODEL
        assert stored.description_max_chars == 80
        assert stored.description_timeout == 2.5

        # Partial PUT preserves omitted description fields.
        status, partial = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"description_max_chars": 64},
        )
        assert status == 200
        assert partial["description_model"] == DESCRIPTION_MODEL
        assert partial["description_max_chars"] == 64
        assert partial["description_timeout"] == 2.5
    finally:
        runtime.stop()

    restarted = Runtime(tmp_path, model_provider=provider)
    info2 = await restarted.start()
    try:
        assert restarted.description_generator is not None
        assert restarted.description_generator.max_chars == 64
        assert restarted.description_generator.timeout == 2.5
        assert info2.description_generator == {
            "enabled": True,
            "model": DESCRIPTION_MODEL,
            "max_chars": 64,
            "timeout": 2.5,
        }
        status, settings = _request(
            info2.api_url + "/api/v1/model-settings",
            token=info2.token,
        )
        assert status == 200
        assert settings["description_model"] == DESCRIPTION_MODEL
        assert settings["description_max_chars"] == 64
        assert settings["description_timeout"] == 2.5
        assert settings["restart_required"] is False
        assert settings["applied"] is True

        # Persisted settings actually create the generator used by runtime.
        status, created = _request(
            info2.api_url + "/api/v1/sessions",
            method="POST",
            token=info2.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = str(created["id"])
        status, sent = _request(
            info2.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info2.token,
            payload={"text": "hello"},
        )
        assert status == 200
        step = sent["tool_steps"][0]
        assert step["description"] == "Persisted generated description"
        assert step["description_source"] == "generator"
        assert provider.desc_calls == 1

        # Clearing description_model persists and preserves max/time until restart.
        status, cleared = _request(
            info2.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info2.token,
            payload={"description_model": None},
        )
        assert status == 200
        assert cleared["description_model"] is None
        assert cleared["description_max_chars"] == 64
        assert cleared["description_timeout"] == 2.5
        assert cleared["description_configured"] is False
        assert cleared["restart_required"] is True
    finally:
        restarted.stop()

    disabled = Runtime(tmp_path, model_provider=provider)
    info3 = await disabled.start()
    try:
        assert disabled.description_generator is None
        assert info3.description_generator["enabled"] is False
        assert info3.description_generator["model"] is None
        assert info3.description_generator["max_chars"] == 64
        assert info3.description_generator["timeout"] == 2.5
    finally:
        disabled.stop()


async def test_description_settings_validation_and_partial_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path, model_provider=DescriptionProvider())
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/model-settings"
        invalid: list[dict[str, object]] = [
            {"description_model": 123},
            {"description_model": ""},
            {"description_model": "desc/desc-1", "description_max_chars": 0},
            {"description_model": "desc/desc-1", "description_max_chars": -1},
            {"description_model": "desc/desc-1", "description_max_chars": True},
            {"description_model": "desc/desc-1", "description_max_chars": 1.5},
            {"description_model": "desc/desc-1", "description_timeout": 0},
            {"description_model": "desc/desc-1", "description_timeout": -1},
            {"description_model": "desc/desc-1", "description_timeout": True},
            {"description_model": "desc/desc-1", "description_timeout": "bad"},
            {"description_model": "desc/desc-1", "unknown_description": 1},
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
                "description_model": DESCRIPTION_MODEL,
                "description_max_chars": 90,
                "description_timeout": 3.5,
            },
        )
        assert status == 200
        assert saved["description_model"] == DESCRIPTION_MODEL

        status, updated = _request(
            base,
            method="PUT",
            token=info.token,
            payload={"description_timeout": 1.75},
        )
        assert status == 200
        assert updated["description_model"] == DESCRIPTION_MODEL
        assert updated["description_max_chars"] == 90
        assert updated["description_timeout"] == 1.75

        status, cleared = _request(
            base,
            method="PUT",
            token=info.token,
            payload={"description_model": ""},
        )
        assert status == 200
        assert cleared["description_model"] is None
        assert cleared["description_max_chars"] == 90
        assert cleared["description_timeout"] == 1.75
    finally:
        runtime.stop()


async def test_description_settings_env_args_priority_and_model_not_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    store = ModelSettingsStore(tmp_path)
    from hellen_runtime.model_settings import ModelSettings

    store.save(
        ModelSettings(
            description_model=DESCRIPTION_MODEL,
            description_max_chars=80,
            description_timeout=2.5,
        )
    )

    monkeypatch.setenv("HELLEN_DESCRIPTION_MODEL", DESCRIPTION_MODEL)
    monkeypatch.setenv("HELLEN_DESCRIPTION_MAX_CHARS", "55")
    monkeypatch.setenv("HELLEN_DESCRIPTION_TIMEOUT", "1.5")
    env_runtime = Runtime(tmp_path, model_provider=DescriptionProvider())
    await env_runtime.start()
    try:
        assert env_runtime.description_generator is not None
        assert env_runtime.description_generator.max_chars == 55
        assert env_runtime.description_generator.timeout == 1.5
        assert env_runtime.info is not None
        assert env_runtime.info.description_generator["max_chars"] == 55
        status, settings = _request(
            env_runtime.info.api_url + "/api/v1/model-settings",
            token=env_runtime.info.token,
        )
        assert status == 200
        # Stored settings remain visible; effective env config differs.
        assert settings["description_max_chars"] == 80
        assert settings["restart_required"] is True
    finally:
        env_runtime.stop()

    arg_runtime = Runtime(
        tmp_path,
        model_provider=DescriptionProvider(),
        description_model=DESCRIPTION_MODEL,
        description_max_chars=99,
        description_timeout=3.0,
    )
    arg_info = await arg_runtime.start()
    try:
        assert arg_runtime.description_generator is not None
        assert arg_runtime.description_generator.max_chars == 99
        assert arg_runtime.description_generator.timeout == 3.0
        assert arg_info.description_generator["max_chars"] == 99
        assert arg_info.description_generator["timeout"] == 3.0
    finally:
        arg_runtime.stop()

    # Explicit empty model disables even env/file model.
    disabled_runtime = Runtime(
        tmp_path,
        model_provider=DescriptionProvider(),
        description_model="",
    )
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_runtime.description_generator is None
        assert disabled_info.description_generator["enabled"] is False
    finally:
        disabled_runtime.stop()

    # Missing model in persisted settings -> explicit config error on restart.
    _clear_env(monkeypatch)
    missing_dir = tmp_path / "missing"
    ModelSettingsStore(missing_dir).save(ModelSettings(description_model="missing/model"))
    with pytest.raises(ValueError, match="not found"):
        Runtime(missing_dir, model_provider=DescriptionProvider())

    # Explicit valid arg overrides missing persisted model.
    rescued = Runtime(
        missing_dir,
        model_provider=DescriptionProvider(),
        description_model=DESCRIPTION_MODEL,
    )
    await rescued.start()
    try:
        assert rescued.description_generator is not None
        assert rescued.info is not None
        assert rescued.info.description_generator["model"] == DESCRIPTION_MODEL
    finally:
        rescued.stop()


async def test_description_settings_safe_metadata_no_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "description-settings-secret"
    runtime = Runtime(tmp_path, model_provider=DescriptionProvider())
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
                "description_model": DESCRIPTION_MODEL,
                "description_max_chars": 70,
                "description_timeout": 2.0,
            },
        )
        assert status == 200
        assert saved["api_key_set"] is True
        assert "api_key" not in saved
        for surface in (
            json.dumps(saved),
            json.dumps(info.models),
            json.dumps(info.description_generator),
        ):
            assert secret not in surface
        persisted = (tmp_path / "model.json").read_text(encoding="utf-8")
        assert secret in persisted
        status, loaded = _request(
            info.api_url + "/api/v1/model-settings",
            token=info.token,
        )
        assert status == 200
        assert loaded["description_model"] == DESCRIPTION_MODEL
        assert loaded["description_max_chars"] == 70
        assert loaded["description_timeout"] == 2.0
        assert secret not in json.dumps(loaded)
    finally:
        runtime.stop()
