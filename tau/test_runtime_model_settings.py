"""tau: model-settings persistence and API."""

from __future__ import annotations

import contextlib
import json
import stat
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.model_settings import ModelSettings, ModelSettingsStore
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_MODEL_READ,
    SCOPE_MODEL_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_READ,
    SCOPE_SETTINGS_WRITE,
    ClientToken,
)

ENV_NAMES = (
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_MODEL_TIMEOUT",
    "HELLEN_MODEL_CONTEXT_WINDOW",
    "HELLEN_MODEL_MAX_OUTPUT",
    "HELLEN_MODEL_TOKENIZER",
)


class FakeHttpModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeHttpModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        if body.get("stream"):
            payload = (
                b'data: {"choices":[{"delta":{"content":"http: "}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps(
            {
                "choices": [{"message": {"content": "http: hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@contextlib.contextmanager
def _fake_http_model() -> Iterator[str]:
    FakeHttpModel.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHttpModel)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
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


async def test_model_settings_save_get_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "settings-super-secret"
    with _fake_http_model() as url:
        runtime = Runtime(tmp_path)
        info = await runtime.start()
        try:
            status, initial = _request(
                info.api_url + "/api/v1/model-settings",
                token=info.token,
            )
            assert status == 200
            assert initial["configured"] is False
            assert initial["provider"] == "echo"
            assert initial["api_key_set"] is False
            assert "api_key" not in initial
            assert "model.settings" in info.capabilities

            payload = {
                "url": url,
                "model": "settings-model",
                "api_key": secret,
                "timeout": 5,
                "context_window": 4096,
                "max_output": 512,
                "tokenizer": "heuristic",
                "tools": ["echo", "workspace.write"],
            }
            status, saved = _request(
                info.api_url + "/api/v1/model-settings",
                method="PUT",
                token=info.token,
                payload=payload,
            )
            assert status == 200
            assert saved["configured"] is True
            assert saved["model"] == "settings-model"
            assert saved["provider"] == "http"
            assert saved["url_configured"] is True
            assert saved["url"]
            assert saved["url"] != url
            assert saved["api_key_set"] is True
            assert saved["timeout"] == 5
            assert saved["context_window"] == 4096
            assert saved["max_output"] == 512
            assert saved["tools"] == ["echo", "workspace.write"]
            assert saved["restart_required"] is True
            assert saved["applied"] is False
            assert "api_key" not in saved
            assert secret not in json.dumps(saved)

            settings_path = tmp_path / "model.json"
            assert settings_path.exists()
            assert stat.S_IMODE(settings_path.stat().st_mode) == 0o600
            persisted = json.loads(settings_path.read_text(encoding="utf-8"))
            assert persisted["url"] == url
            assert persisted["model"] == "settings-model"
            assert persisted["api_key"] == secret
            assert persisted["tools"] == ["echo", "workspace.write"]

            status, loaded = _request(
                info.api_url + "/api/v1/model-settings",
                token=info.token,
            )
            assert status == 200
            assert loaded["model"] == "settings-model"
            assert loaded["api_key_set"] is True
            assert loaded["restart_required"] is True
            assert secret not in json.dumps(loaded)
            assert secret not in json.dumps(info.models)
        finally:
            runtime.stop()

        restarted = Runtime(tmp_path)
        info2 = await restarted.start()
        try:
            assert [item["key"] for item in info2.models] == ["http/settings-model"]
            assert info2.models[0]["context_window"] == 4096
            assert info2.models[0]["max_output"] == 512
            assert secret not in json.dumps(info2.models)

            status, settings = _request(
                info2.api_url + "/api/v1/model-settings",
                token=info2.token,
            )
            assert status == 200
            assert settings["configured"] is True
            assert settings["model"] == "settings-model"
            assert settings["api_key_set"] is True
            assert settings["restart_required"] is False
            assert settings["applied"] is True
            assert secret not in json.dumps(settings)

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
            agent_turn = sent["agent_turn"]
            assert isinstance(agent_turn, dict)
            assert agent_turn["text"] == "http: hello"
            assert FakeHttpModel.calls[-1]["auth"] == f"Bearer {secret}"
            assert FakeHttpModel.calls[-1]["body"]["model"] == "settings-model"
        finally:
            restarted.stop()


async def test_model_settings_validation_and_partial_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        url = "http://127.0.0.1:1/v1/chat/completions"
        invalid_payloads: list[dict[str, object]] = [
            {},
            {"url": url},
            {"model": "m"},
            {"url": "not-a-url", "model": "m"},
            {"url": url, "model": ""},
            {"url": url, "model": "m", "unknown": 1},
            {"url": url, "model": "m", "timeout": 0},
            {"url": url, "model": "m", "timeout": "bad"},
            {"url": url, "model": "m", "context_window": 0},
            {"url": url, "model": "m", "context_window": 128, "max_output": 256},
            {"url": url, "model": "m", "tools": "echo"},
            {"url": url, "model": "m", "tools": [""]},
            {"url": url, "model": "m", "api_key": 123},
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                info.api_url + "/api/v1/model-settings",
                method="PUT",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        secret = "partial-secret"
        status, saved = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={
                "url": url,
                "model": "partial-model",
                "api_key": secret,
                "tools": ["echo"],
            },
        )
        assert status == 200
        assert saved["api_key_set"] is True

        # Partial PUT preserves omitted fields and secret.
        status, updated = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"timeout": 7},
        )
        assert status == 200
        assert updated["model"] == "partial-model"
        assert updated["timeout"] == 7
        assert updated["tools"] == ["echo"]
        assert updated["api_key_set"] is True
        assert secret not in json.dumps(updated)

        # Explicit empty api_key clears it.
        status, cleared = _request(
            info.api_url + "/api/v1/model-settings",
            method="PUT",
            token=info.token,
            payload={"api_key": ""},
        )
        assert status == 200
        assert cleared["api_key_set"] is False
    finally:
        runtime.stop()


async def test_model_settings_auth_and_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    model_reader = "model-reader"
    settings_reader = "settings-reader"
    model_writer = "model-writer"
    settings_writer = "settings-writer"
    sessions_reader = "sessions-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            model_reader: ClientToken("mr", "user:mr", frozenset({SCOPE_MODEL_READ})),
            settings_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SETTINGS_READ}),
            ),
            model_writer: ClientToken("mw", "user:mw", frozenset({SCOPE_MODEL_WRITE})),
            settings_writer: ClientToken(
                "sw",
                "user:sw",
                frozenset({SCOPE_SETTINGS_WRITE}),
            ),
            sessions_reader: ClientToken(
                "ss",
                "user:ss",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/model-settings"
        status, _ = _request(base, token=model_reader)
        assert status == 200
        status, _ = _request(base, token=settings_reader)
        assert status == 200
        status, forbidden = _request(base, token=sessions_reader)
        assert status == 403
        assert forbidden["code"] == "forbidden"

        payload: dict[str, object] = {
            "url": "http://127.0.0.1:1/v1/chat/completions",
            "model": "m",
        }
        status, forbidden = _request(base, method="PUT", token=model_reader, payload=payload)
        assert status == 403
        status, forbidden = _request(
            base,
            method="PUT",
            token=settings_reader,
            payload=payload,
        )
        assert status == 403

        status, saved = _request(base, method="PUT", token=model_writer, payload=payload)
        assert status == 200
        status, saved = _request(
            base,
            method="PUT",
            token=settings_writer,
            payload={"model": "m2"},
        )
        assert status == 200
        assert saved["model"] == "m2"

        status, unauthorized = _request(base, token="wrong")
        assert status == 401
    finally:
        runtime.stop()


async def test_model_settings_args_override_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    with _fake_http_model() as url:
        store = ModelSettingsStore(tmp_path)
        store.save(
            ModelSettings(
                url="http://127.0.0.1:1/v1/chat/completions",
                model="file-model",
                api_key="file-secret",
            )
        )
        runtime = Runtime(
            tmp_path,
            model_url=url,
            model="arg-model",
            api_key="arg-secret",
            model_timeout=5,
        )
        info = await runtime.start()
        try:
            assert [item["key"] for item in info.models] == ["http/arg-model"]
            status, created = _request(
                info.api_url + "/api/v1/sessions",
                method="POST",
                token=info.token,
                payload={"role": "role-assistant", "cwd": str(tmp_path)},
            )
            assert status == 201
            session_id = str(created["id"])
            status, sent = _request(
                info.api_url + f"/api/v1/sessions/{session_id}/messages",
                method="POST",
                token=info.token,
                payload={"text": "hello"},
            )
            assert status == 200
            agent_turn = sent["agent_turn"]
            assert isinstance(agent_turn, dict)
            assert agent_turn["text"] == "http: hello"
            assert FakeHttpModel.calls[-1]["auth"] == "Bearer arg-secret"
            assert FakeHttpModel.calls[-1]["body"]["model"] == "arg-model"
        finally:
            runtime.stop()
