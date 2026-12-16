"""tau: HTTP model provider config in runtime bootstrap."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import SessionId, StreamKind

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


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
                b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":2,'
                b'"completion_tokens":3,"total_tokens":5}}\n\n'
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


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def test_explicit_http_model_config_complete_and_stream(tmp_path: Path) -> None:
    secret = "super-secret-key"
    with _fake_http_model() as url:
        runtime = Runtime(
            tmp_path,
            model_url=url,
            model="test-model",
            api_key=secret,
            model_timeout=5,
            model_context_window=4096,
            model_max_output=512,
            model_tokenizer="heuristic",
        )
        info = await runtime.start()
        try:
            models = info.models
            assert len(models) == 1
            model = models[0]
            assert model["key"] == "http/test-model"
            assert model["provider_id"] == "http"
            assert model["model"] == "test-model"
            assert model["context_window"] == 4096
            assert model["max_output"] == 512
            assert model["tokenizer"] == "heuristic"

            leak_surfaces = (
                json.dumps(ready_payload(info)),
                json.dumps(info.models),
                json.dumps(info.capabilities),
                repr(runtime._model_provider),
            )
            for surface in leak_surfaces:
                assert secret not in surface

            session_id = await _create_session(info, tmp_path)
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
            assert FakeHttpModel.calls[-1]["auth"] == f"Bearer {secret}"
            assert FakeHttpModel.calls[-1]["body"]["model"] == "test-model"

            agent = runtime._agent
            assert agent is not None

            async def collect() -> list[Any]:
                return [event async for event in agent.stream(SessionId(session_id), "stream")]

            events = await runtime._call_on_loop(collect())
            deltas = "".join(event.text or "" for event in events if event.kind is StreamKind.DELTA)
            assert deltas == "http: hello"
            assert events[-1].kind is StreamKind.DONE
            assert FakeHttpModel.calls[-1]["body"]["stream"] is True
            assert FakeHttpModel.calls[-1]["auth"] == f"Bearer {secret}"

            status, capabilities = _request(
                info.api_url + "/api/v1/capabilities",
                token=info.token,
            )
            assert status == 200
            assert secret not in json.dumps(capabilities)
            assert capabilities["models"][0]["key"] == "http/test-model"  # type: ignore[index]
        finally:
            runtime.stop()


async def test_env_http_model_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "env-secret-key"
    with _fake_http_model() as url:
        monkeypatch.setenv("HELLEN_MODEL_URL", url)
        monkeypatch.setenv("HELLEN_MODEL_MODEL", "env-model")
        monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
        monkeypatch.setenv("HELLEN_MODEL_TIMEOUT", "5")
        monkeypatch.setenv("HELLEN_MODEL_CONTEXT_WINDOW", "2048")
        monkeypatch.setenv("HELLEN_MODEL_MAX_OUTPUT", "256")
        monkeypatch.setenv("HELLEN_MODEL_TOKENIZER", "whitespace")
        runtime = Runtime(tmp_path)
        info = await runtime.start()
        try:
            models = info.models
            assert len(models) == 1
            assert models[0]["key"] == "http/env-model"
            assert models[0]["provider_id"] == "http"
            assert models[0]["context_window"] == 2048
            assert models[0]["max_output"] == 256
            assert models[0]["tokenizer"] == "whitespace"
            assert secret not in json.dumps(ready_payload(info))
            assert secret not in json.dumps(info.models)
            assert secret not in json.dumps(info.capabilities)

            session_id = await _create_session(info, tmp_path)
            status, sent = _request(
                info.api_url + f"/api/v1/sessions/{session_id}/messages",
                method="POST",
                token=info.token,
                payload={"text": "hi"},
            )
            assert status == 200
            agent_turn = sent["agent_turn"]
            assert isinstance(agent_turn, dict)
            assert agent_turn["text"] == "http: hello"
            assert FakeHttpModel.calls[-1]["auth"] == f"Bearer {secret}"
            assert FakeHttpModel.calls[-1]["body"]["model"] == "env-model"
        finally:
            runtime.stop()


async def test_http_model_fallback_to_echo_without_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_TIMEOUT",
        "HELLEN_MODEL_CONTEXT_WINDOW",
        "HELLEN_MODEL_MAX_OUTPUT",
        "HELLEN_MODEL_TOKENIZER",
    ):
        monkeypatch.delenv(name, raising=False)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert [item["key"] for item in info.models] == ["echo/echo-1"]
        assert runtime._agent is not None
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello"},
        )
        assert status == 200
        agent_turn = sent["agent_turn"]
        assert isinstance(agent_turn, dict)
        assert agent_turn["text"] == "echo: hello"
    finally:
        runtime.stop()
