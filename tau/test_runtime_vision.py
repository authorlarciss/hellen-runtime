"""tau: shared blob_store wiring for HTTP model vision requests."""

from __future__ import annotations

import base64
import contextlib
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    Session,
    SessionId,
    TextBlock,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_runtime.main import ready_payload
from hellen_runtime.model_config import ModelConfig
from hellen_runtime.runtime import Runtime

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class FakeVisionModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeVisionModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        payload = json.dumps(
            {
                "choices": [{"message": {"content": "vision-ok"}}],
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
def _fake_vision_model() -> Iterator[str]:
    FakeVisionModel.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVisionModel)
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


def _chat_request(ref: BlobRef) -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-assistant", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="look",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-assistant"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(
        session=session,
        user_turn=turn,
        role=role,
        prompt="look",
        blocks=(TextBlock("look"), BlobRefBlock(blob_ref=ref)),
    )


def test_model_config_without_blob_store_has_vision_false() -> None:
    provider = ModelConfig(
        url="http://127.0.0.1:1/v1/chat/completions",
        model="vision-model",
    ).make_provider()
    assert provider.manifest.vision is False


async def test_runtime_http_model_vision_uses_shared_blob_store(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    secret = "vision-super-secret"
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
    with _fake_vision_model() as url:
        runtime = Runtime(
            tmp_path,
            model_url=url,
            model="vision-model",
            api_key=secret,
            model_timeout=5,
        )
        info = await runtime.start()
        try:
            assert info.models[0]["vision"] is True
            assert info.models[0]["key"] == "http/vision-model"

            data = b"\x89PNG\r\n\x1a\nvision-bytes"
            status, uploaded = _request(
                info.api_url + "/api/v1/blobs",
                method="POST",
                token=info.token,
                payload={
                    "media_type": "image/png",
                    "data_base64": base64.b64encode(data).decode("ascii"),
                },
            )
            assert status == 201
            size = uploaded["size"]
            assert isinstance(size, int)
            ref = BlobRef(
                sha256=str(uploaded["sha256"]),
                media_type=str(uploaded["media_type"]),
                size=size,
            )
            provider = runtime._model_provider
            assert provider is not None
            reply = await provider.complete(_chat_request(ref))
            assert reply.text == "vision-ok"
            call = FakeVisionModel.calls[-1]
            assert call["auth"] == f"Bearer {secret}"
            content = call["body"]["messages"][0]["content"]
            assert isinstance(content, list)
            assert content[0] == {"type": "text", "text": "look"}
            assert content[1] == {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")
                },
            }

            surfaces = (
                json.dumps(ready_payload(info)),
                json.dumps(info.models),
                json.dumps(info.tools),
                json.dumps(info.capabilities),
                repr(provider),
            )
            for surface in surfaces:
                assert secret not in surface
        finally:
            runtime.stop()
