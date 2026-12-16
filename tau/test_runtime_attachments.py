"""tau: attachments/blocks in runtime sessions API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_runtime.runtime import Runtime


class FakeVisionModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeVisionModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        if body.get("stream"):
            payload = (
                b'data: {"choices":[{"delta":{"content":"vision "}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"stream"}}]}\n\n'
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


async def _upload_blob(info: Any, data: bytes) -> dict[str, object]:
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
    return uploaded


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


def _attachment(ref: dict[str, object]) -> dict[str, object]:
    return {
        "sha256": ref["sha256"],
        "media_type": ref["media_type"],
        "size": ref["size"],
    }


def _content_has_image(call: dict[str, Any], data: bytes) -> None:
    content = call["body"]["messages"][0]["content"]
    assert isinstance(content, list)
    image = next(item for item in content if item.get("type") == "image_url")
    assert image == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(data).decode()}"},
    }


async def _open_stream(
    api_url: str,
    session_id: str,
    token: str,
    payload: dict[str, object],
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    parsed = urlsplit(api_url)
    assert parsed.hostname is not None and parsed.port is not None
    body = json.dumps(payload).encode("utf-8")
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    headers = [
        f"POST /api/v1/sessions/{session_id}/messages/stream HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        f"Authorization: Bearer {token}",
        "X-Hellen-Api: 1",
    ]
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
    return reader, writer, head


def _parse_frame(frame: bytes) -> tuple[str, dict[str, object]]:
    lines = frame.decode("utf-8").strip().split("\n")
    event_type = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    data_line = next(line for line in lines if line.startswith("data: "))
    return event_type, json.loads(data_line.removeprefix("data: "))


async def test_send_attachment_block_stream_history_and_reopen(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    for name in (
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    data = b"\x89PNG\r\n\x1a\nattachment-vision"
    with _fake_vision_model() as url:
        runtime = Runtime(
            tmp_path,
            model_url=url,
            model="vision-model",
            api_key="attachment-secret",
            model_timeout=5,
        )
        info = await runtime.start()
        try:
            uploaded = await _upload_blob(info, data)
            sha = str(uploaded["sha256"])
            expected_attachment = {
                "sha256": sha,
                "media_type": "image/png",
                "size": len(data),
                "uri": f"blob://{sha}",
            }
            session_id = await _create_session(info, tmp_path)

            # attachments list on /messages
            status, sent = _request(
                info.api_url + f"/api/v1/sessions/{session_id}/messages",
                method="POST",
                token=info.token,
                payload={
                    "text": "look",
                    "attachments": [_attachment(uploaded)],
                },
            )
            assert status == 200
            user_turn = sent["user_turn"]
            assert isinstance(user_turn, dict)
            assert user_turn["attachments"] == [expected_attachment]
            assert sent["attachments"] == [expected_attachment]
            _content_has_image(FakeVisionModel.calls[-1], data)

            # blocks list on /messages
            status, sent_blocks = _request(
                info.api_url + f"/api/v1/sessions/{session_id}/messages",
                method="POST",
                token=info.token,
                payload={
                    "text": "look blocks",
                    "blocks": [
                        {"type": "text", "text": "look blocks"},
                        {
                            "type": "blob_ref",
                            "sha256": sha,
                            "media_type": "image/png",
                            "size": len(data),
                        },
                    ],
                },
            )
            assert status == 200
            user_blocks = sent_blocks["user_turn"]
            assert isinstance(user_blocks, dict)
            assert user_blocks["attachments"] == [expected_attachment]
            _content_has_image(FakeVisionModel.calls[-1], data)

            # stream with attachments
            reader, writer, head = await _open_stream(
                info.api_url,
                session_id,
                info.token,
                {"text": "look stream", "attachments": [_attachment(uploaded)]},
            )
            try:
                assert b"200 OK" in head
                frames: list[tuple[str, dict[str, object]]] = []
                while True:
                    frame = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=3)
                    event_type, payload = _parse_frame(frame)
                    frames.append((event_type, payload))
                    if event_type in {"message.done", "message.error"}:
                        break
            finally:
                writer.close()
                await writer.wait_closed()
            assert frames[-1][0] == "message.done"
            start_payload = next(payload for kind, payload in frames if kind == "message.start")
            start_turn = start_payload["turn"]
            assert isinstance(start_turn, dict)
            assert start_turn["attachments"] == [expected_attachment]
            _content_has_image(FakeVisionModel.calls[-1], data)
            assert FakeVisionModel.calls[-1]["body"]["stream"] is True

            # history / line / read include attachments
            for suffix in ("history", "line", "read"):
                status, payload = _request(
                    info.api_url + f"/api/v1/sessions/{session_id}/{suffix}",
                    token=info.token,
                )
                assert status == 200
                turns = payload["turns"]
                assert isinstance(turns, list)
                first_turn = turns[0]
                assert isinstance(first_turn, dict)
                assert first_turn["attachments"] == [expected_attachment]
        finally:
            runtime.stop()

        # reopen with same data_dir and verify persisted attachment
        restarted = Runtime(
            tmp_path,
            model_url=url,
            model="vision-model",
            api_key="attachment-secret",
            model_timeout=5,
        )
        info2 = await restarted.start()
        try:
            status, history = _request(
                info2.api_url + f"/api/v1/sessions/{session_id}/history",
                token=info2.token,
            )
            assert status == 200
            turns = history["turns"]
            assert isinstance(turns, list)
            first_turn = turns[0]
            assert isinstance(first_turn, dict)
            assert first_turn["attachments"] == [expected_attachment]
        finally:
            restarted.stop()


async def test_attachments_validation_and_no_attachment_backcompat(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    for name in ("HELLEN_MODEL_URL", "HELLEN_MODEL_MODEL", "HELLEN_MODEL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        status, plain = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "plain"},
        )
        assert status == 200
        user_turn = plain["user_turn"]
        assert isinstance(user_turn, dict)
        assert user_turn["attachments"] == []
        assert plain["attachments"] == []

        invalid_payloads: list[dict[str, object]] = [
            {"text": "x", "attachments": "bad"},
            {"text": "x", "attachments": [{"sha256": "0" * 64}]},
            {
                "text": "x",
                "attachments": [{"sha256": "0" * 64, "media_type": "image/png", "size": True}],
            },
            {
                "text": "x",
                "attachments": [{"sha256": "0" * 64, "media_type": "image/png", "size": 1}],
            },
            {"text": "x", "blocks": "bad"},
            {"text": "x", "blocks": [{"type": "blob_ref", "sha256": "0" * 64}]},
            {
                "text": "x",
                "blocks": [
                    {
                        "type": "blob_ref",
                        "sha256": "0" * 64,
                        "media_type": "image/png",
                        "size": 1,
                        "data_base64": "aGk=",
                    }
                ],
            },
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                info.api_url + f"/api/v1/sessions/{session_id}/messages",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] in {
                "bad_request",
                "blob_not_found",
                "blob_mismatch",
            }
    finally:
        runtime.stop()
