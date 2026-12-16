"""tau: runtime blob API and image backend wiring."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_BLOBS_READ,
    SCOPE_BLOBS_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)


def _request_raw(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"X-Hellen-Api": "1"} if token is not None else {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return (
                response.status,
                {key.lower(): value for key, value in response.headers.items()},
                response.read(),
            )
    except HTTPError as error:
        return (
            error.code,
            {key.lower(): value for key, value in error.headers.items()},
            error.read(),
        )


def _request_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], dict[str, object]]:
    status, headers, raw = _request_raw(
        url,
        method=method,
        token=token,
        payload=payload,
    )
    body = json.loads(raw.decode("utf-8")) if raw else {}
    return status, headers, body


async def test_blob_api_upload_download_meta_dedupe_and_errors(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert (tmp_path / "blobs").is_dir()
        data = b"\x89PNG\r\n\x1a\nfake-image-bytes"
        encoded = base64.b64encode(data).decode("ascii")
        sha = hashlib.sha256(data).hexdigest()

        status, headers, created = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={"media_type": "image/png", "data_base64": encoded},
        )
        assert status == 201
        assert created == {"sha256": sha, "media_type": "image/png", "size": len(data)}
        assert headers.get("location") == f"/api/v1/blobs/{sha}"
        assert (tmp_path / "blobs" / f"{sha}.bin").is_file()
        assert (tmp_path / "blobs" / f"{sha}.json").is_file()

        # Same bytes/media type dedupe to one stored blob.
        status, _, again = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={"media_type": "image/png", "data_base64": encoded},
        )
        assert status == 201
        assert again == created
        assert len(list((tmp_path / "blobs").glob("*.bin"))) == 1

        status, headers, downloaded = _request_raw(
            info.api_url + f"/api/v1/blobs/{sha}",
            token=info.token,
        )
        assert status == 200
        assert downloaded == data
        assert headers.get("content-type") == "image/png"
        assert headers.get("content-length") == str(len(data))

        status, _, meta = _request_json(
            info.api_url + f"/api/v1/blobs/{sha}/meta",
            token=info.token,
        )
        assert status == 200
        assert meta == created

        # Same content with another media type conflicts.
        status, _, conflict = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={"media_type": "image/jpeg", "data_base64": encoded},
        )
        assert status == 409
        assert conflict["code"] == "blob_conflict"

        invalid_payloads: list[dict[str, object]] = [
            {},
            {"media_type": "image/png"},
            {"data_base64": encoded},
            {"media_type": "bad media", "data_base64": encoded},
            {"media_type": "image/png", "data_base64": "not-base64"},
            {"media_type": "image/png", "data_base64": encoded, "extra": 1},
        ]
        for payload in invalid_payloads:
            status, _, error = _request_json(
                info.api_url + "/api/v1/blobs",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert error["code"] == "bad_request"

        status, _, missing = _request_json(
            info.api_url + "/api/v1/blobs/" + "0" * 64,
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "not_found"
        status, _, bad_sha = _request_json(
            info.api_url + "/api/v1/blobs/not-a-sha",
            token=info.token,
        )
        assert status == 400
        assert bad_sha["code"] == "bad_request"
        status, _, missing_meta = _request_json(
            info.api_url + "/api/v1/blobs/" + "0" * 64 + "/meta",
            token=info.token,
        )
        assert status == 404
        assert missing_meta["code"] == "not_found"
    finally:
        runtime.stop()


async def test_blob_api_limit(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path, blob_max_bytes=4)
    info = await runtime.start()
    try:
        status, _, error = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={
                "media_type": "application/octet-stream",
                "data_base64": base64.b64encode(b"12345").decode("ascii"),
            },
        )
        assert status == 413
        assert error["code"] == "blob_too_large"

        status, _, ok = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={
                "media_type": "application/octet-stream",
                "data_base64": base64.b64encode(b"1234").decode("ascii"),
            },
        )
        assert status == 201
        assert ok["size"] == 4
    finally:
        runtime.stop()


async def test_blob_api_auth_and_scopes(tmp_path: Path) -> None:
    reader = "blob-reader"
    writer = "blob-writer"
    sessions = "sessions-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader: ClientToken("br", "user:br", frozenset({SCOPE_BLOBS_READ})),
            writer: ClientToken("bw", "user:bw", frozenset({SCOPE_BLOBS_WRITE})),
            sessions: ClientToken("sr", "user:sr", frozenset({SCOPE_SESSIONS_READ})),
        },
    )
    info = await runtime.start()
    try:
        encoded = base64.b64encode(b"blob").decode("ascii")
        payload: dict[str, object] = {
            "media_type": "text/plain",
            "data_base64": encoded,
        }
        status, _, forbidden = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, _, created = _request_json(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=writer,
            payload=payload,
        )
        assert status == 201
        sha = str(created["sha256"])

        status, _, _ = _request_raw(
            info.api_url + f"/api/v1/blobs/{sha}",
            token=writer,
        )
        assert status == 403
        status, headers, data = _request_raw(
            info.api_url + f"/api/v1/blobs/{sha}",
            token=reader,
        )
        assert status == 200
        assert data == b"blob"
        assert headers.get("content-type") == "text/plain"
        status, _, meta = _request_json(
            info.api_url + f"/api/v1/blobs/{sha}/meta",
            token=reader,
        )
        assert status == 200
        assert meta["size"] == 4

        status, _, forbidden = _request_json(
            info.api_url + f"/api/v1/blobs/{sha}/meta",
            token=sessions,
        )
        assert status == 403
        status, _, unauthorized = _request_json(
            info.api_url + f"/api/v1/blobs/{sha}",
            token="wrong",
        )
        assert status == 401
    finally:
        runtime.stop()


async def test_image_backend_env_registers_image_edit_without_secret_leak(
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
    secret = "image-super-secret"
    monkeypatch.setenv("HELLEN_IMAGE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("HELLEN_IMAGE_API_KEY", secret)
    monkeypatch.setenv("HELLEN_IMAGE_TIMEOUT", "5")
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        tool_names = [item["name"] for item in info.tools]
        assert "image.edit" in tool_names
        assert "blobs" in info.capabilities
        image_tool = next(item for item in info.tools if item["name"] == "image.edit")
        assert image_tool["scopes"] == ["image.edit"]
        assert image_tool["requires_approval"] is True
        assert runtime._image_backend is not None
        assert runtime._agent is not None
        assert "image.edit" in runtime._agent.tool_registry  # type: ignore[operator]

        surfaces = (
            json.dumps(ready_payload(info)),
            json.dumps(info.tools),
            json.dumps(info.capabilities),
            repr(runtime._image_backend),
            repr(runtime._image_config),
        )
        for surface in surfaces:
            assert secret not in surface
    finally:
        runtime.stop()
