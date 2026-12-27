"""tau: runtime blob stats/GC API, scopes, validation and reopen."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import (
    SCOPE_BLOBS_ADMIN,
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
    payload: object | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    if raw_body is not None:
        data = raw_body
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
    else:
        data = None
    headers: dict[str, str] = {"X-Hellen-Api": "1"}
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
    payload: object | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    status, _headers, raw = _request_raw(
        url,
        method=method,
        token=token,
        payload=payload,
        raw_body=raw_body,
    )
    body = json.loads(raw.decode("utf-8")) if raw else {}
    return status, body


def _upload(info: RuntimeInfo, data: bytes, token: str | None = None) -> str:
    status, body = _request_json(
        info.api_url + "/api/v1/blobs",
        method="POST",
        token=token or info.token,
        payload={
            "media_type": "application/octet-stream",
            "data_base64": base64.b64encode(data).decode("ascii"),
        },
    )
    assert status == 201
    sha = str(body["sha256"])
    assert sha == hashlib.sha256(data).hexdigest()
    return sha


async def test_blob_stats_and_gc_memory_dry_run_real_protected(
    tmp_path: Path,
) -> None:
    store = MemoryBlobStore(
        max_blob_size=64,
        max_total_size=512,
        max_blobs=10,
    )
    runtime = Runtime(tmp_path / "memory", blob_store=store)
    info = await runtime.start()
    try:
        data_a = b"aaa"
        data_b = b"bbbb"
        data_c = b"ccccc"
        sha_a = _upload(info, data_a)
        sha_b = _upload(info, data_b)
        sha_c = _upload(info, data_c)

        status, stats = _request_json(
            info.api_url + "/api/v1/blobs/stats",
            token=info.token,
        )
        assert status == 200
        assert stats == {
            "count": 3,
            "total_bytes": 12,
            "limits": {
                "max_blob_size": 64,
                "max_total_size": 512,
                "max_blobs": 10,
            },
        }

        # dry_run defaults to true; protected hash is skipped, nothing deleted.
        status, dry = _request_json(
            info.api_url + "/api/v1/blobs/gc",
            method="POST",
            token=info.token,
            payload={"protected_hashes": [sha_a]},
        )
        assert status == 200
        assert dry == {
            "scanned": 3,
            "deleted": 0,
            "skipped": 1,
            "bytes_freed": 0,
            "dry_run": True,
            "candidates": 2,
        }
        for sha in (sha_a, sha_b, sha_c):
            status, _ = _request_json(info.api_url + f"/api/v1/blobs/{sha}/meta", token=info.token)
            assert status == 200

        # Empty body also defaults to dry-run.
        status, dry_empty = _request_json(
            info.api_url + "/api/v1/blobs/gc",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert dry_empty["dry_run"] is True
        assert dry_empty["deleted"] == 0
        assert dry_empty["candidates"] == 3
        assert dry_empty["skipped"] == 0

        # Real deletion requires explicit dry_run=false and preserves protected.
        status, real = _request_json(
            info.api_url + "/api/v1/blobs/gc",
            method="POST",
            token=info.token,
            payload={"protected_hashes": [sha_a], "dry_run": False},
        )
        assert status == 200
        assert real == {
            "scanned": 3,
            "deleted": 2,
            "skipped": 1,
            "bytes_freed": len(data_b) + len(data_c),
            "dry_run": False,
            "candidates": 2,
        }
        status, _ = _request_json(info.api_url + f"/api/v1/blobs/{sha_a}/meta", token=info.token)
        assert status == 200
        for deleted in (sha_b, sha_c):
            status, missing = _request_json(
                info.api_url + f"/api/v1/blobs/{deleted}",
                token=info.token,
            )
            assert status == 404
            assert missing["code"] == "not_found"
        status, stats = _request_json(
            info.api_url + "/api/v1/blobs/stats",
            token=info.token,
        )
        assert status == 200
        assert stats["count"] == 1
        assert stats["total_bytes"] == len(data_a)
    finally:
        runtime.stop()


async def test_blob_file_store_stats_gc_reopen_metadata_and_capabilities(
    tmp_path: Path,
) -> None:
    runtime = Runtime(tmp_path, blob_max_bytes=64)
    info = await runtime.start()
    try:
        assert "blobs.stats" in info.capabilities
        assert "blobs.gc" in info.capabilities
        assert info.blobs["enabled"] is True
        assert info.blobs["gc_default_dry_run"] is True
        assert info.blobs["gc_requires_scope"] == SCOPE_BLOBS_WRITE
        assert json.dumps(info.blobs).find("secret") == -1
        ready = ready_payload(info)
        assert ready["blobs"] == info.blobs
        status, capabilities = _request_json(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert capabilities["blobs"] == info.blobs
        assert capabilities["config"]["blobs"] == info.blobs
        capability_list = capabilities["capabilities"]
        assert isinstance(capability_list, list)
        assert "blobs.stats" in capability_list
        assert "blobs.gc" in capability_list

        data_a = b"file-a"
        data_b = b"file-bb"
        sha_a = _upload(info, data_a)
        sha_b = _upload(info, data_b)
        status, stats = _request_json(
            info.api_url + "/api/v1/blobs/stats",
            token=info.token,
        )
        assert status == 200
        assert stats["count"] == 2
        assert stats["total_bytes"] == len(data_a) + len(data_b)
        assert stats["limits"] == {
            "max_blob_size": 64,
            "max_total_size": None,
            "max_blobs": None,
        }

        status, dry = _request_json(
            info.api_url + "/api/v1/blobs/gc",
            method="POST",
            token=info.token,
            payload={"protected_hashes": [sha_a]},
        )
        assert status == 200
        assert dry["dry_run"] is True
        assert dry["candidates"] == 1
        status, meta = _request_json(
            info.api_url + f"/api/v1/blobs/{sha_b}/meta",
            token=info.token,
        )
        assert status == 200
        assert meta["size"] == len(data_b)
        status, real = _request_json(
            info.api_url + "/api/v1/blobs/gc",
            method="POST",
            token=info.token,
            payload={"protected_hashes": [sha_a], "dry_run": False},
        )
        assert status == 200
        assert real["deleted"] == 1
        assert real["bytes_freed"] == len(data_b)
    finally:
        runtime.stop()

    reopened = Runtime(tmp_path, blob_max_bytes=64)
    reopened_info = await reopened.start()
    try:
        status, stats = _request_json(
            reopened_info.api_url + "/api/v1/blobs/stats",
            token=reopened_info.token,
        )
        assert status == 200
        assert stats["count"] == 1
        assert stats["total_bytes"] == len(data_a)
        status, _headers, raw = _request_raw(
            reopened_info.api_url + f"/api/v1/blobs/{sha_a}",
            token=reopened_info.token,
        )
        assert status == 200
        assert raw == data_a
        status, missing = _request_json(
            reopened_info.api_url + f"/api/v1/blobs/{sha_b}/meta",
            token=reopened_info.token,
        )
        assert status == 404
        assert missing["code"] == "not_found"
    finally:
        reopened.stop()


async def test_blob_gc_auth_scopes_and_validation(tmp_path: Path) -> None:
    reader = "blob-reader"
    writer = "blob-writer"
    admin = "blob-admin"
    sessions = "sessions-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            reader: ClientToken("br", "user:br", frozenset({SCOPE_BLOBS_READ})),
            writer: ClientToken("bw", "user:bw", frozenset({SCOPE_BLOBS_WRITE})),
            admin: ClientToken("ba", "user:ba", frozenset({SCOPE_BLOBS_ADMIN})),
            sessions: ClientToken("sr", "user:sr", frozenset({SCOPE_SESSIONS_READ})),
        },
    )
    info = await runtime.start()
    try:
        sha_a = _upload(info, b"alpha")
        _upload(info, b"beta")
        stats_url = info.api_url + "/api/v1/blobs/stats"
        gc_url = info.api_url + "/api/v1/blobs/gc"

        status, stats = _request_json(stats_url, token=reader)
        assert status == 200
        assert stats["count"] == 2

        # Reader cannot trigger GC (even dry-run) or real deletion.
        for payload in (
            {"dry_run": True},
            {"dry_run": False},
            {"protected_hashes": [sha_a], "dry_run": False},
        ):
            status, forbidden = _request_json(
                gc_url,
                method="POST",
                token=reader,
                payload=payload,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        status, stats = _request_json(stats_url, token=reader)
        assert status == 200
        assert stats["count"] == 2

        # Writer has GC scope but no read scope for stats.
        status, forbidden = _request_json(stats_url, token=writer)
        assert status == 403
        assert forbidden["code"] == "forbidden"

        # Admin scope works for stats and GC.
        status, stats = _request_json(stats_url, token=admin)
        assert status == 200
        status, dry = _request_json(
            gc_url,
            method="POST",
            token=admin,
            payload={"protected_hashes": [sha_a], "dry_run": True},
        )
        assert status == 200
        assert dry["dry_run"] is True
        assert dry["candidates"] == 1

        # Sessions-only token and bad token denied.
        status, forbidden = _request_json(stats_url, token=sessions)
        assert status == 403
        status, unauthorized = _request_json(stats_url, token="wrong")
        assert status == 401
        assert unauthorized["code"] == "unauthorized"

        # Wrong methods.
        status, method_error = _request_json(gc_url, token=writer)
        assert status == 405
        assert method_error["code"] == "method_not_allowed"
        status, method_error = _request_json(
            stats_url,
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 405
        assert method_error["code"] == "method_not_allowed"

        # Writer can do explicit real GC with protected hash.
        status, real = _request_json(
            gc_url,
            method="POST",
            token=writer,
            payload={"protected_hashes": [sha_a], "dry_run": False},
        )
        assert status == 200
        assert real["deleted"] == 1
        status, stats = _request_json(stats_url, token=reader)
        assert status == 200
        assert stats["count"] == 1

        # Validation: invalid body/hash/dry_run never deletes.
        invalid_bodies: list[object] = [
            {"protected_hashes": "not-a-list"},
            {"protected_hashes": [123]},
            {"protected_hashes": ["not-a-sha"]},
            {"protected_hashes": [sha_a.upper()]},
            {"protected_hashes": [sha_a, "bad"]},
            {"dry_run": "false"},
            {"dry_run": 0},
            {"dry_run": None},
            {"protected_hashes": [sha_a], "extra": 1},
        ]
        for invalid_payload in invalid_bodies:
            status, problem = _request_json(
                gc_url,
                method="POST",
                token=info.token,
                payload=invalid_payload,
            )
            assert status == 400, invalid_payload
            assert problem["code"] == "bad_request"
        for raw_body in (b"[]", b"null", b"not-json"):
            status, problem = _request_json(
                gc_url,
                method="POST",
                token=info.token,
                raw_body=raw_body,
            )
            assert status == 400
            assert problem["code"] == "bad_request"
        status, stats = _request_json(stats_url, token=reader)
        assert status == 200
        assert stats["count"] == 1
    finally:
        runtime.stop()
