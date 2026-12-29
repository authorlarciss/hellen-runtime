"""tau: runtime artifact garbage collection endpoint."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Entity,
    EntityId,
    TextValue,
    make_artifact,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_WRITE,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_TOOL_AUDIT_LOG",
        "HELLEN_TOOL_MAX_RESULT_TOKENS",
        "HELLEN_SHELL_MODE",
        "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
        "HELLEN_SHELL_RLIMITS",
    ):
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, Any] | None = None,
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


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    for entity in await runtime.session_engine.list(include_deleted=True):
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _put_artifact(runtime: Runtime, data: bytes) -> ArtifactRef:
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_artifact(data, "application/octet-stream")
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    return ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
    )


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    artifacts: dict[str, ArtifactRef],
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/gc/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts=artifacts,
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors
    return entity


async def _artifact_exists(runtime: Runtime, content_hash: str) -> bool:
    storage: Any = runtime.archive_storage
    assert storage is not None
    return await storage.get_artifact(content_hash) is not None


async def test_artifact_gc_dry_run_delete_min_age_scope_invalid_and_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "artifact-gc-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    settings_writer = "settings-writer"
    archive_writer = "archive-writer"
    archive_reader = "archive-reader"
    sessions_reader = "sessions-reader"
    client_tokens = {
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        archive_writer: ClientToken(
            "aw",
            "user:aw",
            frozenset({SCOPE_ARCHIVE_WRITE}),
        ),
        archive_reader: ClientToken(
            "ar",
            "user:ar",
            frozenset({SCOPE_ARCHIVE_READ}),
        ),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        gc_url = info.api_url + "/api/v1/artifacts/gc"
        alias_url = info.api_url + "/api/v1/archive/artifacts/gc"
        secret_artifact = b"artifact-secret-bytes-do-not-leak"
        ref_live = await _put_artifact(runtime, secret_artifact + b"-live")
        ref_tomb = await _put_artifact(runtime, secret_artifact + b"-tomb")
        ref_multi = await _put_artifact(runtime, secret_artifact + b"-multi")
        ref_unref = await _put_artifact(runtime, secret_artifact + b"-unref")
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="live",
            artifacts={"doc": ref_live},
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="tomb",
            artifacts={"doc": ref_tomb},
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="multi",
            artifacts={"doc": ref_multi},
        )
        all_hashes = {
            ref_live.content_hash,
            ref_tomb.content_hash,
            ref_multi.content_hash,
            ref_unref.content_hash,
        }

        # Scope: settings.write required.
        for token in (archive_writer, archive_reader, sessions_reader):
            status, forbidden = _request(
                gc_url,
                method="POST",
                token=token,
                payload={},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        assert await _artifact_exists(runtime, ref_unref.content_hash)

        # Default dry_run=true: no deletion; safe counts and hashes only.
        status, dry = _request(
            gc_url,
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert dry["dry_run"] is True
        assert dry["scanned"] == 4
        assert dry["referenced"] == 3
        assert dry["unreferenced"] == 1
        assert dry["deleted"] == 0
        assert dry["kept"] == 4
        assert dry["failed"] == 0
        assert dry["entities_scanned"] >= 3
        assert dry["missing"] == 0
        assert dry["missing_references"] == 0
        assert dry["age_unavailable"] is False
        assert dry["deleted_hashes"] == []
        assert set(dry["kept_hashes"]) == all_hashes
        serialized = json.dumps(dry)
        assert secret not in serialized
        assert "artifact-secret-bytes" not in serialized
        assert await _artifact_exists(runtime, ref_unref.content_hash)
        # Alias path works identically.
        status, alias_dry = _request(
            alias_url,
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert alias_dry["scanned"] == 4
        assert alias_dry["deleted"] == 0
        assert await _artifact_exists(runtime, ref_unref.content_hash)

        # Explicit dry_run=false deletes only unreferenced artifact.
        status, deleted = _request(
            gc_url,
            method="POST",
            token=settings_writer,
            payload={"dry_run": False},
        )
        assert status == 200
        assert deleted["dry_run"] is False
        assert deleted["scanned"] == 4
        assert deleted["referenced"] == 3
        assert deleted["unreferenced"] == 1
        assert deleted["deleted"] == 1
        assert deleted["kept"] == 3
        assert deleted["failed"] == 0
        assert deleted["deleted_hashes"] == [ref_unref.content_hash]
        assert ref_unref.content_hash not in deleted["kept_hashes"]
        assert not await _artifact_exists(runtime, ref_unref.content_hash)
        assert await _artifact_exists(runtime, ref_live.content_hash)
        assert await _artifact_exists(runtime, ref_tomb.content_hash)
        assert await _artifact_exists(runtime, ref_multi.content_hash)
        storage: Any = runtime.archive_storage
        assert storage is not None
        tomb = next(
            item
            for item in await storage.list_entities(
                include_deleted=True,
                archive_id="legacy",
            )
            if str(item.id) == "tomb"
        )
        assert tomb.deleted_at is not None
        assert tomb.artifacts["doc"].content_hash == ref_tomb.content_hash
        status, again = _request(
            gc_url,
            method="POST",
            token=settings_writer,
            payload={"dry_run": False},
        )
        assert status == 200
        assert again["scanned"] == 3
        assert again["referenced"] == 3
        assert again["unreferenced"] == 0
        assert again["deleted"] == 0
        assert again["kept"] == 3

        # Query dry_run variants.
        ref_query = await _put_artifact(runtime, b"query-unref")
        status, query_deleted = _request(
            gc_url + "?dry_run=false",
            method="POST",
            token=settings_writer,
        )
        assert status == 200
        assert query_deleted["dry_run"] is False
        assert query_deleted["deleted"] == 1
        assert query_deleted["deleted_hashes"] == [ref_query.content_hash]
        assert not await _artifact_exists(runtime, ref_query.content_hash)

        # min_age is conservative: age_unavailable=true, no deletion.
        ref_age = await _put_artifact(runtime, b"age-unref")
        status, age_report = _request(
            gc_url,
            method="POST",
            token=settings_writer,
            payload={"dry_run": False, "min_age": 3600},
        )
        assert status == 200
        assert age_report["dry_run"] is False
        assert age_report["age_unavailable"] is True
        assert age_report["unreferenced"] == 1
        assert age_report["deleted"] == 0
        assert age_report["kept"] == 4
        assert ref_age.content_hash in age_report["kept_hashes"]
        assert await _artifact_exists(runtime, ref_age.content_hash)
        status, age_query = _request(
            gc_url + "?dry_run=false&min_age=0",
            method="POST",
            token=settings_writer,
        )
        assert status == 200
        assert age_query["age_unavailable"] is True
        assert age_query["deleted"] == 0
        assert await _artifact_exists(runtime, ref_age.content_hash)

        # Invalid payload/min_age/query -> 400.
        for payload in (
            {"unknown": 1},
            {"dry_run": "false"},
            {"dry_run": 0},
            {"dry_run": True, "min_age": -1},
            {"dry_run": True, "min_age": True},
            {"dry_run": True, "min_age": "60"},
            {"dry_run": True, "min_age": float("nan")},
            {"dry_run": True, "min_age": float("inf")},
        ):
            status, problem = _request(
                gc_url,
                method="POST",
                token=settings_writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        for query_string in (
            "?dry_run=maybe",
            "?min_age=bad",
            "?min_age=-1",
        ):
            status, problem = _request(
                gc_url + query_string,
                method="POST",
                token=settings_writer,
            )
            assert status == 400, query_string
            assert problem["code"] == "bad_request"
        for body, query_string in (
            ({"dry_run": False}, "?dry_run=true"),
            ({"min_age": 1}, "?min_age=2"),
        ):
            status, problem = _request(
                gc_url + query_string,
                method="POST",
                token=settings_writer,
                payload=body,
            )
            assert status == 400, (body, query_string)
            assert problem["code"] == "bad_request"

        # Wrong methods -> 405.
        for method in ("GET", "PUT", "PATCH", "DELETE"):
            for token in (settings_writer, info.token):
                status, problem = _request(
                    gc_url,
                    method=method,
                    token=token,
                    payload={},
                )
                assert status == 405, (method, token, problem)
                assert problem["code"] == "method_not_allowed"

        # Storage unavailable -> 503.
        api = runtime._api
        assert api is not None
        saved_storage = api._archive_storage
        api._archive_storage = None
        try:
            status, unavailable = _request(
                gc_url,
                method="POST",
                token=settings_writer,
                payload={},
            )
            assert status == 503
            assert unavailable["code"] == "archives_unavailable"
        finally:
            api._archive_storage = saved_storage

        # Reopen persistence: delete another unref artifact after reopen.
        ref_reopen = await _put_artifact(runtime, b"reopen-unref")
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        gc_url = reopened_info.api_url + "/api/v1/artifacts/gc"
        assert not await _artifact_exists(reopened, ref_unref.content_hash)
        assert await _artifact_exists(reopened, ref_live.content_hash)
        assert await _artifact_exists(reopened, ref_tomb.content_hash)
        assert await _artifact_exists(reopened, ref_multi.content_hash)
        assert await _artifact_exists(reopened, ref_age.content_hash)
        assert await _artifact_exists(reopened, ref_reopen.content_hash)
        status, reopen_deleted = _request(
            gc_url,
            method="POST",
            token=settings_writer,
            payload={"dry_run": False},
        )
        assert status == 200
        assert reopen_deleted["deleted"] == 2
        assert set(reopen_deleted["deleted_hashes"]) == {
            ref_reopen.content_hash,
            ref_age.content_hash,
        }
        assert not await _artifact_exists(reopened, ref_reopen.content_hash)
        assert not await _artifact_exists(reopened, ref_age.content_hash)
        assert await _artifact_exists(reopened, ref_live.content_hash)
    finally:
        reopened.stop()
