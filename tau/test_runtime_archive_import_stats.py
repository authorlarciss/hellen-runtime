"""tau: import-created catalog card derived stats (active count/unique artifacts)."""

from __future__ import annotations

import json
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


async def _artifact_ref(runtime: Runtime, data: bytes) -> ArtifactRef:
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


async def _missing_artifact_ref(runtime: Runtime, data: bytes) -> ArtifactRef:
    from dataclasses import replace as dc_replace

    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_artifact(data, "application/octet-stream")
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
    )
    errors = await storage.adopt_artifact(reference)
    assert not errors, errors
    return dc_replace(reference)


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    artifacts: dict[str, ArtifactRef] | None = None,
    deleted: bool = False,
) -> None:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/import-stats/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts=artifacts or {},
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    if deleted:
        from dataclasses import replace

        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors


async def test_import_card_stats_active_unique_artifacts_refresh_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        # Source card metadata to ensure metadata copy still works with stats.
        status, _ = _request(
            base,
            method="POST",
            token=info.token,
            payload={
                "archive_id": "arc-src",
                "title": "Stats Source",
                "description": "Source stats desc",
                "primary_type_id": "hellen.session",
                "type_version": "1.2.3",
                "owner": "alice",
                "tags": ["stats"],
                "favorite": True,
                "icon": "folder",
                "color": "#112233",
                "created_at": "2020-01-01T00:00:00Z",
                "updated_at": "2020-01-01T00:00:00Z",
            },
        )
        assert status == 201
        ref_a = await _artifact_ref(runtime, b"A" * 5)
        ref_b = await _artifact_ref(runtime, b"B" * 7)
        ref_c = await _artifact_ref(runtime, b"C" * 11)
        ref_d = await _artifact_ref(runtime, b"D" * 13)
        missing = await _missing_artifact_ref(runtime, b"M" * 99)
        await _seed_entity(
            runtime,
            archive_id="arc-src",
            entity_id="e1",
            artifacts={"a": ref_a, "b": ref_b},
        )
        await _seed_entity(
            runtime,
            archive_id="arc-src",
            entity_id="e2",
            artifacts={"a-copy": ref_a, "c": ref_c, "missing": missing},
        )
        await _seed_entity(
            runtime,
            archive_id="arc-src",
            entity_id="e-deleted",
            artifacts={"d": ref_d},
            deleted=True,
        )
        status, exported = _request(base + "/arc-src/export", token=info.token)
        assert status == 200
        status, imported = _request(
            base + "/import",
            method="POST",
            token=info.token,
            payload={"bundle": exported, "target_archive_id": "arc-import-stats"},
        )
        assert status == 201
        card = imported["card"]
        assert card["archive_id"] == "arc-import-stats"
        assert card["title"] == "Stats Source"
        assert card["description"] == "Source stats desc"
        assert card["owner"] == "alice"
        assert card["favorite"] is True
        assert card["status"] == "active"
        # 2 active imported entities, unique artifacts A(5)+B(7)+C(11), missing skipped.
        assert card["object_count"] == 2
        assert card["storage_bytes"] == 23

        status, fetched = _request(
            base + "/arc-import-stats",
            token=info.token,
        )
        assert status == 200
        assert fetched["object_count"] == 2
        assert fetched["storage_bytes"] == 23
        # Derived stats equal refresh semantics.
        status, refreshed = _request(
            base + "/arc-import-stats/stats/refresh",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert refreshed["object_count"] == 2
        assert refreshed["storage_bytes"] == 23
        status, card_after_refresh = _request(
            base + "/arc-import-stats",
            token=info.token,
        )
        assert status == 200
        assert card_after_refresh["object_count"] == 2
        assert card_after_refresh["storage_bytes"] == 23
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, fetched = _request(
            reopened_info.api_url + "/api/v1/archives/arc-import-stats",
            token=reopened_info.token,
        )
        assert status == 200
        assert fetched["object_count"] == 2
        assert fetched["storage_bytes"] == 23
        assert fetched["title"] == "Stats Source"
    finally:
        reopened.stop()
