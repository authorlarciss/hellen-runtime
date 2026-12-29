"""tau: archive similarity by entity_id embedding artifact."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    TextValue,
    make_artifact,
)
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    make_embedding_artifact,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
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
    entities = await runtime.session_engine.list(include_deleted=True)
    for entity in entities:
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _seed_embedding(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    vector: tuple[float, ...] | None = None,
    role: str = EMBEDDING_ROLE,
    plugin: str = "clip",
    version: str = "1",
    deleted: bool = False,
    extra_artifacts: dict[str, ArtifactRef] | None = None,
    derivation_missing: bool = False,
    raw_bytes: bytes | None = None,
    adopt_missing: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    if raw_bytes is not None:
        artifact = make_artifact(raw_bytes, EMBEDDING_MEDIA_TYPE)
    elif vector is not None:
        artifact = make_embedding_artifact(vector)
    else:
        raise AssertionError("vector or raw_bytes required")
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=None
        if derivation_missing
        else Derivation(plugin=plugin, version=version, at=NOW),
    )
    if adopt_missing:
        errors = await storage.adopt_artifact(reference)
        assert not errors, errors
    else:
        errors = await storage.put_artifact(artifact)
        assert not errors, errors
    artifacts: dict[str, ArtifactRef] = {}
    if extra_artifacts:
        artifacts.update(extra_artifacts)
    artifacts[role] = reference
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/{entity_id}"),)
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
    errors = await storage.upsert(entity)
    assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors
    return entity


async def _seed_plain_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    return entity


async def test_similar_by_entity_parity_exclude_source_roles_and_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        for entity_id, vector in (
            ("sim-a", (1.0, 0.0)),
            ("sim-b", (0.8, 0.6)),
            ("sim-c", (0.0, 1.0)),
        ):
            await _seed_embedding(
                runtime,
                archive_id="legacy",
                entity_id=entity_id,
                vector=vector,
            )
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="model-other",
            vector=(1.0, 0.0),
            plugin="other",
            version="1",
        )
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="sim-deleted",
            vector=(1.0, 0.0),
            deleted=True,
        )
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="role-chunk",
            vector=(0.8, 0.6),
            role="embedding:chunk",
        )
        # Exact embedding role wins over embedding:* when both exist.
        other_ref = await _embedding_ref(runtime, (1.0, 0.0), "clip", "1")
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="role-both",
            vector=(0.0, 1.0),
            extra_artifacts={"embedding:secondary": other_ref},
        )
        await _seed_plain_entity(runtime, archive_id="legacy", entity_id="plain")

        # Permission: archive.read required; write-only/sessions forbidden.
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                base + "/legacy/similar",
                method="POST",
                token=token,
                payload={"entity_id": "sim-a"},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"

        # Parity: vector query equals entity query with exclude_source=false.
        vector_result = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert vector_result[0] == 200
        vector_body = vector_result[1]
        entity_all = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "exclude_source": False},
        )
        assert entity_all[0] == 200
        entity_all_body = entity_all[1]
        assert entity_all_body == vector_body
        assert entity_all_body["model"] == "clip@1"
        assert [hit["id"] for hit in entity_all_body["hits"]] == [
            "role-both",
            "sim-a",
            "role-chunk",
            "sim-b",
            "sim-c",
        ]
        assert all(set(hit) == {"id", "archive_id", "score"} for hit in entity_all_body["hits"])
        serialized = json.dumps(entity_all_body)
        for forbidden_key in ("artifacts", "embedding", "content_hash", "vector", "derived_by"):
            assert forbidden_key not in serialized

        # Default exclude_source=true omits the source entity itself.
        entity_default = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a"},
        )
        assert entity_default[0] == 200
        default_body = entity_default[1]
        assert default_body["model"] == "clip@1"
        assert "sim-a" not in [hit["id"] for hit in default_body["hits"]]
        assert [hit["id"] for hit in default_body["hits"]] == [
            "role-both",
            "role-chunk",
            "sim-b",
            "sim-c",
        ]
        assert default_body["count"] == 4
        assert math.isclose(default_body["hits"][0]["score"], 1.0, abs_tol=1e-6)
        # Alias behaves identically.
        status, alias = _request(
            base + "/legacy/similarity",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a"},
        )
        assert status == 200
        assert alias == default_body

        # k works with exclusion (fetch k+1 then drop source/truncate).
        status, top1 = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "k": 1},
        )
        assert status == 200
        assert top1["k"] == 1
        assert top1["count"] == 1
        assert [hit["id"] for hit in top1["hits"]] == ["role-both"]
        status, top2_default = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "k": 2},
        )
        assert status == 200
        assert [hit["id"] for hit in top2_default["hits"]] == ["role-both", "role-chunk"]
        status, top2_all = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={
                "entity_id": "sim-a",
                "k": 2,
                "exclude_source": False,
            },
        )
        assert status == 200
        assert [hit["id"] for hit in top2_all["hits"]] == ["role-both", "sim-a"]
        status, threshold = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "min_score": 0.9},
        )
        assert status == 200
        assert [hit["id"] for hit in threshold["hits"]] == ["role-both"]

        # Explicit matching model accepted; mismatch -> 409.
        status, matching = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "model": "clip@1"},
        )
        assert status == 200
        assert matching["model"] == "clip@1"
        status, mismatch = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "model": "other@1"},
        )
        assert status == 409
        assert mismatch["code"] == "model_mismatch"
        assert "does not match" in mismatch["message"]

        # embedding:* source role accepted when exact embedding absent.
        status, chunk = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "role-chunk"},
        )
        assert status == 200
        assert chunk["model"] == "clip@1"
        assert chunk["hits"][0]["id"] == "sim-b"
        assert math.isclose(chunk["hits"][0]["score"], 1.0, abs_tol=1e-6)
        # Exact embedding role preferred over embedding:secondary for source.
        status, both = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "role-both"},
        )
        assert status == 200
        assert both["hits"][0]["id"] == "sim-c"
        assert math.isclose(both["hits"][0]["score"], 1.0, abs_tol=1e-6)

        # Entity missing/deleted/foreign/no embedding/derivation/model missing -> 404/409.
        for entity_id in ("no-such-entity", "sim-deleted"):
            status, problem = _request(
                base + "/legacy/similar",
                method="POST",
                token=reader,
                payload={"entity_id": entity_id},
            )
            assert status == 404, entity_id
            assert problem["code"] == "entity_not_found"
        status, no_embedding = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "plain"},
        )
        assert status == 409
        assert no_embedding["code"] == "embedding_missing"
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="no-derivation",
            vector=(1.0, 0.0),
            derivation_missing=True,
        )
        status, no_derivation = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "no-derivation"},
        )
        assert status == 409
        assert no_derivation["code"] == "embedding_model_missing"
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="missing-artifact",
            vector=(0.3, 0.4),
            adopt_missing=True,
        )
        status, missing_artifact = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "missing-artifact"},
        )
        assert status == 409
        assert missing_artifact["code"] == "embedding_missing"

        # Binary/nonfinite embedding decode -> 400.
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="binary-embedding",
            raw_bytes=b"bad",
        )
        status, binary = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "binary-embedding"},
        )
        assert status == 400
        assert binary["code"] == "invalid_embedding"
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="nonfinite-embedding",
            raw_bytes=struct.pack("<2f", float("nan"), 1.0),
        )
        status, nonfinite = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "nonfinite-embedding"},
        )
        assert status == 400
        assert nonfinite["code"] == "invalid_embedding"

        # Dimension mismatch against stored candidate -> 400.
        await _seed_embedding(
            runtime,
            archive_id="dim-arc",
            entity_id="dim-source",
            vector=(1.0, 0.0),
        )
        await _seed_embedding(
            runtime,
            archive_id="dim-arc",
            entity_id="dim-other",
            vector=(1.0, 0.0, 0.0),
        )
        status, dim_problem = _request(
            base + "/dim-arc/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "dim-source"},
        )
        assert status == 400
        assert "dimensions differ" in dim_problem["message"]

        # Cross-archive same raw id resolves in requested archive only.
        await _seed_embedding(
            runtime,
            archive_id="arc-alpha",
            entity_id="same-id",
            vector=(1.0, 0.0),
        )
        await _seed_embedding(
            runtime,
            archive_id="arc-alpha",
            entity_id="alpha-other",
            vector=(0.0, 1.0),
        )
        await _seed_embedding(
            runtime,
            archive_id="arc-beta",
            entity_id="same-id",
            vector=(0.6, 0.8),
        )
        await _seed_embedding(
            runtime,
            archive_id="arc-beta",
            entity_id="beta-best",
            vector=(1.0, 0.0),
        )
        await _seed_embedding(
            runtime,
            archive_id="arc-alpha",
            entity_id="only-alpha",
            vector=(1.0, 0.0),
        )
        status, alpha = _request(
            base + "/arc-alpha/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "same-id"},
        )
        assert status == 200
        assert alpha["archive_id"] == "arc-alpha"
        assert [hit["id"] for hit in alpha["hits"]] == ["only-alpha", "alpha-other"]
        assert all(hit["archive_id"] == "arc-alpha" for hit in alpha["hits"])
        status, beta = _request(
            base + "/arc-beta/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "same-id"},
        )
        assert status == 200
        assert beta["archive_id"] == "arc-beta"
        assert [hit["id"] for hit in beta["hits"]] == ["beta-best"]
        status, foreign = _request(
            base + "/arc-beta/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "only-alpha"},
        )
        assert status == 404
        assert foreign["code"] == "entity_not_found"

        # Missing/reserved archive -> 404.
        for path in ("/no-such-archive/similar", "/hellen.catalog/similar"):
            status, problem = _request(
                base + path,
                method="POST",
                token=reader,
                payload={"entity_id": "sim-a"},
            )
            assert status == 404, path
            assert problem["code"] == "archive_not_found"

        # Invalid payloads -> 400.
        invalid_payloads: list[dict[str, Any]] = [
            {"vector": [1.0, 0.0], "entity_id": "sim-a"},
            {"entity_id": ""},
            {"entity_id": " sim-a"},
            {"entity_id": "sim a"},
            {"entity_id": 123},
            {"entity_id": "sim-a", "exclude_source": "true"},
            {"entity_id": "sim-a", "exclude_source": 1},
            {"entity_id": "sim-a", "model": 123},
            {"entity_id": "sim-a", "model": "bad model"},
            {"entity_id": "sim-a", "k": 0},
            {"entity_id": "sim-a", "k": True},
            {"entity_id": "sim-a", "min_score": 2},
            {"entity_id": "sim-a", "unknown": 1},
            {"vector": [1.0, 0.0], "model": "clip@1", "exclude_source": False},
            {"entity_id": "x" * 513},
        ]
        for invalid in invalid_payloads:
            status, problem = _request(
                base + "/legacy/similar",
                method="POST",
                token=reader,
                payload=invalid,
            )
            assert status == 400, invalid
            assert problem["code"] == "bad_request"
    finally:
        runtime.stop()


async def _embedding_ref(
    runtime: Runtime,
    vector: tuple[float, ...],
    plugin: str,
    version: str,
) -> ArtifactRef:
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_embedding_artifact(vector)
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    return ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin=plugin, version=version, at=NOW),
    )
