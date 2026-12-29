"""tau: archive-scoped similarity endpoint over runtime storage."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.beta.public import ArchiveCatalog, ArchiveEngine, ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_alphabet.psi.contracts.alpha import Actor, Provenance
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    Kind,
    TextValue,
)
from hellen_harness.alpha.public.archive_type import manifest
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_ROLE,
    make_embedding_artifact,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime.archives import ArchiveCatalogService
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


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


def _list(value: object) -> list[Any]:
    assert isinstance(value, list)
    return value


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
    vector: tuple[float, ...],
    plugin: str = "clip",
    version: str = "1",
    deleted: bool = False,
) -> None:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_embedding_artifact(vector)
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin=plugin, version=version, at=NOW),
    )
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
        artifacts={EMBEDDING_ROLE: reference},
        archive_id=archive_id,
    )
    errors = await storage.upsert(entity)
    assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors


async def test_similarity_ranking_model_isolation_min_score_k_cap_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert "archives.similarity" in info.capabilities
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "archives.similarity" in caps["capabilities"]
        base = info.api_url + "/api/v1/archives"
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="sim-a",
            vector=(1.0, 0.0),
        )
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="sim-b",
            vector=(0.8, 0.6),
        )
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="sim-c",
            vector=(0.0, 1.0),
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
        payload = {"vector": [1.0, 0.0], "model": "clip@1"}
        status, result = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload=payload,
        )
        assert status == 200
        assert result["archive_id"] == "legacy"
        assert result["model"] == "clip@1"
        assert result["k"] == 10
        assert result["count"] == 3
        assert result["items"] == result["hits"]
        hits = result["hits"]
        assert [hit["id"] for hit in hits] == ["sim-a", "sim-b", "sim-c"]
        assert all(set(hit) == {"id", "archive_id", "score"} for hit in hits)
        assert all(hit["archive_id"] == "legacy" for hit in hits)
        assert math.isclose(hits[0]["score"], 1.0, abs_tol=1e-6)
        assert math.isclose(hits[1]["score"], 0.8, abs_tol=1e-6)
        assert math.isclose(hits[2]["score"], 0.0, abs_tol=1e-6)
        serialized = json.dumps(result)
        for forbidden in ("artifacts", "embedding", "content_hash", "vector"):
            assert forbidden not in serialized

        # /similarity alias behaves identically.
        status, alias = _request(
            base + "/legacy/similarity",
            method="POST",
            token=info.token,
            payload=payload,
        )
        assert status == 200
        assert [hit["id"] for hit in alias["hits"]] == ["sim-a", "sim-b", "sim-c"]

        # k truncates; over-cap k is clamped to MAX_SIMILAR_K=100.
        status, top2 = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "k": 2},
        )
        assert status == 200
        assert top2["k"] == 2
        assert top2["count"] == 2
        assert [hit["id"] for hit in top2["hits"]] == ["sim-a", "sim-b"]
        status, top1 = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "k": 1},
        )
        assert status == 200
        assert [hit["id"] for hit in top1["hits"]] == ["sim-a"]
        status, capped = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "k": 1000},
        )
        assert status == 200
        assert capped["k"] == 100
        assert capped["count"] == 3

        # min_score threshold.
        status, high = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "min_score": 0.9},
        )
        assert status == 200
        assert [hit["id"] for hit in high["hits"]] == ["sim-a"]
        status, medium = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "min_score": 0.5},
        )
        assert status == 200
        assert [hit["id"] for hit in medium["hits"]] == ["sim-a", "sim-b"]
        status, all_scores = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={**payload, "min_score": 0.0},
        )
        assert status == 200
        assert [hit["id"] for hit in all_scores["hits"]] == ["sim-a", "sim-b", "sim-c"]

        # Model isolation: other model returns only its own entity.
        status, other = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={"vector": [1.0, 0.0], "model": "other@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in other["hits"]] == ["model-other"]
        assert other["model"] == "other@1"
        status, unknown_model = _request(
            base + "/legacy/similar",
            method="POST",
            token=info.token,
            payload={"vector": [1.0, 0.0], "model": "unknown@1"},
        )
        assert status == 200
        assert unknown_model["hits"] == []
        assert unknown_model["count"] == 0

        # Validation 400: unknown fields, vector, model, k, min_score.
        invalid_payloads: list[dict[str, Any]] = [
            {},
            {"model": "clip@1"},
            {"vector": [], "model": "clip@1"},
            {"vector": "bad", "model": "clip@1"},
            {"vector": [1.0, "x"], "model": "clip@1"},
            {"vector": [True, 0.0], "model": "clip@1"},
            {"vector": [0.0, 0.0], "model": "clip@1"},
            {"vector": [float("nan"), 0.0], "model": "clip@1"},
            {"vector": [float("inf"), 0.0], "model": "clip@1"},
            {"vector": [1.0, 0.0]},
            {"vector": [1.0, 0.0], "model": ""},
            {"vector": [1.0, 0.0], "model": " bad"},
            {"vector": [1.0, 0.0], "model": "clip 1"},
            {"vector": [1.0, 0.0], "model": 123},
            {"vector": [1.0, 0.0], "model": "clip@1", "k": 0},
            {"vector": [1.0, 0.0], "model": "clip@1", "k": -1},
            {"vector": [1.0, 0.0], "model": "clip@1", "k": True},
            {"vector": [1.0, 0.0], "model": "clip@1", "k": "2"},
            {"vector": [1.0, 0.0], "model": "clip@1", "k": 1.5},
            {"vector": [1.0, 0.0], "model": "clip@1", "min_score": "x"},
            {"vector": [1.0, 0.0], "model": "clip@1", "min_score": True},
            {"vector": [1.0, 0.0], "model": "clip@1", "min_score": 1.5},
            {"vector": [1.0, 0.0], "model": "clip@1", "min_score": -1.5},
            {
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "min_score": float("nan"),
            },
            {"vector": [1.0, 0.0], "model": "clip@1", "unknown": 1},
        ]
        for invalid in invalid_payloads:
            status, problem = _request(
                base + "/legacy/similar",
                method="POST",
                token=info.token,
                payload=invalid,
            )
            assert status == 400, invalid
            assert problem["code"] == "bad_request"

        # Reserved catalog and missing archives are 404, no card leak.
        status, card = _request(
            base,
            method="POST",
            token=info.token,
            payload={
                "archive_id": "card-only",
                "title": "Card Only",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        for path in ("/hellen.catalog/similar", "/no-such-archive/similar"):
            status, problem = _request(
                base + path,
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 404, path
            assert problem["code"] == "archive_not_found"
            assert "card-only" not in json.dumps(problem)
        status, card_get = _request(base + "/card-only", token=info.token)
        assert status == 200
    finally:
        runtime.stop()


async def test_similarity_cross_archive_same_id_scope_and_alias(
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
        payload = {"vector": [1.0, 0.0], "model": "clip@1"}
        status, alpha = _request(
            base + "/arc-alpha/similar",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 200
        assert alpha["archive_id"] == "arc-alpha"
        assert [hit["id"] for hit in alpha["hits"]] == ["same-id", "alpha-other"]
        alpha_same = alpha["hits"][0]
        assert alpha_same == {
            "id": "same-id",
            "archive_id": "arc-alpha",
            "score": alpha_same["score"],
        }
        assert math.isclose(alpha_same["score"], 1.0, abs_tol=1e-6)
        assert all(hit["archive_id"] == "arc-alpha" for hit in alpha["hits"])

        status, beta = _request(
            base + "/arc-beta/similar",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 200
        assert beta["archive_id"] == "arc-beta"
        assert [hit["id"] for hit in beta["hits"]] == ["beta-best", "same-id"]
        beta_same = next(hit for hit in beta["hits"] if hit["id"] == "same-id")
        assert beta_same["archive_id"] == "arc-beta"
        assert math.isclose(beta_same["score"], 0.6, abs_tol=1e-6)
        # Same raw id is unambiguous per archive scope.
        assert alpha_same["archive_id"] != beta_same["archive_id"]

        status, alias = _request(
            base + "/arc-alpha/similarity",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 200
        assert [hit["id"] for hit in alias["hits"]] == ["same-id", "alpha-other"]

        # Scope enforcement: archive.read required (write-only/sessions 403).
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                base + "/arc-alpha/similar",
                method="POST",
                token=token,
                payload=payload,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        # Master token works; GET method 405.
        status, master = _request(
            base + "/arc-alpha/similar",
            method="POST",
            token=info.token,
            payload=payload,
        )
        assert status == 200
        status, method_problem = _request(
            base + "/arc-alpha/similar",
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"
    finally:
        runtime.stop()


async def test_similarity_service_memory_storage_seed_and_archive_scope() -> None:
    storage = StorageResolver().make_memory_storage()
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    catalog = ArchiveCatalog(engine)
    await catalog.engine.sync_manifests()
    artifact = make_embedding_artifact((1.0, 0.0))
    assert await storage.put_artifact(artifact) == []
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin="clip", version="1", at=NOW),
    )
    kind = Kind(manifest().canonical_kind("session"))
    for archive_id, entity_id, vector in (
        ("legacy", "mem-legacy", (1.0, 0.0)),
        ("arc-mem", "mem-legacy", (0.0, 1.0)),
    ):
        artifact = make_embedding_artifact(vector)
        assert await storage.put_artifact(artifact) == []
        entity_ref = ArtifactRef(
            content_hash=artifact.content_hash,
            media_type=artifact.media_type,
            size=artifact.size,
            derived_by=Derivation(plugin="clip", version="1", at=NOW),
        )
        entity = Entity(
            id=EntityId(entity_id),
            kind=kind,
            provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
            artifacts={EMBEDDING_ROLE: entity_ref},
            archive_id=archive_id,
        )
        assert await storage.upsert(entity) == []
    service = ArchiveCatalogService(catalog, storage=storage)
    legacy = await service.similar_archive(
        "legacy",
        {"vector": [1.0, 0.0], "model": "clip@1"},
    )
    assert legacy["archive_id"] == "legacy"
    assert legacy["hits"] == [{"id": "mem-legacy", "archive_id": "legacy", "score": 1.0}]
    scoped = await service.similar_archive(
        "arc-mem",
        {"vector": [1.0, 0.0], "model": "clip@1"},
    )
    assert scoped["archive_id"] == "arc-mem"
    assert scoped["count"] == 1
    scoped_hits = _list(scoped["hits"])
    assert _dict(scoped_hits[0])["id"] == "mem-legacy"
    assert _dict(scoped_hits[0])["archive_id"] == "arc-mem"
    assert _dict(scoped_hits[0])["score"] == 0.0
    assert reference.media_type
