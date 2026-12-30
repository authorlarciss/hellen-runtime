"""tau: hybrid FTS+vector archive search endpoint."""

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
    Derivation,
    Entity,
    EntityId,
    TextValue,
)
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_ROLE,
    make_embedding_artifact,
)

from hellen_runtime.archives import MAX_HYBRID_LIMIT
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
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_TEXT_INDEX_PATH",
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
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    for entity in await runtime.session_engine.list(include_deleted=True):
        if str(entity.kind) == "hellen.session.session":
            return entity
    raise AssertionError("no session template entity")


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    title: str,
    vector: tuple[float, ...] | None = None,
) -> None:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "hellen.session.session_title":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/hybrid/{entity_id}"),)
        else:
            facets[axis] = values
    facets["hellen.session.session_title"] = (TextValue(value=title),)
    artifacts: dict[str, ArtifactRef] = {}
    if vector is not None:
        artifact = make_embedding_artifact(vector)
        errors = await storage.put_artifact(artifact)
        assert not errors, errors
        artifacts[EMBEDDING_ROLE] = ArtifactRef(
            content_hash=artifact.content_hash,
            media_type=artifact.media_type,
            size=artifact.size,
            derived_by=Derivation(plugin="clip", version="1", at=NOW),
        )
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


def _hit_map(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in body["hits"]}


async def test_hybrid_search_rrf_weights_entity_vector_modes_stale_and_scoping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "hybrid-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "reader"
    reader_a = "reader-a"
    writer = "writer"
    sessions_reader = "sessions-reader"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        reader_a: ClientToken(
            "ra",
            "user:ra",
            frozenset({SCOPE_ARCHIVE_READ}),
            archive_ids=frozenset({"arc-a"}),
        ),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    text_path = tmp_path / "indices" / "text.sqlite"
    vector_path = tmp_path / "indices" / "vectors.sqlite"

    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        for archive_id, entity_id, title, vector in (
            ("legacy", "both", "shared hybrid both", (1.0, 0.0)),
            ("legacy", "vec-only", "unrelated vector", (0.8, 0.6)),
            ("legacy", "text-only", "shared hybrid text", None),
            ("legacy", "other-embed", "unrelated other", (0.0, 1.0)),
            ("legacy", "stale-tomb", "shared hybrid stale", (0.99, 0.01)),
            ("legacy", "missing-doc", "shared hybrid missing", (0.98, 0.02)),
            ("arc-a", "arc-both", "shared hybrid arc", (1.0, 0.0)),
        ):
            await _seed_entity(
                seed_runtime,
                archive_id=archive_id,
                entity_id=entity_id,
                title=title,
                vector=vector,
            )
    finally:
        seed_runtime.stop()

    runtime = Runtime(
        data_dir,
        text_index_path=text_path,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        base = info.api_url
        hybrid_url = base + "/api/v1/archives/legacy/search/hybrid"
        alias_url = base + "/api/v1/archives/legacy/query/hybrid"
        storage: Any = runtime.archive_storage
        assert storage is not None

        # Tombstone one indexed entity and hard-delete another after indexes built.
        stale = await storage.get(EntityId("stale-tomb"), archive_id="legacy")
        assert stale is not None
        errors = await storage.upsert(replace(stale, deleted_at=NOW))
        assert not errors, errors
        await storage.delete(EntityId("missing-doc"), archive_id="legacy")

        # Reference rankings from individual endpoints for RRF formula check.
        status, text_result = _request(
            base + "/api/v1/archives/legacy/search/text",
            method="POST",
            token=reader,
            payload={"query": "shared hybrid", "limit": 10},
        )
        assert status == 200
        text_ids = [hit["id"] for hit in text_result["hits"]]
        assert "both" in text_ids and "text-only" in text_ids
        status, vector_result = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1", "k": 10},
        )
        assert status == 200
        vector_ids = [hit["id"] for hit in vector_result["hits"]]
        assert "both" in vector_ids
        text_rank = {entity_id: index + 1 for index, entity_id in enumerate(text_ids)}
        vector_rank = {entity_id: index + 1 for index, entity_id in enumerate(vector_ids)}

        status, hybrid = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "limit": 10,
            },
        )
        assert status == 200
        assert hybrid["archive_id"] == "legacy"
        assert hybrid["mode"] == "unicode"
        assert hybrid["rrf_k"] == 60
        assert hybrid["limit"] == 10
        assert hybrid["k"] == 10
        hits = hybrid["hits"]
        assert hybrid["count"] == len(hits)
        ids = [hit["id"] for hit in hits]
        assert len(ids) == len(set(ids))
        assert "stale-tomb" not in ids
        assert "missing-doc" not in ids
        by_id = _hit_map(hybrid)
        assert "both" in by_id
        assert "text-only" in by_id
        assert "vec-only" in by_id
        both = by_id["both"]
        assert both["archive_id"] == "legacy"
        assert both["sources"] == ["text", "vector"]
        assert both["text_score"] > 0
        assert both["vector_score"] > 0
        assert both["score"] == pytest.approx(both["text_score"] + both["vector_score"])
        assert both["text_score"] == pytest.approx(1 / (60 + text_rank["both"]))
        assert both["vector_score"] == pytest.approx(1 / (60 + vector_rank["both"]))
        assert both["score"] == pytest.approx(
            1 / (60 + text_rank["both"]) + 1 / (60 + vector_rank["both"])
        )
        assert hits[0]["id"] == "both"
        assert [float(hit["score"]) for hit in hits] == sorted(
            (float(hit["score"]) for hit in hits),
            reverse=True,
        )
        for hit in hits:
            assert set(hit) == {
                "id",
                "archive_id",
                "score",
                "text_score",
                "vector_score",
                "sources",
                "snippet",
            }
            assert hit["archive_id"] == "legacy"
            assert hit["snippet"] is None
        assert by_id["text-only"]["sources"] == ["text"]
        assert by_id["text-only"]["vector_score"] == 0.0
        assert by_id["text-only"]["text_score"] > 0
        assert "vector" in by_id["vec-only"]["sources"]
        assert by_id["vec-only"]["text_score"] == 0.0
        assert by_id["vec-only"]["vector_score"] > 0
        serialized = json.dumps(hybrid)
        assert secret not in serialized
        assert "provenance" not in serialized
        assert "content_hash" not in serialized

        # Alias, limit/k aliases/cap, snippet.
        status, alias = _request(
            alias_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "k": 2,
                "snippet": True,
            },
        )
        assert status == 200
        assert alias["limit"] == 2
        assert alias["k"] == 2
        assert len(alias["hits"]) == 2
        assert alias["hits"][0]["snippet"] is not None
        assert "<mark>" in alias["hits"][0]["snippet"]
        status, capped = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "limit": 1000,
            },
        )
        assert status == 200
        assert capped["limit"] == MAX_HYBRID_LIMIT
        assert capped["count"] <= MAX_HYBRID_LIMIT

        # rrf_k changes scores/order; weights favor text or vector.
        status, small_rrf = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "rrf_k": 5,
            },
        )
        assert status == 200
        assert small_rrf["rrf_k"] == 5
        small_both = _hit_map(small_rrf)["both"]
        assert small_both["score"] == pytest.approx(
            1 / (5 + text_rank["both"]) + 1 / (5 + vector_rank["both"])
        )
        assert small_both["score"] > both["score"]
        status, text_heavy = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "weight": {"text": 10.0, "vector": 0.01},
            },
        )
        assert status == 200
        assert text_heavy["text_weight"] == 10.0
        assert text_heavy["vector_weight"] == 0.01
        text_heavy_map = _hit_map(text_heavy)
        assert text_heavy_map["text-only"]["score"] > text_heavy_map["vec-only"]["score"]
        status, vector_heavy = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "weight": {"text": 0.01, "vector": 10.0},
            },
        )
        assert status == 200
        vector_heavy_map = _hit_map(vector_heavy)
        assert vector_heavy_map["vec-only"]["score"] > vector_heavy_map["text-only"]["score"]
        status, scalar_weight = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "weight": 2.0,
            },
        )
        assert status == 200
        assert scalar_weight["text_weight"] == 2.0
        assert scalar_weight["vector_weight"] == 2.0
        assert _hit_map(scalar_weight)["both"]["score"] == pytest.approx(2 * both["score"])

        # Entity-bound vector mode: source excluded by default, included if requested.
        status, entity_mode = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={"query": "shared hybrid", "entity_id": "both"},
        )
        assert status == 200
        entity_map = _hit_map(entity_mode)
        assert "both" in entity_map
        assert entity_map["both"]["sources"] == ["text"]
        assert entity_map["both"]["vector_score"] == 0.0
        assert "stale-tomb" not in entity_map
        assert "missing-doc" not in entity_map
        status, entity_included = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "entity_id": "both",
                "exclude_source": False,
            },
        )
        assert status == 200
        included_map = _hit_map(entity_included)
        assert included_map["both"]["sources"] == ["text", "vector"]
        assert included_map["both"]["vector_score"] > 0
        status, not_found_entity = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={"query": "shared hybrid", "entity_id": "no-such"},
        )
        assert status == 404
        assert not_found_entity["code"] == "entity_not_found"
        status, no_embedding = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={"query": "shared hybrid", "entity_id": "text-only"},
        )
        assert status == 409
        assert no_embedding["code"] == "embedding_missing"

        # Text-only hybrid is allowed when both indices are enabled.
        status, text_only_hybrid = _request(
            hybrid_url,
            method="POST",
            token=reader,
            payload={"query": "shared hybrid"},
        )
        assert status == 200
        assert text_only_hybrid["hits"]
        assert all(
            hit["sources"] == ["text"] and hit["vector_score"] == 0.0
            for hit in text_only_hybrid["hits"]
        )
        assert "stale-tomb" not in _hit_map(text_only_hybrid)
        assert "missing-doc" not in _hit_map(text_only_hybrid)

        # Archive scope isolation and allowlist/scope/reserved/missing/405.
        status, arc_a = _request(
            base + "/api/v1/archives/arc-a/search/hybrid",
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
            },
        )
        assert status == 200
        assert {hit["id"] for hit in arc_a["hits"]} == {"arc-both"}
        assert all(hit["archive_id"] == "arc-a" for hit in arc_a["hits"])
        status, restricted_ok = _request(
            base + "/api/v1/archives/arc-a/search/hybrid",
            method="POST",
            token=reader_a,
            payload={"query": "shared hybrid"},
        )
        assert status == 200
        status, restricted_denied = _request(
            hybrid_url,
            method="POST",
            token=reader_a,
            payload={"query": "shared hybrid"},
        )
        assert status == 403
        assert restricted_denied["code"] == "forbidden"
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                hybrid_url,
                method="POST",
                token=token,
                payload={"query": "shared hybrid"},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        status, reserved = _request(
            base + "/api/v1/archives/hellen.catalog/search/hybrid",
            method="POST",
            token=info.token,
            payload={"query": "shared hybrid"},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
        status, missing_archive = _request(
            base + "/api/v1/archives/no-such/search/hybrid",
            method="POST",
            token=reader,
            payload={"query": "shared hybrid"},
        )
        assert status == 404
        assert missing_archive["code"] == "archive_not_found"
        status, method_problem = _request(
            hybrid_url,
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        # Invalid payloads.
        bad_payloads: tuple[dict[str, Any], ...] = (
            {},
            {"query": ""},
            {"query": "   "},
            {"query": 123},
            {"query": "shared", "unknown": 1},
            {"query": "shared", "text_mode": "porter"},
            {"query": "shared", "text_mode": 1},
            {"query": "shared", "text_mode": "trigram", "mode": "unicode"},
            {"query": "shared", "axes": "title"},
            {"query": "shared", "axes": [""]},
            {"query": "shared", "limit": 0},
            {"query": "shared", "limit": -1},
            {"query": "shared", "limit": True},
            {"query": "shared", "limit": "5"},
            {"query": "shared", "k": 0},
            {"query": "shared", "limit": 2, "k": 3},
            {"query": "shared", "snippet": "yes"},
            {"query": "shared", "rrf_k": -1},
            {"query": "shared", "rrf_k": True},
            {"query": "shared", "rrf_k": "60"},
            {"query": "shared", "weight": -1},
            {"query": "shared", "weight": "heavy"},
            {"query": "shared", "weight": {"unknown": 1}},
            {"query": "shared", "weight": {"text": "x"}},
            {"query": "shared", "text_weight": -1},
            {"query": "shared", "vector_weight": "x"},
            {"query": "shared", "entity_id": "both", "vector": [1.0, 0.0]},
            {"query": "shared", "vector": []},
            {"query": "shared", "vector": ["x"]},
            {"query": "shared", "vector": [0.0, 0.0]},
            {"query": "shared", "vector": [1.0, 0.0]},
            {"query": "shared", "vector": [1.0, 0.0], "model": "bad model"},
            {"query": "shared", "entity_id": 123},
            {"query": "shared", "entity_id": "both", "exclude_source": "yes"},
            {
                "query": "shared",
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "min_score": 2.0,
            },
        )
        for payload in bad_payloads:
            status, problem = _request(
                hybrid_url,
                method="POST",
                token=reader,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
    finally:
        runtime.stop()


async def test_hybrid_disabled_indexes_return_409(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
    }
    data_dir = tmp_path / "data"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="doc",
            title="shared hybrid doc",
            vector=(1.0, 0.0),
        )
    finally:
        seed_runtime.stop()

    # Text enabled, vector disabled -> vector_index_disabled.
    text_only_runtime = Runtime(
        data_dir,
        text_index_path=tmp_path / "text.sqlite",
        client_tokens=client_tokens,
    )
    text_info = await text_only_runtime.start()
    try:
        status, problem = _request(
            text_info.api_url + "/api/v1/archives/legacy/search/hybrid",
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
            },
        )
        assert status == 409
        assert problem["code"] == "vector_index_disabled"
    finally:
        text_only_runtime.stop()

    # Vector enabled, text disabled -> text_index_disabled.
    vector_only_runtime = Runtime(
        data_dir,
        vector_index_path=tmp_path / "vectors.sqlite",
        client_tokens=client_tokens,
    )
    vector_info = await vector_only_runtime.start()
    try:
        status, problem = _request(
            vector_info.api_url + "/api/v1/archives/legacy/search/hybrid",
            method="POST",
            token=reader,
            payload={
                "query": "shared hybrid",
                "vector": [1.0, 0.0],
                "model": "clip@1",
            },
        )
        assert status == 409
        assert problem["code"] == "text_index_disabled"
    finally:
        vector_only_runtime.stop()

    # Both disabled -> explicit text_index_disabled (fixed check order).
    neither_runtime = Runtime(data_dir, client_tokens=client_tokens)
    neither_info = await neither_runtime.start()
    try:
        status, problem = _request(
            neither_info.api_url + "/api/v1/archives/legacy/search/hybrid",
            method="POST",
            token=reader,
            payload={"query": "shared hybrid"},
        )
        assert status == 409
        assert problem["code"] == "text_index_disabled"
    finally:
        neither_runtime.stop()
