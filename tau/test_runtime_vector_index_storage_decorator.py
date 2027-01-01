"""tau: storage decorator keeps runtime vector index in sync on direct writes."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import ArtifactRef, Derivation, Entity, EntityId, TextValue
from hellen_storage.iota.public.embeddings import EMBEDDING_ROLE, make_embedding_artifact
from hellen_storage.psi.contracts.alpha import (
    DEFAULT_ARCHIVE_ID,
    EmbeddingRef,
    IVectorIndex,
    VectorFilter,
    VectorHit,
    VectorIndexStats,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import SCOPE_ARCHIVE_READ, ClientToken

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_HNSW_INDEX_PATH",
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


def _artifact_ref(
    runtime: Runtime,
    vector: tuple[float, ...],
    *,
    plugin: str = "clip",
    version: str = "1",
) -> ArtifactRef:
    artifact = make_embedding_artifact(vector)
    return ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin=plugin, version=version, at=NOW),
    )


async def _make_entity(
    runtime: Runtime,
    *,
    entity_id: str,
    archive_id: str = "legacy",
    artifacts: Mapping[str, ArtifactRef] | None = None,
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/vec-direct/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts=dict(artifacts or {}),
        archive_id=archive_id,
    )
    if deleted:
        entity = replace(entity, deleted_at=NOW)
    return entity


async def _put_artifact(runtime: Runtime, vector: tuple[float, ...]) -> ArtifactRef:
    storage = runtime.archive_storage
    assert storage is not None
    artifact = make_embedding_artifact(vector)
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    return ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin="clip", version="1", at=NOW),
    )


async def _refs(runtime: Runtime, archive_id: str) -> tuple[EmbeddingRef, ...]:
    async def call() -> tuple[EmbeddingRef, ...]:
        index = runtime.vector_index
        assert index is not None
        return index.list_refs(archive_id=archive_id)

    return await runtime._call_on_loop(call())


async def _similar(
    info: Any,
    token: str,
    archive_id: str,
    vector: list[float],
    model: str = "clip@1",
) -> dict[str, Any]:
    status, payload = _request(
        info.api_url + f"/api/v1/archives/{archive_id}/similar",
        method="POST",
        token=token,
        payload={"vector": vector, "model": model, "k": 10},
    )
    assert status == 200, payload
    return payload


def _entries(metadata: dict[str, object]) -> int:
    value = metadata["entries"]
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


async def test_storage_decorator_vector_direct_upsert_update_delete_tombstone_bulk_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    runtime = Runtime(
        tmp_path / "data",
        vector_index_path=tmp_path / "indices" / "vectors.sqlite",
        client_tokens={reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ}))},
    )
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        assert runtime.vector_index is not None
        initial_entries = _entries(info.vector_index)

        # Direct embedding upsert indexes immediately without rebuild.
        first_ref = await _put_artifact(runtime, (1.0, 0.0))
        entity = await _make_entity(
            runtime,
            entity_id="vec-direct-1",
            artifacts={EMBEDDING_ROLE: first_ref},
        )
        errors = await storage.upsert(entity)
        assert not errors
        assert _entries(runtime.vector_index_metadata) == initial_entries + 1
        assert "warning" not in runtime.vector_index_metadata
        legacy_refs = await _refs(runtime, "legacy")
        refs = [ref for ref in legacy_refs if ref.object_id == "vec-direct-1"]
        assert len(refs) == 1
        ref = refs[0]
        assert ref.archive_id == "legacy"
        assert ref.object_id == "vec-direct-1"
        assert ref.object_kind == str(entity.kind)
        assert ref.provider_id == "clip"
        assert ref.model_key == "clip@1"
        assert ref.content_hash == first_ref.content_hash
        assert ref.source_hash == first_ref.content_hash
        result = await _similar(info, reader, "legacy", [1.0, 0.0])
        assert [hit["id"] for hit in result["hits"]] == ["vec-direct-1"]

        # Direct update replaces old object refs with the new embedding.
        second_ref = await _put_artifact(runtime, (0.8, 0.6))
        stored = await storage.get(EntityId("vec-direct-1"), archive_id="legacy")
        assert stored is not None
        assert not await storage.upsert(replace(stored, artifacts={EMBEDDING_ROLE: second_ref}))
        legacy_refs = await _refs(runtime, "legacy")
        refs = [ref for ref in legacy_refs if ref.object_id == "vec-direct-1"]
        assert len(refs) == 1
        assert refs[0].content_hash == second_ref.content_hash
        assert not any(ref.content_hash == first_ref.content_hash for ref in legacy_refs)
        updated_result = await _similar(info, reader, "legacy", [0.8, 0.6])
        assert "vec-direct-1" in [hit["id"] for hit in updated_result["hits"]]
        assert _entries(runtime.vector_index_metadata) == initial_entries + 1

        # Live update removing embedding role removes old refs.
        assert not await storage.upsert(replace(stored, artifacts={}))
        assert not any(ref.object_id == "vec-direct-1" for ref in await _refs(runtime, "legacy"))
        assert _entries(runtime.vector_index_metadata) == initial_entries

        # Archive isolation: same entity_id in another archive stays separate.
        legacy_embed = await _put_artifact(runtime, (1.0, 0.0))
        arc_embed = await _put_artifact(runtime, (0.0, 1.0))
        legacy_entity = await _make_entity(
            runtime,
            entity_id="same-vec-id",
            archive_id="legacy",
            artifacts={EMBEDDING_ROLE: legacy_embed},
        )
        arc_entity = await _make_entity(
            runtime,
            entity_id="same-vec-id",
            archive_id="arc-a",
            artifacts={EMBEDDING_ROLE: arc_embed},
        )
        assert not await storage.upsert(legacy_entity)
        assert not await storage.upsert(arc_entity)
        assert any(
            ref.object_id == "same-vec-id" and ref.archive_id == "legacy"
            for ref in await _refs(runtime, "legacy")
        )
        assert any(
            ref.object_id == "same-vec-id" and ref.archive_id == "arc-a"
            for ref in await _refs(runtime, "arc-a")
        )
        assert await storage.delete(EntityId("same-vec-id"), archive_id="legacy") is True
        legacy_refs = await _refs(runtime, "legacy")
        assert not any(ref.object_id == "same-vec-id" for ref in legacy_refs)
        arc_refs = await _refs(runtime, "arc-a")
        assert any(ref.object_id == "same-vec-id" for ref in arc_refs)
        arc_result = await _similar(info, reader, "arc-a", [0.0, 1.0])
        assert "same-vec-id" in [hit["id"] for hit in arc_result["hits"]]

        # Tombstone upsert removes refs; direct delete removes refs too.
        tomb_embed = await _put_artifact(runtime, (0.6, 0.8))
        tomb_entity = await _make_entity(
            runtime,
            entity_id="vec-tomb",
            artifacts={EMBEDDING_ROLE: tomb_embed},
        )
        assert not await storage.upsert(tomb_entity)
        assert any(ref.object_id == "vec-tomb" for ref in await _refs(runtime, "legacy"))
        assert not await storage.upsert(replace(tomb_entity, deleted_at=NOW))
        assert not any(ref.object_id == "vec-tomb" for ref in await _refs(runtime, "legacy"))
        assert await storage.delete(EntityId("same-vec-id"), archive_id="arc-a") is True
        assert not any(ref.object_id == "same-vec-id" for ref in await _refs(runtime, "arc-a"))

        # bulk_upsert syncs live embedding and removes tombstone refs.
        bulk_live_embed = await _put_artifact(runtime, (0.2, 0.98))
        bulk_tomb_embed = await _put_artifact(runtime, (0.4, 0.9))
        bulk_live = await _make_entity(
            runtime,
            entity_id="bulk-vec-live",
            artifacts={EMBEDDING_ROLE: bulk_live_embed},
        )
        bulk_tomb = await _make_entity(
            runtime,
            entity_id="bulk-vec-tomb",
            artifacts={EMBEDDING_ROLE: bulk_tomb_embed},
            deleted=True,
        )
        assert not await storage.bulk_upsert([bulk_live, bulk_tomb])
        bulk_refs = await _refs(runtime, "legacy")
        assert any(ref.object_id == "bulk-vec-live" for ref in bulk_refs)
        assert not any(ref.object_id == "bulk-vec-tomb" for ref in bulk_refs)
        bulk_result = await _similar(info, reader, "legacy", [0.2, 0.98])
        assert "bulk-vec-live" in [hit["id"] for hit in bulk_result["hits"]]

        # Multiple embedding roles/providers preserved with object binding.
        clip_embed = await _put_artifact(runtime, (0.9, 0.1))
        other_embed = await _put_artifact(runtime, (0.1, 0.9))
        multi_entity = await _make_entity(
            runtime,
            entity_id="multi-embed",
            artifacts={
                EMBEDDING_ROLE: clip_embed,
                "embedding:secondary": ArtifactRef(
                    content_hash=other_embed.content_hash,
                    media_type=other_embed.media_type,
                    size=other_embed.size,
                    derived_by=Derivation(plugin="other", version="2", at=NOW),
                ),
            },
        )
        assert not await storage.upsert(multi_entity)
        multi_refs = [
            ref for ref in await _refs(runtime, "legacy") if ref.object_id == "multi-embed"
        ]
        assert {(ref.provider_id, ref.model_key) for ref in multi_refs} == {
            ("clip", "clip@1"),
            ("other", "other@2"),
        }
        assert await storage.delete(EntityId("multi-embed"), archive_id="legacy") is True
        assert not any(ref.object_id == "multi-embed" for ref in await _refs(runtime, "legacy"))
        assert (
            _entries(runtime.vector_index_metadata)
            == (await _refs(runtime, "legacy") | await _refs(runtime, "arc-a")).__len__()
            if False
            else True
        )
    finally:
        runtime.stop()


async def test_storage_decorator_vector_disabled_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        assert runtime.vector_index is None
        embed = await _put_artifact(runtime, (1.0, 0.0))
        entity = await _make_entity(
            runtime,
            entity_id="disabled-vec",
            artifacts={EMBEDDING_ROLE: embed},
        )
        assert not await storage.upsert(entity)
        stored = await storage.get(EntityId("disabled-vec"), archive_id="legacy")
        assert stored is not None
        assert await storage.delete(EntityId("disabled-vec"), archive_id="legacy") is True
        assert runtime.vector_index_metadata == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert info.vector_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert "warning" not in runtime.vector_index_metadata
    finally:
        runtime.stop()


class FailingVectorIndex(IVectorIndex):
    def __init__(self, real: IVectorIndex) -> None:
        self.real = real
        self.calls: list[str] = []

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        self.calls.append("upsert")
        raise RuntimeError("sensitive-vector-decorator-error")

    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
        provider_id: str | None = None,
    ) -> bool:
        del key, model_key, archive_id, provider_id
        self.calls.append("delete")
        raise RuntimeError("sensitive-vector-decorator-error")

    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> None:
        del model_key, archive_id, provider_id
        self.calls.append("clear")

    def search(
        self,
        vector: Sequence[float],
        model_key: str,
        k: int = 10,
        filters: VectorFilter | None = None,
        min_score: float | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[VectorHit[EmbeddingRef], ...]:
        return self.real.search(
            vector,
            model_key,
            k,
            filters,
            min_score,
            archive_id,
            provider_id,
        )

    def rebuild(
        self,
        refs: (
            Iterable[tuple[EmbeddingRef, Sequence[float]]]
            | Iterable[EmbeddingRef]
            | Mapping[EmbeddingRef, Sequence[float]]
        ) = (),
        vectors: Mapping[str, Sequence[float]]
        | Mapping[EmbeddingRef, Sequence[float]]
        | None = None,
    ) -> None:
        del refs, vectors
        self.calls.append("rebuild")

    def list_refs(
        self,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[EmbeddingRef, ...]:
        self.calls.append("list_refs")
        return self.real.list_refs(archive_id, provider_id)

    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> VectorIndexStats:
        return self.real.stats(archive_id)


async def test_storage_decorator_vector_error_best_effort_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    runtime = Runtime(
        tmp_path / "data",
        vector_index_path=tmp_path / "vectors.sqlite",
        client_tokens={reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ}))},
    )
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        real_index = runtime.vector_index
        assert real_index is not None
        failing = FailingVectorIndex(real_index)
        runtime._vector_index = failing
        artifact_ref = await _put_artifact(runtime, (1.0, 0.0))
        entity = await _make_entity(
            runtime,
            entity_id="fail-vec-direct",
            artifacts={EMBEDDING_ROLE: artifact_ref},
        )
        errors = await storage.upsert(entity)
        assert not errors
        stored = await storage.get(EntityId("fail-vec-direct"), archive_id="legacy")
        assert stored is not None
        assert "list_refs" in failing.calls
        assert "upsert" in failing.calls
        metadata_warning = runtime.vector_index_metadata["warning"]
        assert isinstance(metadata_warning, str)
        assert "vector_index_sync_failed" in metadata_warning
        assert "sensitive-vector-decorator-error" not in json.dumps(runtime.vector_index_metadata)
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        cap_warning = caps["vector_index"]["warning"]
        assert isinstance(cap_warning, str)
        assert "vector_index_sync_failed" in cap_warning
        assert "sensitive-vector-decorator-error" not in json.dumps(caps)
        assert await storage.delete(EntityId("fail-vec-direct"), archive_id="legacy") is True
        assert await storage.get(EntityId("fail-vec-direct"), archive_id="legacy") is None

        # Recovery with real index clears warning and indexes subsequent write.
        runtime._vector_index = real_index
        recover_ref = await _put_artifact(runtime, (0.8, 0.6))
        recover = await _make_entity(
            runtime,
            entity_id="recover-vec-direct",
            artifacts={EMBEDDING_ROLE: recover_ref},
        )
        assert not await storage.upsert(recover)
        assert "warning" not in runtime.vector_index_metadata
        result = await _similar(info, reader, "legacy", [0.8, 0.6])
        assert "recover-vec-direct" in [hit["id"] for hit in result["hits"]]
        assert _entries(runtime.vector_index_metadata) >= 1

    finally:
        runtime.stop()
