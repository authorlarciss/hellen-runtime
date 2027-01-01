"""tau: lifecycle sync of runtime vector index on entity/archive operations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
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

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    ClientToken,
)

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


async def _seed_embedding_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    vector: tuple[float, ...],
    deleted: bool = False,
    title: str | None = None,
) -> tuple[Entity, ArtifactRef]:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_embedding_artifact(vector)
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    derivation = Derivation(plugin="clip", version="1", at=NOW)
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=derivation,
    )
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/vec-sync/{entity_id}"),)
        else:
            facets[axis] = values
    if title is not None:
        facets["hellen.session.session_title"] = (TextValue(value=title),)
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
        current = await _raw_entity(runtime, archive_id, entity_id)
        assert current is not None
        entity = current
    return entity, reference


async def _raw_entity(
    runtime: Runtime,
    archive_id: str,
    entity_id: str,
) -> Entity | None:
    storage: Any = runtime.archive_storage
    assert storage is not None
    entities = await storage.list_entities(
        include_deleted=True,
        archive_id=archive_id,
    )
    return next(
        (entity for entity in entities if str(entity.id) == entity_id),
        None,
    )


async def _index_refs(runtime: Runtime, archive_id: str) -> tuple[EmbeddingRef, ...]:
    async def call() -> tuple[EmbeddingRef, ...]:
        index = runtime.vector_index
        assert index is not None
        return index.list_refs(archive_id=archive_id)

    return await runtime._call_on_loop(call())


async def _inject_ref(
    runtime: Runtime,
    *,
    entity: Entity,
    reference: ArtifactRef,
    vector: tuple[float, ...],
    archive_id: str,
) -> None:
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = await storage.get_artifact(reference.content_hash)
    assert artifact is not None
    ref = EmbeddingRef.from_artifact(
        artifact,
        reference.derived_by,
        archive_id=archive_id,
        provider_id="clip",
        object_id=str(entity.id),
        object_kind=str(entity.kind),
    )

    async def call() -> None:
        index = runtime.vector_index
        assert index is not None
        index.upsert(ref, vector)

    await runtime._call_on_loop(call())


def _int_value(value: object) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


def _list_value(value: object) -> list[Any]:
    assert isinstance(value, list)
    return value


async def test_lifecycle_vector_sync_delete_restore_purge_import_scope_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    client_tokens = {
        reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    data_dir = tmp_path / "data"
    vector_path = tmp_path / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_embedding_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="sim-del",
            vector=(1.0, 0.0),
        )
        await _seed_embedding_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="sim-restore",
            vector=(0.6, 0.8),
            deleted=True,
        )
        purge_entity, purge_ref = await _seed_embedding_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="sim-purge",
            vector=(0.0, 1.0),
            deleted=True,
        )
        await _seed_embedding_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="sim-live",
            vector=(0.4, 0.6),
        )
        await _seed_embedding_entity(
            seed_runtime,
            archive_id="arc-a",
            entity_id="sim-del",
            vector=(0.8, 0.6),
        )
        await _seed_embedding_entity(
            seed_runtime,
            archive_id="arc-a",
            entity_id="sim-arc",
            vector=(0.2, 0.8),
        )
    finally:
        seed_runtime.stop()

    runtime = Runtime(
        data_dir,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        legacy_similar = base + "/legacy/similar"
        arc_similar = base + "/arc-a/similar"
        assert runtime.vector_index is not None
        assert info.vector_index["enabled"] is True
        assert info.vector_index["path"] == str(vector_path)
        assert info.vector_index["backend"] == "sqlite"
        initial_entries = _int_value(info.vector_index["entries"])
        assert initial_entries == 4
        assert _int_value(runtime.vector_index_metadata["entries"]) == initial_entries

        status, before_delete = _request(
            legacy_similar,
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1", "k": 10},
        )
        assert status == 200
        before_ids = [hit["id"] for hit in before_delete["hits"]]
        assert "sim-del" in before_ids
        assert "sim-restore" not in before_ids
        status, before_arc = _request(
            arc_similar,
            method="POST",
            token=reader,
            payload={"vector": [0.8, 0.6], "model": "clip@1", "k": 10},
        )
        assert status == 200
        assert "sim-del" in [hit["id"] for hit in before_arc["hits"]]

        # delete_entity rebuilds index: deleted legacy embedding disappears from
        # legacy scope while arc-a same-id embedding remains.
        status, deleted = _request(
            base + "/legacy/entities/sim-del",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert deleted["status"] == "deleted"
        assert deleted["warning"] is None
        delete_ack = deleted["vector_index"]
        assert isinstance(delete_ack, dict)
        assert delete_ack["enabled"] is True
        assert delete_ack["synced"] is True
        assert delete_ack["warning"] is None
        assert delete_ack["entries"] == initial_entries - 1
        assert delete_ack["models"] == 1
        assert delete_ack["model_keys"] == ["clip@1"]
        archives = _list_value(delete_ack["archives"])
        assert "legacy" in archives
        assert "arc-a" in archives
        assert _int_value(runtime.vector_index_metadata["entries"]) == initial_entries - 1
        assert "warning" not in runtime.vector_index_metadata
        legacy_refs = await _index_refs(runtime, "legacy")
        assert not any(ref.object_id == "sim-del" for ref in legacy_refs)
        assert any(ref.object_id == "sim-live" for ref in legacy_refs)
        arc_refs = await _index_refs(runtime, "arc-a")
        assert any(ref.object_id == "sim-del" for ref in arc_refs)
        status, after_delete = _request(
            legacy_similar,
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1", "k": 10},
        )
        assert status == 200
        assert "sim-del" not in [hit["id"] for hit in after_delete["hits"]]
        status, arc_after = _request(
            arc_similar,
            method="POST",
            token=reader,
            payload={"vector": [0.8, 0.6], "model": "clip@1", "k": 10},
        )
        assert status == 200
        assert "sim-del" in [hit["id"] for hit in arc_after["hits"]]

        # restore_entity rebuild brings restored embedding into index/search.
        status, restored = _request(
            base + "/legacy/entities/sim-restore/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert restored["deleted"] is False
        assert restored["warning"] is None
        restore_ack = restored["vector_index"]
        assert isinstance(restore_ack, dict)
        assert restore_ack["enabled"] is True
        assert restore_ack["synced"] is True
        assert restore_ack["warning"] is None
        assert restore_ack["entries"] == initial_entries
        legacy_refs = await _index_refs(runtime, "legacy")
        assert any(ref.object_id == "sim-restore" for ref in legacy_refs)
        status, restore_similar = _request(
            legacy_similar,
            method="POST",
            token=reader,
            payload={"vector": [0.6, 0.8], "model": "clip@1", "k": 10},
        )
        assert status == 200
        assert "sim-restore" in [hit["id"] for hit in restore_similar["hits"]]
        assert _int_value(runtime.vector_index_metadata["entries"]) == initial_entries

        # purge_entity removes stale embedding row from index.
        await _inject_ref(
            runtime,
            entity=purge_entity,
            reference=purge_ref,
            vector=(0.0, 1.0),
            archive_id="legacy",
        )
        assert any(ref.object_id == "sim-purge" for ref in await _index_refs(runtime, "legacy"))
        status, purged = _request(
            base + "/legacy/entities/sim-purge/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert purged["purged"] is True
        assert purged["warning"] is None
        purge_ack = purged["vector_index"]
        assert isinstance(purge_ack, dict)
        assert purge_ack["enabled"] is True
        assert purge_ack["synced"] is True
        assert purge_ack["warning"] is None
        assert purge_ack["entries"] == initial_entries
        assert not any(ref.object_id == "sim-purge" for ref in await _index_refs(runtime, "legacy"))

        # import_archive rebuild indexes imported source embeddings in target scope.
        status, _ = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "src-vec",
                "title": "Source Vector",
                "primary_type_id": "acme.notes",
                "type_version": "1.0.0",
            },
        )
        assert status == 201
        await _seed_embedding_entity(
            runtime,
            archive_id="src-vec",
            entity_id="import-vec",
            vector=(0.1, 0.9),
        )
        status, exported = _request(base + "/src-vec/export", token=reader)
        assert status == 200
        status, imported = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "dst-vec"},
        )
        assert status == 201
        assert imported["warning"] is None
        import_ack = imported["vector_index"]
        assert isinstance(import_ack, dict)
        assert import_ack["enabled"] is True
        assert import_ack["synced"] is True
        assert import_ack["warning"] is None
        import_entries = _int_value(import_ack["entries"])
        assert import_entries >= initial_entries + 1
        import_archives = _list_value(import_ack["archives"])
        assert "dst-vec" in import_archives
        status, target_similar = _request(
            base + "/dst-vec/similar",
            method="POST",
            token=reader,
            payload={"vector": [0.1, 0.9], "model": "clip@1", "k": 10},
        )
        assert status == 200
        assert [hit["id"] for hit in target_similar["hits"]] == ["import-vec"]
        assert target_similar["hits"][0]["archive_id"] == "dst-vec"
        dst_refs = await _index_refs(runtime, "dst-vec")
        assert any(ref.object_id == "import-vec" for ref in dst_refs)
        assert _int_value(runtime.vector_index_metadata["entries"]) == import_entries

        # Shared metadata visible in capabilities/config; safe and updated.
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        caps_vector = caps["vector_index"]
        assert isinstance(caps_vector, dict)
        assert caps_vector["enabled"] is True
        assert caps_vector["entries"] == import_entries
        assert caps_vector["models"] == 1
        assert caps_vector["model_keys"] == ["clip@1"]
        assert "dst-vec" in _list_value(caps_vector["archives"])
        assert caps_vector["backend"] == "sqlite"
        assert caps_vector["path"] == str(vector_path)
        assert "warning" not in caps_vector
        assert caps["config"]["vector_index"] == caps_vector
        ready = ready_payload(info)["vector_index"]
        assert isinstance(ready, dict)
        assert ready["enabled"] is True
        assert "vector_index" in info.capabilities
        assert "archives.vector_index" in info.capabilities
    finally:
        runtime.stop()


class FailingVectorIndex(IVectorIndex):
    def __init__(self, real: IVectorIndex) -> None:
        self.real = real
        self.calls: list[str] = []

    def upsert(self, ref: EmbeddingRef, vector: Sequence[float]) -> None:
        self.calls.append("upsert")
        self.real.upsert(ref, vector)

    def delete(
        self,
        key: str | EmbeddingRef,
        model_key: str | None = None,
        archive_id: str | None = None,
        provider_id: str | None = None,
    ) -> bool:
        self.calls.append("delete")
        return self.real.delete(key, model_key, archive_id, provider_id)

    def clear(
        self,
        model_key: str | None = None,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> None:
        self.calls.append("clear")
        self.real.clear(model_key, archive_id, provider_id)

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
        raise RuntimeError("sensitive-vector-error-message")

    def list_refs(
        self,
        archive_id: str | None = DEFAULT_ARCHIVE_ID,
        provider_id: str | None = None,
    ) -> tuple[EmbeddingRef, ...]:
        return self.real.list_refs(archive_id, provider_id)

    def stats(self, archive_id: str | None = DEFAULT_ARCHIVE_ID) -> VectorIndexStats:
        return self.real.stats(archive_id)


async def test_vector_index_sync_failure_is_best_effort_without_entity_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    client_tokens = {
        reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    runtime = Runtime(
        tmp_path / "data",
        vector_index_path=tmp_path / "fail-vectors.sqlite",
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        await _seed_embedding_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-del",
            vector=(1.0, 0.0),
        )
        await _seed_embedding_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-restore",
            vector=(0.6, 0.8),
            deleted=True,
        )
        await _seed_embedding_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-purge",
            vector=(0.0, 1.0),
            deleted=True,
        )
        service = runtime._api._archives_service if runtime._api is not None else None
        assert service is not None
        real_index = service.vector_index
        assert real_index is not None
        failing = FailingVectorIndex(real_index)
        cast(Any, service)._vector_index = failing
        base = info.api_url + "/api/v1/archives"
        storage: Any = runtime.archive_storage
        assert storage is not None

        status, deleted = _request(
            base + "/legacy/entities/fail-del",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert deleted["status"] == "deleted"
        assert "sensitive-vector-error-message" not in json.dumps(deleted)
        warning = deleted["warning"]
        assert isinstance(warning, str)
        assert "vector_index_sync_failed" in warning
        ack = deleted["vector_index"]
        assert isinstance(ack, dict)
        assert set(ack) == {
            "enabled",
            "synced",
            "warning",
            "entries",
            "models",
            "model_keys",
            "archives",
        }
        assert ack["enabled"] is True
        assert ack["synced"] is False
        assert ack["warning"] == warning
        assert isinstance(ack["entries"], int)
        assert isinstance(ack["models"], int)
        assert isinstance(ack["model_keys"], list)
        assert isinstance(ack["archives"], list)
        assert "sensitive-vector-error-message" not in json.dumps(runtime.vector_index_metadata)
        metadata_warning = runtime.vector_index_metadata["warning"]
        assert isinstance(metadata_warning, str)
        assert "vector_index_sync_failed" in metadata_warning
        tomb = await _raw_entity(runtime, "legacy", "fail-del")
        assert tomb is not None and tomb.deleted_at is not None

        status, restored = _request(
            base + "/legacy/entities/fail-restore/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert restored["deleted"] is False
        assert restored["vector_index"]["synced"] is False
        assert "vector_index_sync_failed" in restored["warning"]
        live = await _raw_entity(runtime, "legacy", "fail-restore")
        assert live is not None and live.deleted_at is None

        status, purged = _request(
            base + "/legacy/entities/fail-purge/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert purged["purged"] is True
        assert purged["vector_index"]["synced"] is False
        assert "vector_index_sync_failed" in purged["warning"]
        assert await _raw_entity(runtime, "legacy", "fail-purge") is None

        # Import remains committed (entity + card) even when vector sync fails.
        status, _ = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "fail-src",
                "title": "Fail Source",
                "primary_type_id": "acme.notes",
                "type_version": "1.0.0",
            },
        )
        assert status == 201
        await _seed_embedding_entity(
            runtime,
            archive_id="fail-src",
            entity_id="fail-import",
            vector=(0.1, 0.9),
        )
        status, exported = _request(base + "/fail-src/export", token=reader)
        assert status == 200
        status, imported = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "fail-dst"},
        )
        assert status == 201
        assert imported["card"]["archive_id"] == "fail-dst"
        assert imported["vector_index"]["synced"] is False
        assert "vector_index_sync_failed" in imported["warning"]
        assert await _raw_entity(runtime, "fail-dst", "fail-import") is not None
        status, card = _request(base + "/fail-dst", token=reader)
        assert status == 200
        assert card["archive_id"] == "fail-dst"
        assert "rebuild" in failing.calls
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        caps_warning = caps["vector_index"]["warning"]
        assert isinstance(caps_warning, str)
        assert "vector_index_sync_failed" in caps_warning
        assert "sensitive-vector-error-message" not in json.dumps(caps)
    finally:
        runtime.stop()
