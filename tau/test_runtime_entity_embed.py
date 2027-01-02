"""tau: entity embedding generation endpoint and vector index integration."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_harness.psi.contracts.alpha import (
    EmbeddingModelSpec,
    EmbeddingProviderRegistry,
    EmbeddingResult,
)
from hellen_storage.psi.contracts.iota import (
    EMBEDDING_MEDIA_TYPE,
    decode_embedding,
    model_key,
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


def _int_value(value: object) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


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
    title: str | None,
    cwd: str | None = None,
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "hellen.session.session_pinned":
            continue
        if axis == "hellen.session.session_title":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=cwd or f"/embed/{entity_id}"),)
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


class CustomEmbeddingProvider:
    spec = EmbeddingModelSpec(
        provider_id="custom.embed",
        model_id="embed",
        model_key="custom.embed@7",
        dimension=4,
    )

    async def embed(
        self,
        texts: Any,
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult:
        del model_key
        assert list(texts)
        return EmbeddingResult(
            model_key=self.spec.model_key,
            dimension=self.spec.dimension,
            vectors=((1.0, 0.0, 0.0, 0.0),),
            provider_id=self.spec.provider_id,
            model_id=self.spec.model_id,
        )


class MismatchEmbeddingProvider:
    spec = EmbeddingModelSpec(
        provider_id="mismatch.embed",
        model_id="mismatch",
        model_key="mismatch.embed@1",
        dimension=4,
    )

    async def embed(
        self,
        texts: Any,
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult:
        del texts, model_key
        return EmbeddingResult(
            model_key="other.model@1",
            dimension=4,
            vectors=((1.0, 0.0, 0.0, 0.0),),
            provider_id="other.model",
            model_id="other",
        )


async def test_embed_entity_generation_cas_axes_reopen_vector_search_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "embed-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "reader"
    writer = "writer"
    writer_a = "writer-a"
    settings_writer = "settings-writer"
    sessions_reader = "sessions-reader"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
        writer_a: ClientToken(
            "wa",
            "user:wa",
            frozenset({SCOPE_ARCHIVE_WRITE}),
            archive_ids=frozenset({"arc-a"}),
        ),
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    vector_path = tmp_path / "indices" / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="doc-a",
            title="alpha searchable text",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="doc-b",
            title="beta searchable text",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="doc-c",
            title="gamma searchable text",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="no-text",
            title=None,
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="tomb",
            title="tomb searchable text",
            deleted=True,
        )
        await _seed_entity(
            seed_runtime,
            archive_id="arc-a",
            entity_id="arc-doc",
            title="arc searchable text",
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
        base = info.api_url
        embed_url = base + "/api/v1/archives/legacy/entities/doc-a/embed"
        storage: Any = runtime.archive_storage
        assert storage is not None
        assert "hellen.hash@1" in runtime.embedding_registry.model_keys

        before = await storage.get(EntityId("doc-a"), archive_id="legacy")
        assert before is not None
        status, embedded = _request(
            embed_url,
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert embedded["archive_id"] == "legacy"
        assert embedded["id"] == embedded["entity_id"] == "doc-a"
        assert embedded["kind"] == "hellen.session.session"
        assert embedded["role"] == "embedding"
        assert embedded["rev"] > before.rev
        assert embedded["provider_id"] == "hellen.hash"
        assert embedded["model_id"] == "hash"
        assert embedded["model_key"] == "hellen.hash@1"
        assert embedded["dimension"] == 64
        assert embedded["media_type"] == EMBEDDING_MEDIA_TYPE
        assert embedded["size"] == 64 * 4
        assert isinstance(embedded["content_hash"], str)
        assert len(embedded["content_hash"]) == 64
        assert embedded["ref"] == {
            "content_hash": embedded["content_hash"],
            "media_type": embedded["media_type"],
            "size": embedded["size"],
            "provider_id": "hellen.hash",
            "model_id": "hash",
            "model_key": "hellen.hash@1",
            "dimension": 64,
        }
        assert embedded["embedding"]["role"] == "embedding"
        assert embedded["embedding"]["content_hash"] == embedded["content_hash"]
        assert embedded["entity"]["id"] == "doc-a"
        assert embedded["entity"]["rev"] == embedded["rev"]
        assert embedded["indexed"] is True
        assert embedded["warning"] is None
        assert runtime.vector_index_metadata["entries"] == 1
        status, caps = _request(base + "/api/v1/capabilities", token=reader)
        assert status == 200
        assert caps["vector_index"]["entries"] == 1
        serialized = json.dumps(embedded)
        assert secret not in serialized
        assert "provenance" not in serialized
        assert "vector" not in serialized
        assert "data_base64" not in serialized

        stored = await storage.get(EntityId("doc-a"), archive_id="legacy")
        assert stored is not None
        assert stored.rev == embedded["rev"]
        ref = stored.artifacts["embedding"]
        assert ref.content_hash == embedded["content_hash"]
        assert ref.media_type == EMBEDDING_MEDIA_TYPE
        assert ref.size == 64 * 4
        assert model_key(ref.derived_by) == "hellen.hash@1"
        assert ref.derived_by is not None
        assert ref.derived_by.plugin == "hellen.hash"
        assert ref.derived_by.version == "1"
        artifact = await storage.get_artifact(ref.content_hash)
        assert artifact is not None
        assert artifact.media_type == EMBEDDING_MEDIA_TYPE
        assert len(decode_embedding(artifact.data)) == 64

        # Missing searchable text is explicit 409 and leaves entity untouched.
        no_text_before = await storage.get(EntityId("no-text"), archive_id="legacy")
        assert no_text_before is not None
        status, missing_text = _request(
            base + "/api/v1/archives/legacy/entities/no-text/embed",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 409
        assert missing_text["code"] == "text_missing"
        no_text_after = await storage.get(EntityId("no-text"), archive_id="legacy")
        assert no_text_after is not None
        assert no_text_after.rev == no_text_before.rev
        assert "embedding" not in no_text_after.artifacts
        status, missing_axes_text = _request(
            base + "/api/v1/archives/legacy/entities/no-text/embed",
            method="POST",
            token=writer,
            payload={"axes": ["hellen.session.session_title"]},
        )
        assert status == 409
        assert missing_axes_text["code"] == "text_missing"

        # Explicit text is allowed even without searchable facets.
        status, explicit = _request(
            base + "/api/v1/archives/legacy/entities/no-text/embed",
            method="POST",
            token=writer,
            payload={"text": "explicit embedding input"},
        )
        assert status == 200
        assert explicit["dimension"] == 64
        assert explicit["entity_id"] == "no-text"

        # Axes restrict gathered searchable facets; non-searchable/invalid -> 400.
        status, axes_ok = _request(
            embed_url,
            method="POST",
            token=writer,
            payload={"axes": ["hellen.session.session_title"]},
        )
        assert status == 200
        assert axes_ok["embedding"]["dimension"] == 64
        for payload in (
            {"axes": ["hellen.session.session_cwd"]},
            {"axes": "hellen.session.session_title"},
            {"axes": [""]},
            {"axes": [" hellen.session.session_title"]},
        ):
            status, problem = _request(
                embed_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # Multiple embeddings update the live index immediately (no rebuild).
        status, embedded_b = _request(
            base + "/api/v1/archives/legacy/entities/doc-b/embed",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert embedded_b["indexed"] is True
        status, embedded_c = _request(
            base + "/api/v1/archives/legacy/entities/doc-c/embed",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert embedded_c["indexed"] is True
        status, arc_embedded = _request(
            base + "/api/v1/archives/arc-a/entities/arc-doc/embed",
            method="POST",
            token=writer_a,
            payload={"text": "arc explicit text"},
        )
        assert status == 200
        assert arc_embedded["archive_id"] == "arc-a"
        assert arc_embedded["indexed"] is True
        live_entries = _int_value(runtime.vector_index_metadata["entries"])
        assert live_entries == 5
        # Similarity works immediately after embed without rebuild.
        status, similar = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "doc-a", "k": 10},
        )
        assert status == 200
        similar_ids = [hit["id"] for hit in similar["hits"]]
        assert "doc-b" in similar_ids
        assert "doc-c" in similar_ids
        assert "doc-a" not in similar_ids
        assert similar["model"] == "hellen.hash@1"
        # Use the actual embedding vector for doc-a through entity mode artifact.
        doc_a_entity = await storage.get(EntityId("doc-a"), archive_id="legacy")
        assert doc_a_entity is not None
        doc_a_artifact = await storage.get_artifact(
            doc_a_entity.artifacts["embedding"].content_hash
        )
        assert doc_a_artifact is not None
        doc_a_vector = list(decode_embedding(doc_a_artifact.data))
        status, vector_mode = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": doc_a_vector, "model": "hellen.hash@1", "k": 10},
        )
        assert status == 200
        vector_mode_ids = [hit["id"] for hit in vector_mode["hits"]]
        assert "doc-a" in vector_mode_ids
        assert "doc-b" in vector_mode_ids
        assert "doc-c" in vector_mode_ids
        # Tombstone embedded entity is filtered from similarity despite stale entry.
        doc_c_entity = await storage.get(EntityId("doc-c"), archive_id="legacy")
        assert doc_c_entity is not None
        errors = await storage.upsert(replace(doc_c_entity, deleted_at=NOW))
        assert not errors, errors
        status, similar_after_tombstone = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "doc-a", "k": 10},
        )
        assert status == 200
        after_tombstone_ids = [hit["id"] for hit in similar_after_tombstone["hits"]]
        assert "doc-b" in after_tombstone_ids
        assert "doc-c" not in after_tombstone_ids
        # Rebuild remains available and preserves live metadata parity.
        status, rebuilt = _request(
            base + "/api/v1/vector-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert rebuilt["entries"] == 4
        assert "hellen.hash@1" in rebuilt["model_keys"]
        assert "legacy" in rebuilt["archives"]
        assert "arc-a" in rebuilt["archives"]

        # CAS stale/current expected_rev and invalid payloads.
        current = await storage.get(EntityId("doc-a"), archive_id="legacy")
        assert current is not None
        status, stale = _request(
            embed_url,
            method="POST",
            token=writer,
            payload={"expected_rev": current.rev - 1, "text": "stale update"},
        )
        assert status == 409
        assert stale["code"] == "entity_conflict"
        status, cas_ok = _request(
            embed_url + f"?expected_rev={current.rev}",
            method="POST",
            token=writer,
            payload={"text": "cas update"},
        )
        assert status == 200
        assert cas_ok["rev"] > current.rev
        status, query_stale = _request(
            embed_url + "?expected_rev=0",
            method="POST",
            token=writer,
            payload={"text": "stale query"},
        )
        assert status == 409
        assert query_stale["code"] == "entity_conflict"
        invalid_payloads: tuple[dict[str, Any], ...] = (
            {"unknown": 1},
            {"model_key": ""},
            {"model_key": "   "},
            {"model_key": 123},
            {"text": ""},
            {"text": "   "},
            {"text": 123},
            {"expected_rev": -1},
            {"expected_rev": True},
            {"expected_rev": "1"},
        )
        for payload in invalid_payloads:
            status, problem = _request(
                embed_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # Model mismatch (unknown provider) -> 409.
        status, mismatch = _request(
            embed_url,
            method="POST",
            token=writer,
            payload={"model_key": "missing.provider@1"},
        )
        assert status == 409
        assert mismatch["code"] == "model_mismatch"

        # Tombstone -> 409, missing entity/archive/reserved -> 404.
        status, tomb_problem = _request(
            base + "/api/v1/archives/legacy/entities/tomb/embed",
            method="POST",
            token=writer,
            payload={"text": "should not persist"},
        )
        assert status == 409
        assert tomb_problem["code"] == "entity_conflict"
        status, missing_entity = _request(
            base + "/api/v1/archives/legacy/entities/no-such/embed",
            method="POST",
            token=writer,
            payload={"text": "x"},
        )
        assert status == 404
        assert missing_entity["code"] == "entity_not_found"
        status, missing_archive = _request(
            base + "/api/v1/archives/no-such/entities/doc-a/embed",
            method="POST",
            token=writer,
            payload={"text": "x"},
        )
        assert status == 404
        assert missing_archive["code"] == "archive_not_found"
        status, reserved = _request(
            base + "/api/v1/archives/hellen.catalog/entities/doc-a/embed",
            method="POST",
            token=info.token,
            payload={"text": "x"},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"

        # Scope/allowlist/method.
        for token in (reader, sessions_reader):
            status, forbidden = _request(
                embed_url,
                method="POST",
                token=token,
                payload={"text": "x"},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        status, denied_archive = _request(
            embed_url,
            method="POST",
            token=writer_a,
            payload={"text": "x"},
        )
        assert status == 403
        assert denied_archive["code"] == "forbidden"
        status, method_problem = _request(
            embed_url,
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        persisted_hash = cas_ok["content_hash"]
        persisted_rev = cas_ok["rev"]
    finally:
        runtime.stop()

    reopened = Runtime(
        data_dir,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
    )
    reopened_info = await reopened.start()
    try:
        storage = reopened.archive_storage
        assert storage is not None
        reopened_entity = await storage.get(EntityId("doc-a"), archive_id="legacy")
        assert reopened_entity is not None
        assert reopened_entity.rev == persisted_rev
        assert reopened_entity.artifacts["embedding"].content_hash == persisted_hash
        assert reopened_info.vector_index["enabled"] is True
        assert _int_value(reopened_info.vector_index["entries"]) >= 3
        status, reopened_similar = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "doc-a", "k": 10},
        )
        assert status == 200
        assert "doc-b" in [hit["id"] for hit in reopened_similar["hits"]]
        # Re-embed after reopen continues from persisted rev/CAS.
        status, reopened_embed = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/entities/doc-a/embed",
            method="POST",
            token=writer,
            payload={"text": "after reopen", "expected_rev": persisted_rev},
        )
        assert status == 200
        assert reopened_embed["rev"] > persisted_rev
    finally:
        reopened.stop()


async def test_embed_custom_provider_registry_and_result_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    writer = "writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    data_dir = tmp_path / "data"
    vector_path = tmp_path / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="custom-doc",
            title="custom searchable",
        )
    finally:
        seed_runtime.stop()

    registry = EmbeddingProviderRegistry(
        providers=[CustomEmbeddingProvider(), MismatchEmbeddingProvider()]
    )
    runtime = Runtime(
        data_dir,
        vector_index_path=vector_path,
        embedding_registry=registry,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        assert "custom.embed@7" in runtime.embedding_registry.model_keys
        url = info.api_url + "/api/v1/archives/legacy/entities/custom-doc/embed"
        status, embedded = _request(
            url,
            method="POST",
            token=writer,
            payload={"model_key": "custom.embed@7"},
        )
        assert status == 200
        assert embedded["provider_id"] == "custom.embed"
        assert embedded["model_id"] == "embed"
        assert embedded["model_key"] == "custom.embed@7"
        assert embedded["dimension"] == 4
        assert embedded["media_type"] == EMBEDDING_MEDIA_TYPE
        assert embedded["size"] == 4 * 4
        assert embedded["indexed"] is True
        assert embedded["warning"] is None
        storage: Any = runtime.archive_storage
        assert storage is not None
        entity = await storage.get(EntityId("custom-doc"), archive_id="legacy")
        assert entity is not None
        ref = entity.artifacts["embedding"]
        assert model_key(ref.derived_by) == "custom.embed@7"
        assert ref.derived_by is not None
        assert ref.derived_by.plugin == "custom.embed"
        assert ref.derived_by.version == "7"

        status, mismatch = _request(
            url,
            method="POST",
            token=writer,
            payload={"model_key": "mismatch.embed@1"},
        )
        assert status == 409
        assert mismatch["code"] == "model_mismatch"
        # Failed mismatch did not overwrite stored embedding.
        unchanged = await storage.get(EntityId("custom-doc"), archive_id="legacy")
        assert unchanged is not None
        assert unchanged.artifacts["embedding"].content_hash == embedded["content_hash"]

        status, rebuilt = _request(
            info.api_url + "/api/v1/vector-index/rebuild",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert "custom.embed@7" in rebuilt["model_keys"]
        status, similar = _request(
            info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0, 0.0, 0.0], "model": "custom.embed@7"},
        )
        assert status == 200
        assert [hit["id"] for hit in similar["hits"]] == ["custom-doc"]
    finally:
        runtime.stop()


class BrokenVectorIndex:
    def upsert(self, ref: Any, vector: Any) -> None:
        raise RuntimeError("boom")

    def stats(self, archive_id: Any = None) -> Any:
        raise RuntimeError("boom")


async def test_embed_vector_index_disabled_and_error_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    writer = "writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    data_dir = tmp_path / "data"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="doc",
            title="fallback searchable text",
        )
    finally:
        seed_runtime.stop()

    # Index disabled: embedding/entity still succeed with indexed=false warning.
    disabled_runtime = Runtime(data_dir, client_tokens=client_tokens)
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_info.vector_index["enabled"] is False
        status, disabled_embed = _request(
            disabled_info.api_url + "/api/v1/archives/legacy/entities/doc/embed",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert disabled_embed["indexed"] is False
        assert disabled_embed["warning"] == "vector_index_disabled"
        storage: Any = disabled_runtime.archive_storage
        assert storage is not None
        stored = await storage.get(EntityId("doc"), archive_id="legacy")
        assert stored is not None
        assert stored.artifacts["embedding"].content_hash == disabled_embed["content_hash"]
        assert disabled_runtime.vector_index_metadata == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
    finally:
        disabled_runtime.stop()

    # Index error: upsert failure is reported as warning; entity/artifact persist.
    error_runtime = Runtime(
        data_dir,
        vector_index_path=tmp_path / "vectors.sqlite",
        client_tokens=client_tokens,
    )
    error_info = await error_runtime.start()
    try:
        api = error_runtime._api
        assert api is not None
        service = api._archives_service
        assert service is not None
        original_index = service._vector_index
        service._vector_index = BrokenVectorIndex()  # type: ignore[assignment]
        try:
            status, error_embed = _request(
                error_info.api_url + "/api/v1/archives/legacy/entities/doc/embed",
                method="POST",
                token=writer,
                payload={"text": "broken index fallback"},
            )
        finally:
            service._vector_index = original_index
        assert status == 200
        assert error_embed["indexed"] is False
        assert error_embed["warning"] is not None
        assert error_embed["warning"].startswith("vector_index_update_failed")
        assert "boom" not in error_embed["warning"]
        storage = error_runtime.archive_storage
        assert storage is not None
        stored = await storage.get(EntityId("doc"), archive_id="legacy")
        assert stored is not None
        assert stored.artifacts["embedding"].content_hash == error_embed["content_hash"]
        assert stored.rev == error_embed["rev"]
    finally:
        error_runtime.stop()
