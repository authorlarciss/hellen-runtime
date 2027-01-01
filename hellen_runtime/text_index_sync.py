"""IStorageEngine proxy that keeps the runtime text index in sync."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any, BinaryIO, cast

from hellen_axis.psi.contracts.alpha import (
    Artifact,
    ArtifactRef,
    ArtifactWrite,
    AxisDefinition,
    DomainError,
    Entity,
    EntityId,
    Query,
    QueryResult,
    ReferenceLink,
    SimilarHit,
    StorageCapability,
    StorageSchema,
)
from hellen_storage.psi.contracts.alpha import (
    EmbeddingDType,
    EmbeddingRef,
    IReferenceIndex,
    ISimilarityIndex,
    IStorageEngine,
    ITextSearchIndex,
    IVectorIndex,
)
from hellen_storage.psi.contracts.iota import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    decode_embedding,
)


class TextIndexSyncStorage(IStorageEngine, IReferenceIndex, ISimilarityIndex):
    """Best-effort text/vector index synchronization decorator around storage.

    Reads and artifact operations delegate unchanged. Successful entity
    ``upsert``/``bulk_upsert``/``delete`` writes are followed by idempotent
    index synchronization: live entities are upserted into the text index with
    the current searchable axes snapshot and into the vector index per
    embedding artifact role; tombstones/deletes remove rows/refs. Index
    failures never fail the storage operation; they are recorded as safe
    warnings in shared metadata.
    """

    def __init__(
        self,
        backend: IStorageEngine,
        *,
        text_index: Callable[[], ITextSearchIndex | None],
        metadata: dict[str, object] | None = None,
        vector_index: Callable[[], IVectorIndex | None] | None = None,
        vector_metadata: dict[str, object] | None = None,
        run_on_loop: Callable[[Coroutine[Any, Any, None]], Awaitable[Any]] | None = None,
    ) -> None:
        self._backend = backend
        self._text_index = text_index
        self._metadata = metadata
        self._vector_index = vector_index
        self._vector_metadata = vector_metadata
        self._run_on_loop = run_on_loop

    @property
    def backend(self) -> IStorageEngine:
        return self._backend

    def __getattr__(self, name: str) -> Any:
        # Delegate optional storage protocols (e.g. references_to/similar_to/
        # close/describe) without altering explicit IStorageEngine methods.
        return getattr(self._backend, name)

    async def get_schema(self) -> StorageSchema:
        return await self._backend.get_schema()

    async def set_schema(self, schema: StorageSchema) -> list[DomainError]:
        return await self._backend.set_schema(schema)

    async def add_axis(self, axis: AxisDefinition) -> list[DomainError]:
        return await self._backend.add_axis(axis)

    async def upsert(
        self,
        entity: Entity,
        *,
        expected_rev: int | None = None,
    ) -> list[DomainError]:
        errors = await self._backend.upsert(entity, expected_rev=expected_rev)
        if not errors:
            await self._sync_entities((entity,))
            await self._sync_vector_entities((entity,))
        return errors

    async def bulk_upsert(self, entities: Sequence[Entity]) -> list[DomainError]:
        batch = tuple(entities)
        errors = await self._backend.bulk_upsert(batch)
        if not errors:
            await self._sync_entities(batch)
            await self._sync_vector_entities(batch)
        return errors

    async def get(
        self,
        entity_id: EntityId,
        archive_id: str = "legacy",
    ) -> Entity | None:
        return await self._backend.get(entity_id, archive_id=archive_id)

    async def fetch_many(
        self,
        ids: Sequence[EntityId],
        archive_id: str = "legacy",
    ) -> tuple[Entity, ...]:
        return await self._backend.fetch_many(ids, archive_id=archive_id)

    async def delete(
        self,
        entity_id: EntityId,
        archive_id: str = "legacy",
    ) -> bool:
        deleted = await self._backend.delete(entity_id, archive_id=archive_id)
        if deleted:
            await self._sync_delete(entity_id, archive_id)
            await self._sync_vector_delete(entity_id, archive_id)
        return deleted

    async def exists(
        self,
        entity_id: EntityId,
        archive_id: str = "legacy",
    ) -> bool:
        return await self._backend.exists(entity_id, archive_id=archive_id)

    async def query(self, query: Query, *, archive_id: str | None = None) -> QueryResult:
        return await self._backend.query(query, archive_id=archive_id)

    async def count(self, archive_id: str | None = "legacy") -> int:
        return await self._backend.count(archive_id=archive_id)

    async def list_entities(
        self,
        include_deleted: bool = False,
        archive_id: str | None = "legacy",
    ) -> tuple[Entity, ...]:
        return await self._backend.list_entities(
            include_deleted=include_deleted,
            archive_id=archive_id,
        )

    async def put_artifact(self, artifact: Artifact) -> list[DomainError]:
        return await self._backend.put_artifact(artifact)

    async def adopt_artifact(self, reference: ArtifactRef) -> list[DomainError]:
        return await self._backend.adopt_artifact(reference)

    async def put_artifact_stream(
        self,
        stream: BinaryIO,
        media_type: str,
        *,
        size: int | None = None,
    ) -> ArtifactWrite:
        return await self._backend.put_artifact_stream(
            stream,
            media_type,
            size=size,
        )

    async def open_artifact(self, content_hash: str) -> BinaryIO | None:
        return await self._backend.open_artifact(content_hash)

    async def get_artifact(self, content_hash: str) -> Artifact | None:
        return await self._backend.get_artifact(content_hash)

    async def list_artifacts(self) -> tuple[ArtifactRef, ...]:
        return await self._backend.list_artifacts()

    async def delete_artifact(self, content_hash: str) -> list[DomainError]:
        return await self._backend.delete_artifact(content_hash)

    def capabilities(self) -> frozenset[StorageCapability]:
        return self._backend.capabilities()

    async def references_to(
        self,
        entity_id: EntityId,
        axes: Sequence[str] | None = None,
        *,
        include_deleted: bool = False,
        archive_id: str = "legacy",
    ) -> tuple[ReferenceLink, ...]:
        method = getattr(self._backend, "references_to", None)
        if not callable(method):
            return ()
        result = await method(
            entity_id,
            axes,
            include_deleted=include_deleted,
            archive_id=archive_id,
        )
        return cast(tuple[ReferenceLink, ...], result)

    async def similar_to(
        self,
        vector: Sequence[float],
        *,
        model: str,
        k: int = 10,
        min_score: float | None = None,
        where: Query | None = None,
        archive_id: str | None = "legacy",
    ) -> tuple[SimilarHit, ...]:
        method = getattr(self._backend, "similar_to", None)
        if not callable(method):
            raise AttributeError("storage backend does not implement similar_to")
        result = await method(
            vector,
            model=model,
            k=k,
            min_score=min_score,
            where=where,
            archive_id=archive_id,
        )
        return cast(tuple[SimilarHit, ...], result)

    async def _sync_entities(self, entities: Sequence[Entity]) -> None:
        index = self._text_index()
        if index is None or not entities:
            return

        async def sync() -> None:
            try:
                live = [entity for entity in entities if entity.deleted_at is None]
                axes: tuple[str, ...] | None = None
                if live:
                    schema = await self._backend.get_schema()
                    axes = tuple(axis.name for axis in schema.axes if axis.searchable)
                first_error: Exception | None = None
                for entity in entities:
                    try:
                        result: Any
                        if entity.deleted_at is not None:
                            result = index.delete(str(entity.id), str(entity.archive_id))
                        else:
                            result = index.upsert(entity, axes=axes)
                        if inspect.isawaitable(result):
                            await result
                    except Exception as error:  # noqa: BLE001 - index sync is best-effort
                        if first_error is None:
                            first_error = error
                if first_error is not None:
                    self._record_failure(first_error)
                    return
                self._refresh_metadata(index)
            except Exception as error:  # noqa: BLE001 - index sync is best-effort
                self._record_failure(error)

        try:
            if self._run_on_loop is not None:
                await self._run_on_loop(sync())
            else:
                await sync()
        except Exception as error:  # noqa: BLE001 - index sync is best-effort
            self._record_failure(error)

    async def _sync_delete(self, entity_id: EntityId | str, archive_id: str) -> None:
        index = self._text_index()
        if index is None:
            return

        async def sync() -> None:
            try:
                result = index.delete(str(entity_id), str(archive_id))
                if inspect.isawaitable(result):
                    await result
                self._refresh_metadata(index)
            except Exception as error:  # noqa: BLE001 - index sync is best-effort
                self._record_failure(error)

        try:
            if self._run_on_loop is not None:
                await self._run_on_loop(sync())
            else:
                await sync()
        except Exception as error:  # noqa: BLE001 - index sync is best-effort
            self._record_failure(error)

    def _vector_index_sync_enabled(self) -> IVectorIndex | None:
        getter = self._vector_index
        if getter is None:
            return None
        return getter()

    @staticmethod
    def _is_embedding_role(role: str) -> bool:
        return role == EMBEDDING_ROLE or role.startswith(f"{EMBEDDING_ROLE}:")

    async def _sync_vector_entities(self, entities: Sequence[Entity]) -> None:
        index = self._vector_index_sync_enabled()
        if index is None or not entities:
            return

        async def sync() -> None:
            try:
                first_error: Exception | None = None
                for entity in entities:
                    try:
                        await self._sync_vector_object(index, entity)
                    except Exception as error:  # noqa: BLE001 - best-effort
                        if first_error is None:
                            first_error = error
                if first_error is not None:
                    self._record_vector_failure(first_error)
                    return
                self._refresh_vector_metadata(index)
            except Exception as error:  # noqa: BLE001 - best-effort
                self._record_vector_failure(error)

        try:
            if self._run_on_loop is not None:
                await self._run_on_loop(sync())
            else:
                await sync()
        except Exception as error:  # noqa: BLE001 - best-effort
            self._record_vector_failure(error)

    async def _sync_vector_delete(
        self,
        entity_id: EntityId | str,
        archive_id: str,
    ) -> None:
        index = self._vector_index_sync_enabled()
        if index is None:
            return

        async def sync() -> None:
            try:
                await self._remove_vector_object_refs(
                    index,
                    archive_id=str(archive_id),
                    object_id=str(entity_id),
                )
                self._refresh_vector_metadata(index)
            except Exception as error:  # noqa: BLE001 - best-effort
                self._record_vector_failure(error)

        try:
            if self._run_on_loop is not None:
                await self._run_on_loop(sync())
            else:
                await sync()
        except Exception as error:  # noqa: BLE001 - best-effort
            self._record_vector_failure(error)

    async def _remove_vector_object_refs(
        self,
        index: IVectorIndex,
        *,
        archive_id: str,
        object_id: str,
    ) -> None:
        refs = index.list_refs(archive_id=archive_id)
        if inspect.isawaitable(refs):
            refs = await refs
        for ref in refs:
            if ref.archive_id != archive_id or ref.object_id != object_id:
                continue
            result = index.delete(ref)
            if inspect.isawaitable(result):
                await result

    async def _sync_vector_object(
        self,
        index: IVectorIndex,
        entity: Entity,
    ) -> None:
        archive_id = str(entity.archive_id)
        object_id = str(entity.id)
        # Always remove old object-bound refs first (update/remove/tombstone).
        await self._remove_vector_object_refs(
            index,
            archive_id=archive_id,
            object_id=object_id,
        )
        if entity.deleted_at is not None:
            return
        seen: set[tuple[object, ...]] = set()
        for role, reference in sorted(entity.artifacts.items()):
            if not self._is_embedding_role(str(role)):
                continue
            if reference.media_type != EMBEDDING_MEDIA_TYPE:
                # Builder uses on_error=skip for unsupported/sparse media types.
                continue
            derivation = reference.derived_by
            if derivation is None:
                continue
            artifact = await self._backend.get_artifact(reference.content_hash)
            if artifact is None:
                raise ValueError(
                    f"embedding artifact bytes are missing for {reference.content_hash!r}"
                )
            if artifact.media_type != reference.media_type:
                raise ValueError(
                    f"embedding artifact media type mismatch for {reference.content_hash!r}"
                )
            provider_id = derivation.plugin if derivation is not None else None
            key = (
                archive_id,
                object_id,
                artifact.content_hash,
                provider_id,
                derivation.plugin,
                derivation.version,
                derivation.at,
            )
            if key in seen:
                continue
            seen.add(key)
            vector = decode_embedding(artifact.data)
            ref = EmbeddingRef.from_artifact(
                artifact,
                derivation,
                source_hash=None,
                dtype=EmbeddingDType.FLOAT32,
                archive_id=archive_id,
                object_id=object_id,
                object_kind=str(entity.kind),
                provider_id=provider_id,
            )
            result = index.upsert(ref, vector)
            if inspect.isawaitable(result):
                await result

    def _refresh_vector_metadata(self, index: IVectorIndex) -> None:
        metadata = self._vector_metadata
        if metadata is None:
            return
        try:
            stats = index.stats(archive_id=None)
            entries = int(stats.count)
            models = int(stats.models)
            model_keys = [str(item) for item in stats.model_keys]
            archives = [str(item) for item in stats.archives]
        except Exception as error:  # noqa: BLE001 - metadata refresh best-effort
            self._record_vector_failure(error)
            return
        metadata["enabled"] = True
        metadata["entries"] = entries
        metadata["models"] = models
        metadata["model_keys"] = model_keys
        metadata["archives"] = archives
        metadata.pop("warning", None)

    def _record_vector_failure(self, error: Exception) -> None:
        if self._vector_metadata is not None:
            self._vector_metadata["warning"] = f"vector_index_sync_failed: {type(error).__name__}"

    def _refresh_metadata(self, index: ITextSearchIndex) -> None:
        metadata = self._metadata
        if metadata is None:
            return
        try:
            stats = index.stats(archive_id=None)
            entries = int(stats.count)
            entities = int(stats.entities)
            archives = [str(item) for item in stats.archives]
            axes = [str(item) for item in stats.axes]
        except Exception as error:  # noqa: BLE001 - metadata refresh is best-effort
            self._record_failure(error)
            return
        metadata["enabled"] = True
        metadata["entries"] = entries
        metadata["entities"] = entities
        metadata["archives"] = archives
        metadata["axes"] = axes
        metadata.pop("warning", None)

    def _record_failure(self, error: Exception) -> None:
        if self._metadata is not None:
            self._metadata["warning"] = f"text_index_sync_failed: {type(error).__name__}"


__all__ = ["TextIndexSyncStorage"]
