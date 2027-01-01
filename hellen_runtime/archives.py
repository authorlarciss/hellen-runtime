"""Runtime HTTP service over Agora ArchiveCatalog cards."""

from __future__ import annotations

import contextlib
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from urllib.parse import unquote

from hellen_agora.psi.contracts.alpha import (
    CORE_PARENT_AXIS_NAME,
    ArchiveActor,
    ArchiveScope,
    CommandContext,
    ObjectRef,
)
from hellen_agora.psi.contracts.beta import (
    ARCHIVE_CARD_KIND,
    CATALOG_ARCHIVE_ID,
    DEFAULT_ARCHIVE_ID,
    OBJECT_ID_MAX_LENGTH,
    ArchiveBundle,
    ArchiveBundleError,
    ArchiveCard,
    ArchiveCatalog,
    ArchiveCatalogConflictError,
    ArchiveCatalogError,
    ArchiveCatalogNotFoundError,
    ArchiveEngine,
    ArchiveId,
    is_reserved_archive_id,
)
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Derivation,
    EntityId,
    ReferenceValue,
)
from hellen_harness.psi.contracts.alpha import (
    HASH_MODEL_KEY,
    EmbeddingModelMismatchError,
    EmbeddingProviderNotFoundError,
    EmbeddingProviderRegistry,
    EmbeddingResult,
    EmbeddingValidationError,
)
from hellen_storage.psi.contracts.alpha import (
    EmbeddingRef,
    ISimilarityIndex,
    IStorageEngine,
    ITextSearchIndex,
    IVectorIndex,
    TextSearchHit,
    TextSearchMode,
    TextSearchQuery,
    validate_model_key,
)
from hellen_storage.psi.contracts.beta import (
    ArtifactVectorIndexBuilder,
    SqliteFtsIndex,
    TextSearchIndexBuilder,
)
from hellen_storage.psi.contracts.iota import (
    EMBEDDING_MEDIA_TYPE,
    decode_embedding,
    facet_to_data,
    make_embedding_artifact,
    model_key,
)

from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.tokens import SCOPE_ARCHIVE_READ, SCOPE_ARCHIVE_WRITE, ClientToken

_CREATE_FIELDS = frozenset(
    {
        "archive_id",
        "id",
        "title",
        "description",
        "primary_type_id",
        "type_id",
        "type",
        "type_version",
        "config_rev",
        "owner",
        "tags",
        "favorite",
        "icon",
        "color",
        "status",
        "created_at",
        "updated_at",
        "last_opened_at",
        "object_count",
        "storage_bytes",
    }
)
_MUTABLE_FIELDS = frozenset(
    {
        "title",
        "description",
        "primary_type_id",
        "type_id",
        "type",
        "type_version",
        "config_rev",
        "owner",
        "tags",
        "favorite",
        "icon",
        "color",
        "status",
        "updated_at",
        "last_opened_at",
    }
)
_SORT_FIELDS = (
    "archive_id",
    "title",
    "owner",
    "status",
    "favorite",
    "type",
    "type_version",
    "config_rev",
    "updated_at",
    "created_at",
    "last_opened_at",
    "object_count",
    "storage_bytes",
)
_FILTERS = ("owner", "status", "favorite", "type", "title")
MAX_SIMILAR_K = 100
MAX_QUERY_LIMIT = 200
MAX_TEXT_SEARCH_LIMIT = 100
MAX_TEXT_SEARCH_CANDIDATES = 10_000
MAX_HYBRID_LIMIT = 100
EMBEDDING_MEDIA_TYPE_PREFIX = "application/vnd.hellen.axis.embedding+"


class ArchiveCatalogApiError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status
        self.extra = extra or {}

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self), **self.extra}


def archive_catalog_metadata(
    session_archive_id: str = str(DEFAULT_ARCHIVE_ID),
) -> dict[str, object]:
    return {
        "enabled": True,
        "catalog_archive_id": str(CATALOG_ARCHIVE_ID),
        "reserved_archive_id": str(CATALOG_ARCHIVE_ID),
        "session_archive_id": session_archive_id,
        "archive_card_kind": str(ARCHIVE_CARD_KIND),
        "read_scope": SCOPE_ARCHIVE_READ,
        "write_scope": SCOPE_ARCHIVE_WRITE,
        "filters": list(_FILTERS),
        "sort_fields": list(_SORT_FIELDS),
        "operations": [
            "list",
            "create",
            "get",
            "update",
            "delete",
            "restore",
            "stats",
            "entities",
            "similar",
            "similarity",
            "stats_refresh",
        ],
    }


def _map_catalog_error(error: Exception) -> ArchiveCatalogApiError:
    message = str(error)
    if isinstance(error, ArchiveCatalogNotFoundError):
        return ArchiveCatalogApiError(
            message,
            code="archive_not_found",
            status=404,
        )
    if isinstance(error, ArchiveCatalogConflictError):
        code = "archive_exists" if "already exists" in message else "archive_conflict"
        return ArchiveCatalogApiError(message, code=code, status=409)
    if isinstance(error, ArchiveCatalogError):
        return ArchiveCatalogApiError(message, code="archive_conflict", status=409)
    return ArchiveCatalogApiError(message)


def _parse_expected_rev(value: object, *, required: bool = False) -> int | None:
    if value is None:
        if required:
            raise ArchiveCatalogApiError("expected_rev is required")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ArchiveCatalogApiError("expected_rev must be a non-negative integer")
    return value


def _parse_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ArchiveCatalogApiError(f"{name} must be a non-negative integer")
    return value


def _parse_bool_text(raw: object, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ArchiveCatalogApiError(f"{name} must be boolean")
    text = raw.strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ArchiveCatalogApiError(f"{name} must be boolean")


def _query_single(query: Mapping[str, list[str]], key: str) -> str | None:
    values = query.get(key)
    if not values:
        return None
    if len(values) > 1 and any(value != values[0] for value in values[1:]):
        raise ArchiveCatalogApiError(f"{key} query parameter conflicts")
    return values[0]


def _merge_alias(
    payload: Mapping[str, object],
    keys: tuple[str, ...],
    name: str,
) -> object | None:
    values: list[object] = []
    for key in keys:
        if key not in payload or payload[key] is None:
            continue
        values.append(payload[key])
    if len(values) > 1 and any(value != values[0] for value in values[1:]):
        raise ArchiveCatalogApiError(f"{'/'.join(keys)} aliases disagree")
    return values[0] if values else None


def _merge_expected_rev(
    payload: Mapping[str, object],
    query_value: str | None,
) -> object | None:
    body_value = payload.get("expected_rev")
    if query_value is None:
        return body_value
    try:
        query_rev = int(query_value)
    except ValueError as error:
        raise ArchiveCatalogApiError("expected_rev must be a non-negative integer") from error
    if body_value is not None and body_value != query_rev:
        raise ArchiveCatalogApiError("expected_rev query and body disagree")
    return body_value if body_value is not None else query_rev


def canonical_entity_ref(
    *,
    archive_id: object,
    kind: object,
    entity_id: object,
) -> str:
    """Build validated canonical ObjectRef URI for a safe entity payload."""
    try:
        ref = ObjectRef(
            archive_id=archive_id,  # type: ignore[arg-type]
            kind=kind,  # type: ignore[arg-type]
            object_id=str(entity_id),
        )
    except (TypeError, ValueError) as error:
        raise ArchiveCatalogApiError(
            f"invalid canonical entity reference: {error}",
            code="bad_request",
            status=400,
        ) from error
    return ref.to_uri()


class ArchiveCatalogService:
    """JSON-facing wrapper around Agora ArchiveCatalog."""

    def __init__(
        self,
        catalog: ArchiveCatalog,
        event_bus: RuntimeEventBus | None = None,
        *,
        storage: IStorageEngine | None = None,
        vector_index: IVectorIndex | None = None,
        text_index: ITextSearchIndex | None = None,
        embedding_registry: EmbeddingProviderRegistry | None = None,
        vector_index_metadata: dict[str, object] | None = None,
        text_index_metadata: dict[str, object] | None = None,
    ) -> None:
        self._catalog = catalog
        self._events = event_bus
        self._storage = storage
        self._vector_index = vector_index
        self._text_index = text_index
        self._embedding_registry = (
            embedding_registry if embedding_registry is not None else EmbeddingProviderRegistry()
        )
        self._vector_index_metadata = vector_index_metadata
        self._text_index_metadata = text_index_metadata

    @property
    def catalog(self) -> ArchiveCatalog:
        return self._catalog

    @property
    def vector_index(self) -> IVectorIndex | None:
        return self._vector_index

    @property
    def text_index(self) -> ITextSearchIndex | None:
        return self._text_index

    @property
    def embedding_registry(self) -> EmbeddingProviderRegistry:
        return self._embedding_registry

    def _refresh_vector_index_metadata(self) -> None:
        metadata = self._vector_index_metadata
        index = self._vector_index
        if metadata is None or index is None:
            return
        try:
            stats = index.stats(archive_id=None)
        except Exception:
            return
        metadata["enabled"] = True
        metadata["entries"] = int(stats.count)
        metadata["models"] = int(stats.models)
        metadata["model_keys"] = list(stats.model_keys)
        metadata["archives"] = list(stats.archives)

    @staticmethod
    async def _maybe_await_text_index(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def _refresh_text_index_metadata(self) -> dict[str, object]:
        metadata = self._text_index_metadata
        index = self._text_index
        if metadata is None or index is None:
            return {}
        stats = index.stats(archive_id=None)
        entries = int(stats.count)
        entities = int(stats.entities)
        archives = list(stats.archives)
        axes = list(stats.axes)
        metadata["enabled"] = True
        metadata["entries"] = entries
        metadata["entities"] = entities
        metadata["archives"] = archives
        metadata["axes"] = axes
        metadata.pop("warning", None)
        return {
            "entries": entries,
            "entities": entities,
            "archives": archives,
            "axes": axes,
        }

    def _text_index_sync_success(self, info: dict[str, object]) -> dict[str, object]:
        return {
            "enabled": True,
            "synced": True,
            "warning": None,
            "entries": info.get("entries"),
            "entities": info.get("entities"),
        }

    def _text_index_sync_failure(self, error: Exception) -> dict[str, object]:
        warning = f"text_index_sync_failed: {type(error).__name__}"
        metadata = self._text_index_metadata
        entries: object | None = None
        entities: object | None = None
        if metadata is not None:
            metadata["warning"] = warning
            entries = metadata.get("entries")
            entities = metadata.get("entities")
        return {
            "enabled": True,
            "synced": False,
            "warning": warning,
            "entries": entries,
            "entities": entities,
        }

    @staticmethod
    def _attach_index_acks(
        response: dict[str, object],
        *,
        text_ack: dict[str, object] | None = None,
        vector_ack: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if text_ack is None and vector_ack is None:
            return response
        warnings: list[str] = []
        if text_ack is not None:
            response["text_index"] = text_ack
            warning = text_ack.get("warning")
            if warning is not None:
                warnings.append(str(warning))
        if vector_ack is not None:
            response["vector_index"] = vector_ack
            warning = vector_ack.get("warning")
            if warning is not None:
                warnings.append(str(warning))
        response["warning"] = "; ".join(dict.fromkeys(warnings)) if warnings else None
        return response

    def _vector_metadata_snapshot(self) -> dict[str, object]:
        metadata = self._vector_index_metadata or {}
        raw_entries = metadata.get("entries")
        raw_models = metadata.get("models")
        raw_keys = metadata.get("model_keys")
        raw_archives = metadata.get("archives")
        return {
            "entries": (
                int(raw_entries)
                if isinstance(raw_entries, int) and not isinstance(raw_entries, bool)
                else 0
            ),
            "models": (
                int(raw_models)
                if isinstance(raw_models, int) and not isinstance(raw_models, bool)
                else 0
            ),
            "model_keys": ([str(item) for item in raw_keys] if isinstance(raw_keys, list) else []),
            "archives": (
                [str(item) for item in raw_archives] if isinstance(raw_archives, list) else []
            ),
        }

    async def _sync_vector_index_rebuild(
        self,
        storage: IStorageEngine,
    ) -> dict[str, object] | None:
        index = self._vector_index
        if index is None:
            return None
        try:
            result = await ArtifactVectorIndexBuilder(
                storage,
                on_error="skip",
            ).build_into(
                index,
                archive_id=None,
            )
            stats = result.stats
            entries = int(stats.count)
            models = int(stats.models)
            model_keys = [str(item) for item in stats.model_keys]
            archives = [str(item) for item in stats.archives]
            metadata = self._vector_index_metadata
            if metadata is not None:
                metadata["enabled"] = True
                metadata["entries"] = entries
                metadata["models"] = models
                metadata["model_keys"] = model_keys
                metadata["archives"] = archives
                metadata.pop("warning", None)
            return {
                "enabled": True,
                "synced": True,
                "warning": None,
                "entries": entries,
                "models": models,
                "model_keys": model_keys,
                "archives": archives,
            }
        except Exception as error:  # noqa: BLE001 - vector sync is best-effort
            warning = f"vector_index_sync_failed: {type(error).__name__}"
            metadata = self._vector_index_metadata
            if metadata is not None:
                metadata["warning"] = warning
            snapshot = self._vector_metadata_snapshot()
            return {
                "enabled": True,
                "synced": False,
                "warning": warning,
                "entries": snapshot["entries"],
                "models": snapshot["models"],
                "model_keys": snapshot["model_keys"],
                "archives": snapshot["archives"],
            }

    async def _sync_text_index_delete(
        self,
        archive_id: str,
        entity_id: str,
    ) -> dict[str, object] | None:
        index = self._text_index
        if index is None:
            return None
        try:
            await self._maybe_await_text_index(index.delete(entity_id, archive_id))
            return self._text_index_sync_success(self._refresh_text_index_metadata())
        except Exception as error:  # noqa: BLE001 - index sync is best-effort
            return self._text_index_sync_failure(error)

    async def _sync_text_index_restore(
        self,
        archive_id: str,
        entity_id: str,
        storage: IStorageEngine,
    ) -> dict[str, object] | None:
        index = self._text_index
        if index is None:
            return None
        try:
            live = await storage.get(EntityId(entity_id), archive_id=archive_id)
            if live is None or live.deleted_at is not None:
                raise ValueError("restored entity is not live")
            schema = await storage.get_schema()
            axes = tuple(axis.name for axis in schema.axes if axis.searchable)
            await self._maybe_await_text_index(index.upsert(live, axes=axes))
            return self._text_index_sync_success(self._refresh_text_index_metadata())
        except Exception as error:  # noqa: BLE001 - index sync is best-effort
            return self._text_index_sync_failure(error)

    async def _sync_text_index_import(
        self,
        storage: IStorageEngine,
        target: str,
        entities: Sequence[Any],
    ) -> dict[str, object] | None:
        index = self._text_index
        if index is None:
            return None
        try:
            schema = await storage.get_schema()
            axes = tuple(axis.name for axis in schema.axes if axis.searchable)
            for imported in entities:
                live = await storage.get(imported.id, archive_id=target)
                current = live if live is not None else imported
                if str(current.archive_id) != target:
                    continue
                if current.deleted_at is not None:
                    await self._maybe_await_text_index(index.delete(str(current.id), target))
                else:
                    await self._maybe_await_text_index(index.upsert(current, axes=axes))
            return self._text_index_sync_success(self._refresh_text_index_metadata())
        except Exception as error:  # noqa: BLE001 - index sync is best-effort
            return self._text_index_sync_failure(error)

    async def rebuild_text_index(self) -> tuple[dict[str, object], dict[str, object]]:
        index = self._text_index
        if index is None:
            raise ArchiveCatalogApiError(
                "text index is not enabled",
                code="text_index_disabled",
                status=409,
            )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        if not isinstance(index, SqliteFtsIndex):
            raise ArchiveCatalogApiError(
                "text index backend does not support rebuild",
                code="text_index_unavailable",
                status=503,
            )
        try:
            schema = await storage.get_schema()
            searchable_axes = tuple(axis.name for axis in schema.axes if axis.searchable)
            await TextSearchIndexBuilder(storage).build_into(
                index,
                archive_id=None,
                axes=searchable_axes,
            )
            stats = index.stats(archive_id=None)
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"text index rebuild failed: {error}",
                code="text_index_unavailable",
                status=503,
            ) from error
        metadata: dict[str, object] = {
            "enabled": True,
            "entries": int(stats.count),
            "entities": int(stats.entities),
            "archives": list(stats.archives),
            "axes": list(stats.axes),
            "backend": "sqlite",
        }
        counters: dict[str, object] = {
            "rebuilt": True,
            "entries": int(stats.count),
            "entities": int(stats.entities),
            "archives_count": len(stats.archives),
            "axes_count": len(stats.axes),
        }
        return metadata, counters

    async def search_text(
        self,
        archive_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        unknown = set(payload) - {"query", "mode", "axes", "limit", "snippet"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive text search fields: {sorted(unknown)}")
        raw_query = payload.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ArchiveCatalogApiError("query must be a non-empty string")
        query = raw_query
        raw_mode = payload.get("mode", "unicode")
        if not isinstance(raw_mode, str):
            raise ArchiveCatalogApiError("mode must be 'unicode' or 'trigram'")
        mode = raw_mode.strip().lower()
        if mode not in {"unicode", "trigram"}:
            raise ArchiveCatalogApiError("mode must be 'unicode' or 'trigram'")
        raw_axes = payload.get("axes")
        axes: tuple[str, ...] | None = None
        if raw_axes is not None:
            if not isinstance(raw_axes, list):
                raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
            normalized: list[str] = []
            for item in raw_axes:
                if not isinstance(item, str) or not item.strip():
                    raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
                if item not in normalized:
                    normalized.append(item)
            axes = tuple(normalized)
        raw_limit = payload.get("limit", 50)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
            raise ArchiveCatalogApiError("limit must be a positive integer")
        limit = min(raw_limit, MAX_TEXT_SEARCH_LIMIT)
        raw_snippet = payload.get("snippet", False)
        if not isinstance(raw_snippet, bool):
            raise ArchiveCatalogApiError("snippet must be a boolean")
        snippet = raw_snippet
        index = self._text_index
        if index is None:
            raise ArchiveCatalogApiError(
                "text index is not enabled",
                code="text_index_disabled",
                status=409,
            )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            all_entities = await scoped.list(include_deleted=True)
            if not all_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            visible_entities = [entity for entity in all_entities if entity.deleted_at is None]
            schema = await storage.get_schema()
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"text search storage unavailable: {error}",
                code="archives_unavailable",
                status=503,
            ) from error
        visible_ids = {str(entity.id) for entity in visible_entities}
        searchable_axes = {axis.name for axis in schema.axes if axis.searchable}
        candidate_limit = max(limit, 50)
        best_hits: dict[tuple[str, str], tuple[float, TextSearchHit]] = {}
        while True:
            plan = TextSearchQuery(
                query=query,
                archive_id=scope,
                limit=candidate_limit,
                axes=axes,
                mode=TextSearchMode(mode),
                snippet=snippet,
            )
            try:
                raw_hits = index.search(plan)
            except (TypeError, ValueError) as error:
                raise ArchiveCatalogApiError(
                    f"text search failed: {error}",
                    code="text_index_unavailable",
                    status=503,
                ) from error
            best_hits = {}
            for hit in raw_hits:
                entity_id = str(hit.entity_id)
                if hit.archive_id != scope:
                    continue
                if entity_id not in visible_ids:
                    continue
                if hit.axis not in searchable_axes:
                    continue
                score = float(hit.score)
                key = (hit.archive_id, entity_id)
                existing = best_hits.get(key)
                if (
                    existing is None
                    or score > existing[0]
                    or (
                        score == existing[0]
                        and (hit.axis, hit.text) < (existing[1].axis, existing[1].text)
                    )
                ):
                    best_hits[key] = (score, hit)
            if (
                len(best_hits) >= limit
                or len(raw_hits) < candidate_limit
                or candidate_limit >= MAX_TEXT_SEARCH_CANDIDATES
            ):
                break
            candidate_limit = min(
                candidate_limit * 4,
                MAX_TEXT_SEARCH_CANDIDATES,
            )
        ordered = sorted(
            best_hits.values(),
            key=lambda item: (
                -item[0],
                item[1].archive_id,
                str(item[1].entity_id),
                item[1].axis,
                item[1].text,
            ),
        )
        hits = [
            {
                "id": str(hit.entity_id),
                "archive_id": hit.archive_id,
                "axis": hit.axis,
                "text": hit.text,
                "score": float(hit.score),
                "snippet": hit.snippet,
            }
            for _, hit in ordered[:limit]
        ]
        return {
            "archive_id": scope,
            "query": query,
            "mode": mode,
            "axes": list(axes) if axes is not None else None,
            "limit": limit,
            "snippet": snippet,
            "hits": hits,
            "count": len(hits),
        }

    async def embed_entity(
        self,
        archive_id: str,
        entity_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        resolved_entity_id = self._validate_entity_id(entity_id)
        body = payload or {}
        if not isinstance(body, Mapping):
            raise ArchiveCatalogApiError("request body must be a JSON object")
        unknown = set(body) - {"model_key", "axes", "text", "expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown entity embed fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        raw_model_key = body.get("model_key", HASH_MODEL_KEY)
        if not isinstance(raw_model_key, str) or not raw_model_key.strip():
            raise ArchiveCatalogApiError("model_key must be a non-empty string")
        model_key_value = raw_model_key
        raw_axes = body.get("axes")
        axes_requested: tuple[str, ...] | None = None
        if raw_axes is not None:
            if not isinstance(raw_axes, list):
                raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
            normalized_axes: list[str] = []
            for item in raw_axes:
                if not isinstance(item, str) or not item.strip():
                    raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
                if item != item.strip():
                    raise ArchiveCatalogApiError("axes must not have surrounding whitespace")
                if item not in normalized_axes:
                    normalized_axes.append(item)
            axes_requested = tuple(normalized_axes)
        raw_text = body.get("text")
        explicit_text: str | None = None
        if raw_text is not None:
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ArchiveCatalogApiError("text must be a non-empty string")
            explicit_text = raw_text
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        context = CommandContext(
            actor=ArchiveActor.USER,
            scopes=frozenset({ArchiveScope.WRITE}),
        )
        try:
            await scoped.sync_manifests()
            all_entities = await scoped.list(include_deleted=True)
            if not all_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            matching = [entity for entity in all_entities if str(entity.id) == resolved_entity_id]
            if not matching:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            target = matching[0]
            if target.deleted_at is not None:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} is a tombstone",
                    code="entity_conflict",
                    status=409,
                )
            if expected_rev is not None and target.rev != expected_rev:
                raise ArchiveCatalogApiError(
                    f"rev conflict for entity {resolved_entity_id!r}: "
                    f"expected {expected_rev}, current {target.rev}",
                    code="entity_conflict",
                    status=409,
                )
            schema = await storage.get_schema()
            searchable_axes = tuple(axis.name for axis in schema.axes if axis.searchable)
            if axes_requested is not None:
                unknown_axes = [axis for axis in axes_requested if axis not in set(searchable_axes)]
                if unknown_axes:
                    raise ArchiveCatalogApiError(
                        f"axes must be searchable text axes: {unknown_axes}"
                    )
            if explicit_text is None:
                gather_axes = axes_requested if axes_requested is not None else searchable_axes
                chunks: list[str] = []
                for axis in gather_axes:
                    for value in target.facets.get(axis, ()):
                        raw_value = getattr(value, "value", None)
                        if (
                            isinstance(raw_value, str)
                            and raw_value.strip()
                            and raw_value not in chunks
                        ):
                            chunks.append(raw_value)
                if not chunks:
                    raise ArchiveCatalogApiError(
                        f"entity {resolved_entity_id!r} has no searchable text; "
                        "pass text or add searchable facets",
                        code="text_missing",
                        status=409,
                    )
                embed_text = "\n".join(chunks)
            else:
                embed_text = explicit_text
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        registry = self._embedding_registry
        try:
            provider = registry.get(model_key_value)
        except EmbeddingProviderNotFoundError as error:
            raise ArchiveCatalogApiError(
                f"embedding model mismatch: {error}",
                code="model_mismatch",
                status=409,
            ) from error
        except EmbeddingValidationError as error:
            raise ArchiveCatalogApiError(str(error)) from error
        try:
            result = await provider.embed([embed_text], model_key=model_key_value)
        except EmbeddingModelMismatchError as error:
            raise ArchiveCatalogApiError(
                str(error),
                code="model_mismatch",
                status=409,
            ) from error
        except EmbeddingValidationError as error:
            raise ArchiveCatalogApiError(
                str(error),
                code="invalid_embedding",
                status=400,
            ) from error
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"embedding failed: {error}",
                code="embedding_unavailable",
                status=503,
            ) from error
        if not isinstance(result, EmbeddingResult):
            raise ArchiveCatalogApiError(
                "embedding provider returned an invalid result",
                code="invalid_embedding",
                status=400,
            )
        if result.model_key != model_key_value:
            raise ArchiveCatalogApiError(
                f"embedding result model {result.model_key!r} does not match "
                f"requested model {model_key_value!r}",
                code="model_mismatch",
                status=409,
            )
        vector = result.vector
        if vector is None or result.dimension != len(vector) or not vector:
            raise ArchiveCatalogApiError(
                "embedding provider returned an invalid vector",
                code="invalid_embedding",
                status=400,
            )
        if not any(float(value) != 0.0 for value in vector):
            raise ArchiveCatalogApiError(
                "embedding vector must be non-zero",
                code="invalid_embedding",
                status=400,
            )
        provider_spec = getattr(provider, "spec", None)
        provider_id = result.provider_id or getattr(provider_spec, "provider_id", "")
        model_id = result.model_id or getattr(provider_spec, "model_id", "")
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise ArchiveCatalogApiError(
                "embedding provider did not expose provider_id",
                code="invalid_embedding",
                status=400,
            )
        provider_id = provider_id.strip()
        if "@" in model_key_value:
            prefix, version = model_key_value.rsplit("@", 1)
            if prefix != provider_id or not version.strip():
                raise ArchiveCatalogApiError(
                    f"embedding provider {provider_id!r} does not match model "
                    f"key {model_key_value!r}",
                    code="model_mismatch",
                    status=409,
                )
            derived_version = version
        else:
            derived_version = (
                str(model_id).strip() if isinstance(model_id, str) and model_id.strip() else "1"
            )
        derivation = Derivation(
            plugin=provider_id,
            version=derived_version,
            at=datetime.now(UTC),
        )
        artifact = make_embedding_artifact(vector)
        try:
            artifact_errors = await storage.put_artifact(artifact)
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"cannot store embedding artifact: {error}",
                code="embedding_store_failed",
                status=503,
            ) from error
        if artifact_errors:
            raise ArchiveCatalogApiError(
                "cannot store embedding artifact",
                code="embedding_store_failed",
                status=503,
            )
        reference = ArtifactRef(
            content_hash=artifact.content_hash,
            media_type=artifact.media_type,
            size=artifact.size,
            derived_by=derivation,
        )
        updated_entity = replace(
            target,
            artifacts={**target.artifacts, "embedding": reference},
        )
        cas_expected = expected_rev if expected_rev is not None else target.rev
        try:
            put_errors = await scoped.put(
                updated_entity,
                context,
                expected_rev=cas_expected,
            )
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"cannot update entity embedding: {error}",
                code="entity_conflict",
                status=409,
            ) from error
        if put_errors:
            detail = "; ".join(str(getattr(error, "detail", error)) for error in put_errors)
            raise ArchiveCatalogApiError(
                detail or "cannot update entity embedding",
                code="entity_conflict",
                status=409,
            )
        updated = await scoped.get(EntityId(resolved_entity_id))
        if updated is None:
            raise ArchiveCatalogApiError(
                f"entity {resolved_entity_id!r} not found after embed update",
                code="entity_conflict",
                status=409,
            )
        indexed = False
        warning: str | None = None
        index = self._vector_index
        if index is None:
            warning = "vector_index_disabled"
        else:
            try:
                embedding_ref = EmbeddingRef.from_artifact(
                    artifact,
                    derivation,
                    archive_id=scope,
                    object_id=resolved_entity_id,
                    object_kind=str(updated.kind),
                    provider_id=provider_id,
                    normalized=bool(getattr(result, "normalized", False)),
                )
                index.upsert(embedding_ref, vector)
                indexed = True
                self._refresh_vector_index_metadata()
            except Exception as error:
                warning = f"vector_index_update_failed: {type(error).__name__}"
        dimension = len(vector)
        ref_payload: dict[str, object] = {
            "content_hash": reference.content_hash,
            "media_type": reference.media_type,
            "size": reference.size,
            "provider_id": provider_id,
            "model_id": str(model_id) if model_id else None,
            "model_key": model_key_value,
            "dimension": dimension,
        }
        return {
            "archive_id": scope,
            "id": resolved_entity_id,
            "entity_id": resolved_entity_id,
            "kind": str(updated.kind),
            "rev": updated.rev,
            "role": "embedding",
            "content_hash": reference.content_hash,
            "media_type": reference.media_type,
            "size": reference.size,
            "provider_id": provider_id,
            "model_id": str(model_id) if model_id else None,
            "model_key": model_key_value,
            "dimension": dimension,
            "entity": self._entity_payload(updated),
            "ref": ref_payload,
            "embedding": {**ref_payload, "role": "embedding"},
            "indexed": indexed,
            "warning": warning,
        }

    async def hybrid_search(
        self,
        archive_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        allowed = {
            "query",
            "text_mode",
            "mode",
            "axes",
            "limit",
            "k",
            "snippet",
            "rrf_k",
            "weight",
            "text_weight",
            "vector_weight",
            "entity_id",
            "vector",
            "model",
            "exclude_source",
            "min_score",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive hybrid search fields: {sorted(unknown)}")
        raw_query = payload.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ArchiveCatalogApiError("query must be a non-empty string")
        query = raw_query
        has_text_mode = "text_mode" in payload
        has_mode_alias = "mode" in payload
        if has_text_mode and has_mode_alias:
            raw_text_mode = payload["text_mode"]
            raw_mode_alias = payload["mode"]
            if not isinstance(raw_text_mode, str) or not isinstance(raw_mode_alias, str):
                raise ArchiveCatalogApiError("text_mode must be 'unicode' or 'trigram'")
            if raw_text_mode.strip().lower() != raw_mode_alias.strip().lower():
                raise ArchiveCatalogApiError("text_mode and mode disagree")
        raw_mode = payload.get(
            "text_mode",
            payload.get("mode", "unicode"),
        )
        if not isinstance(raw_mode, str):
            raise ArchiveCatalogApiError("text_mode must be 'unicode' or 'trigram'")
        text_mode = raw_mode.strip().lower()
        if text_mode not in {"unicode", "trigram"}:
            raise ArchiveCatalogApiError("text_mode must be 'unicode' or 'trigram'")
        raw_axes = payload.get("axes")
        axes: tuple[str, ...] | None = None
        if raw_axes is not None:
            if not isinstance(raw_axes, list):
                raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
            normalized_axes: list[str] = []
            for item in raw_axes:
                if not isinstance(item, str) or not item.strip():
                    raise ArchiveCatalogApiError("axes must be a list of non-empty axis names")
                if item not in normalized_axes:
                    normalized_axes.append(item)
            axes = tuple(normalized_axes)
        if "limit" in payload and "k" in payload:
            raw_limit_candidate = payload["limit"]
            raw_k_candidate = payload["k"]
            if raw_limit_candidate != raw_k_candidate:
                raise ArchiveCatalogApiError("limit and k disagree")
        raw_limit = payload.get("limit", payload.get("k", 10))
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
            raise ArchiveCatalogApiError("limit must be a positive integer")
        limit = min(raw_limit, MAX_HYBRID_LIMIT)
        raw_snippet = payload.get("snippet", False)
        if not isinstance(raw_snippet, bool):
            raise ArchiveCatalogApiError("snippet must be a boolean")
        snippet = raw_snippet
        raw_rrf_k = payload.get("rrf_k", 60)
        if isinstance(raw_rrf_k, bool) or not isinstance(raw_rrf_k, int) or raw_rrf_k < 0:
            raise ArchiveCatalogApiError("rrf_k must be a non-negative integer")
        rrf_k = raw_rrf_k

        def parse_weight(value: object, name: str) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ArchiveCatalogApiError(f"{name} must be a non-negative finite number")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ArchiveCatalogApiError(f"{name} must be a non-negative finite number")
            return numeric

        global_weight = 1.0
        text_weight = 1.0
        vector_weight = 1.0
        if "weight" in payload:
            raw_weight = payload["weight"]
            if isinstance(raw_weight, Mapping):
                weight_unknown = set(raw_weight) - {"text", "vector"}
                if weight_unknown:
                    raise ArchiveCatalogApiError(
                        f"unknown weight fields: {sorted(str(key) for key in weight_unknown)}"
                    )
                if "text" in raw_weight:
                    text_weight = parse_weight(raw_weight["text"], "weight.text")
                if "vector" in raw_weight:
                    vector_weight = parse_weight(raw_weight["vector"], "weight.vector")
            else:
                global_weight = parse_weight(raw_weight, "weight")
        if "text_weight" in payload:
            text_weight = parse_weight(payload["text_weight"], "text_weight")
        if "vector_weight" in payload:
            vector_weight = parse_weight(payload["vector_weight"], "vector_weight")
        effective_text_weight = global_weight * text_weight
        effective_vector_weight = global_weight * vector_weight

        has_entity = "entity_id" in payload
        has_vector = "vector" in payload
        if has_entity and has_vector:
            raise ArchiveCatalogApiError("pass either entity_id or vector, not both")
        text_index = self._text_index
        if text_index is None:
            raise ArchiveCatalogApiError(
                "text index is not enabled",
                code="text_index_disabled",
                status=409,
            )
        vector_index = self._vector_index
        if vector_index is None:
            raise ArchiveCatalogApiError(
                "vector index is not enabled",
                code="vector_index_disabled",
                status=409,
            )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            all_entities = await scoped.list(include_deleted=True)
            if not all_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        visible_ids = {str(entity.id) for entity in all_entities if entity.deleted_at is None}
        candidate_limit = MAX_HYBRID_LIMIT
        text_payload: dict[str, object] = {
            "query": query,
            "mode": text_mode,
            "limit": candidate_limit,
            "snippet": snippet,
        }
        if axes is not None:
            text_payload["axes"] = list(axes)
        text_result = await self.search_text(archive_id, text_payload)
        raw_text_hits = text_result["hits"]
        assert isinstance(raw_text_hits, list)
        text_hits = [
            hit
            for hit in raw_text_hits
            if isinstance(hit, dict)
            and str(hit.get("id")) in visible_ids
            and hit.get("archive_id") == scope
        ]
        vector_hits: list[dict[str, object]] = []
        if has_entity or has_vector:
            vector_payload: dict[str, object] = {"k": candidate_limit}
            if has_entity:
                vector_payload["entity_id"] = payload.get("entity_id")
                if "model" in payload:
                    vector_payload["model"] = payload["model"]
                raw_exclude = payload.get("exclude_source", True)
                if not isinstance(raw_exclude, bool):
                    raise ArchiveCatalogApiError("exclude_source must be a boolean")
                vector_payload["exclude_source"] = raw_exclude
            else:
                vector_payload["vector"] = payload.get("vector")
                if "model" in payload:
                    vector_payload["model"] = payload["model"]
            if "min_score" in payload:
                vector_payload["min_score"] = payload["min_score"]
            vector_result = await self.similar_archive(archive_id, vector_payload)
            raw_vector_hits = vector_result["hits"]
            assert isinstance(raw_vector_hits, list)
            vector_hits = [
                hit
                for hit in raw_vector_hits
                if isinstance(hit, dict)
                and str(hit.get("id")) in visible_ids
                and hit.get("archive_id") == scope
            ]
        fused: dict[tuple[str, str], dict[str, object]] = {}
        for rank, hit in enumerate(text_hits, start=1):
            entity_id = str(hit["id"])
            archive = str(hit["archive_id"])
            contribution = effective_text_weight / (rrf_k + rank)
            key = (archive, entity_id)
            entry = fused.setdefault(
                key,
                {
                    "id": entity_id,
                    "archive_id": archive,
                    "text_score": 0.0,
                    "vector_score": 0.0,
                    "sources": [],
                    "snippet": hit.get("snippet"),
                },
            )
            current_text_score = entry["text_score"]
            assert isinstance(current_text_score, (int, float)) and not isinstance(
                current_text_score, bool
            )
            entry["text_score"] = float(current_text_score) + contribution
            sources = entry["sources"]
            assert isinstance(sources, list)
            if "text" not in sources:
                sources.append("text")
        for rank, hit in enumerate(vector_hits, start=1):
            entity_id = str(hit["id"])
            archive = str(hit["archive_id"])
            contribution = effective_vector_weight / (rrf_k + rank)
            key = (archive, entity_id)
            entry = fused.setdefault(
                key,
                {
                    "id": entity_id,
                    "archive_id": archive,
                    "text_score": 0.0,
                    "vector_score": 0.0,
                    "sources": [],
                    "snippet": None,
                },
            )
            current_vector_score = entry["vector_score"]
            assert isinstance(current_vector_score, (int, float)) and not isinstance(
                current_vector_score, bool
            )
            entry["vector_score"] = float(current_vector_score) + contribution
            sources = entry["sources"]
            assert isinstance(sources, list)
            if "vector" not in sources:
                sources.append("vector")
        combined: list[dict[str, object]] = []
        for entry in fused.values():
            raw_text_score = entry["text_score"]
            raw_vector_score = entry["vector_score"]
            assert isinstance(raw_text_score, (int, float)) and not isinstance(raw_text_score, bool)
            assert isinstance(raw_vector_score, (int, float)) and not isinstance(
                raw_vector_score, bool
            )
            text_score = float(raw_text_score)
            vector_score = float(raw_vector_score)
            combined.append(
                {
                    "id": entry["id"],
                    "archive_id": entry["archive_id"],
                    "score": text_score + vector_score,
                    "text_score": text_score,
                    "vector_score": vector_score,
                    "sources": list(entry["sources"]) if isinstance(entry["sources"], list) else [],
                    "snippet": entry["snippet"],
                }
            )

        def combined_sort_key(item: dict[str, object]) -> tuple[float, str, str]:
            raw_score = item["score"]
            assert isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
            return (-float(raw_score), str(item["archive_id"]), str(item["id"]))

        combined.sort(key=combined_sort_key)
        hits = combined[:limit]
        return {
            "archive_id": scope,
            "query": query,
            "mode": text_mode,
            "axes": list(axes) if axes is not None else None,
            "limit": limit,
            "k": limit,
            "snippet": snippet,
            "rrf_k": rrf_k,
            "text_weight": effective_text_weight,
            "vector_weight": effective_vector_weight,
            "weights": {
                "text": effective_text_weight,
                "vector": effective_vector_weight,
            },
            "hits": hits,
            "count": len(hits),
        }

    async def rebuild_vector_index(self) -> tuple[dict[str, object], dict[str, object]]:
        index = self._vector_index
        if index is None:
            raise ArchiveCatalogApiError(
                "vector index is not enabled",
                code="vector_index_disabled",
                status=409,
            )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        try:
            result = await ArtifactVectorIndexBuilder(storage).build_into(
                index,
                archive_id=None,
                on_error="skip",
            )
            stats = result.stats
        except Exception as error:
            raise ArchiveCatalogApiError(
                f"vector index rebuild failed: {error}",
                code="vector_index_unavailable",
                status=503,
            ) from error
        backend = "sqlite"
        if self._vector_index_metadata is not None:
            configured_backend = self._vector_index_metadata.get("backend")
            if isinstance(configured_backend, str) and configured_backend:
                backend = configured_backend
            elif "Hnsw" in type(index).__name__:
                backend = "hnsw"
        elif "Hnsw" in type(index).__name__:
            backend = "hnsw"
        metadata: dict[str, object] = {
            "enabled": True,
            "entries": int(stats.count),
            "models": int(stats.models),
            "model_keys": list(stats.model_keys),
            "archives": list(stats.archives),
            "backend": backend,
        }
        counters: dict[str, object] = {
            "rebuilt": True,
            "scanned": int(result.scanned),
            "indexed": int(result.indexed),
            "skipped": int(result.skipped_count),
            "skipped_count": int(result.skipped_count),
            "warnings": len(result.warnings),
            "warnings_count": len(result.warnings),
        }
        return metadata, counters

    @staticmethod
    def _event_payload(card: ArchiveCard, rev: int) -> dict[str, object]:
        return {
            "archive_id": str(card.archive_id),
            "title": card.title,
            "type_id": card.primary_type_id,
            "status": str(card.status),
            "owner": card.owner,
            "favorite": card.favorite,
            "rev": rev,
            "object_count": card.object_count,
            "storage_bytes": card.storage_bytes,
        }

    async def _emit_card_event(
        self,
        event_type: str,
        card: ArchiveCard,
        rev: int,
    ) -> None:
        if self._events is not None:
            await self._events.publish(
                event_type,
                self._event_payload(card, rev),
            )

    @staticmethod
    def _card_payload(card: ArchiveCard, rev: int) -> dict[str, object]:
        payload = dict(card.to_dict())
        payload["type_id"] = card.primary_type_id
        payload["rev"] = rev
        return payload

    @classmethod
    def _card_response(cls, card: ArchiveCard, rev: int) -> dict[str, object]:
        payload = cls._card_payload(card, rev)
        return {
            **payload,
            "card": dict(payload),
            "archive": dict(payload),
        }

    @staticmethod
    def _entity_updated_at(entity: Any) -> str:
        for axis, values in entity.facets.items():
            if axis.endswith("updated_at"):
                for value in values:
                    if hasattr(value, "value") and isinstance(value.value, (int, float)):
                        return (
                            datetime.fromtimestamp(value.value / 1000, tz=UTC)
                            .isoformat()
                            .replace("+00:00", "Z")
                        )
        return str(entity.provenance.at.isoformat())

    @staticmethod
    def _entity_updated_sort_value(entity: Any) -> float:
        for axis, values in entity.facets.items():
            if not axis.endswith("updated_at"):
                continue
            for value in values:
                raw = getattr(value, "value", None)
                if (
                    isinstance(raw, (int, float))
                    and not isinstance(raw, bool)
                    and math.isfinite(float(raw))
                ):
                    return float(raw) / 1000.0
        provenance = getattr(entity, "provenance", None)
        at = getattr(provenance, "at", None)
        if at is not None:
            try:
                return float(at.timestamp())
            except (TypeError, ValueError, OSError):
                pass
        return 0.0

    @classmethod
    def _entity_payload(cls, entity: Any) -> dict[str, object]:
        canonical_ref = canonical_entity_ref(
            archive_id=entity.archive_id,
            kind=entity.kind,
            entity_id=entity.id,
        )
        facets = {
            axis: [facet_to_data(value) for value in values]
            for axis, values in sorted(entity.facets.items())
        }
        return {
            "id": str(entity.id),
            "kind": str(entity.kind),
            "archive_id": entity.archive_id,
            "rev": entity.rev,
            "deleted": entity.deleted_at is not None,
            "updated_at": cls._entity_updated_at(entity),
            "facets": facets,
            "object_ref": canonical_ref,
            "ref": canonical_ref,
        }

    @staticmethod
    def _canonical_reference_payload(
        *,
        archive_id: str,
        kind: str,
        entity_id: str,
    ) -> dict[str, object]:
        canonical = canonical_entity_ref(
            archive_id=archive_id,
            kind=kind,
            entity_id=entity_id,
        )
        return {
            "id": entity_id,
            "kind": kind,
            "archive_id": archive_id,
            "object_ref": canonical,
            "ref": canonical,
        }

    async def cross_archive_query(
        self,
        payload: Mapping[str, object] | None = None,
        *,
        allowed_archive_ids: frozenset[str] | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        if not isinstance(body, Mapping):
            raise ArchiveCatalogApiError("query body must be a JSON object")
        allowed_fields = {
            "archives",
            "kind",
            "q",
            "include_deleted",
            "limit",
            "offset",
        }
        unknown = set(body) - allowed_fields
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive query fields: {sorted(unknown)}")
        raw_archives = body.get("archives")
        if not isinstance(raw_archives, list) or not raw_archives:
            raise ArchiveCatalogApiError("archives must be a non-empty list of archive ids")
        archives: list[str] = []
        seen_archives: set[str] = set()
        for raw in raw_archives:
            if not isinstance(raw, str) or not raw.strip():
                raise ArchiveCatalogApiError("archives must contain non-empty archive id strings")
            try:
                parsed_archive = ArchiveId.parse(raw)
            except (TypeError, ValueError) as error:
                raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
            archive = str(parsed_archive)
            if archive not in seen_archives:
                seen_archives.add(archive)
                archives.append(archive)
        for archive in archives:
            parsed_archive = ArchiveId.parse(archive)
            if is_reserved_archive_id(parsed_archive):
                raise ArchiveCatalogApiError(
                    f"archive {archive!r} is reserved for the system catalog; "
                    "use /api/v1/archives for cards",
                    code="archive_not_found",
                    status=404,
                )
            if allowed_archive_ids is not None and archive not in allowed_archive_ids:
                raise ArchiveCatalogApiError(
                    f"archive {archive!r} is not allowed for this token",
                    code="forbidden",
                    status=403,
                )
        raw_kind = body.get("kind")
        kind: str | None = None
        if raw_kind is not None:
            if not isinstance(raw_kind, str) or not raw_kind.strip():
                raise ArchiveCatalogApiError("kind must be a non-empty string")
            kind = raw_kind.strip()
        raw_q = body.get("q")
        q: str | None = None
        if raw_q is not None:
            if not isinstance(raw_q, str):
                raise ArchiveCatalogApiError("q must be a string")
            if raw_q.strip():
                q = raw_q
        raw_include_deleted = body.get("include_deleted", False)
        if not isinstance(raw_include_deleted, bool):
            raise ArchiveCatalogApiError("include_deleted must be a boolean")
        include_deleted = raw_include_deleted
        raw_limit = body.get("limit", 50)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
            raise ArchiveCatalogApiError("limit must be a positive integer")
        limit = min(raw_limit, MAX_QUERY_LIMIT)
        raw_offset = body.get("offset", 0)
        if isinstance(raw_offset, bool) or not isinstance(raw_offset, int) or raw_offset < 0:
            raise ArchiveCatalogApiError("offset must be a non-negative integer")
        offset = raw_offset
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        collected: list[tuple[str, str, Any]] = []
        try:
            for archive in archives:
                scoped = ArchiveEngine(
                    catalog_engine.registry,
                    catalog_engine.storage,
                    clock=catalog_engine.clock,
                    archive_id=archive,
                )
                await scoped.sync_manifests()
                all_entities = await scoped.list(include_deleted=True)
                if not all_entities:
                    card_entry = await self._catalog.get_with_rev(archive)
                    if card_entry is None:
                        raise ArchiveCatalogApiError(
                            f"archive {archive!r} not found",
                            code="archive_not_found",
                            status=404,
                        )
                kinds: set[str] | None = None
                if kind is not None:
                    if "." in kind:
                        kinds = {kind}
                    else:
                        kinds = {
                            manifest.canonical_kind(local)
                            for manifest in scoped.types
                            for local in manifest.object_kinds
                            if local == kind
                        } or {kind}
                for entity in all_entities:
                    if not include_deleted and entity.deleted_at is not None:
                        continue
                    if kinds is not None and str(entity.kind) not in kinds:
                        continue
                    if q is not None and not self._entity_matches_query(entity, q):
                        continue
                    collected.append((archive, str(entity.id), entity))
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        collected.sort(key=lambda item: (item[0], item[1]))
        total = len(collected)
        page = collected[offset : offset + limit]
        items = [self._entity_payload(entity) for _, _, entity in page]
        return {
            "archives": archives,
            "items": items,
            "entities": items,
            "count": len(items),
            "total": total,
            "limit": limit,
            "offset": offset,
            "include_deleted": include_deleted,
            "kind": kind,
            "q": q,
        }

    @staticmethod
    def _graph_archive_allowed(
        archive_id: str,
        allowed_archive_ids: frozenset[str] | None,
    ) -> bool:
        try:
            parsed = ArchiveId.parse(archive_id)
        except (TypeError, ValueError):
            return False
        if is_reserved_archive_id(parsed):
            return False
        if allowed_archive_ids is None:
            return True
        return str(parsed) in allowed_archive_ids

    def _graph_entity_payload(
        self,
        entity: Any,
        allowed_archive_ids: frozenset[str] | None,
    ) -> dict[str, object]:
        payload = self._entity_payload(entity)
        if allowed_archive_ids is None:
            return payload
        facets = payload.get("facets")
        if not isinstance(facets, dict):
            return payload
        core_parents = facets.get(CORE_PARENT_AXIS_NAME)
        if not isinstance(core_parents, list):
            return payload
        filtered: list[object] = []
        for item in core_parents:
            if isinstance(item, dict) and item.get("kind") == "reference":
                ref_archive = item.get("archive_id") or str(entity.archive_id)
                if not self._graph_archive_allowed(
                    str(ref_archive),
                    allowed_archive_ids,
                ):
                    continue
            filtered.append(item)
        if filtered:
            facets[CORE_PARENT_AXIS_NAME] = filtered
        else:
            facets.pop(CORE_PARENT_AXIS_NAME, None)
        return payload

    async def entity_graph(
        self,
        archive_id: str,
        entity_id: str,
        *,
        allowed_archive_ids: frozenset[str] | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        resolved_entity_id = self._validate_entity_id(entity_id)
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            archive_entities = await scoped.list(include_deleted=True)
            if not archive_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            source = await scoped.get(EntityId(resolved_entity_id))
            if source is None:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            entity_cache: dict[tuple[str, str], Any] = {}

            async def fetch_entity(archive_id: str, entity_id: str) -> Any:
                key = (archive_id, entity_id)
                if key in entity_cache:
                    return entity_cache[key]
                try:
                    entity = await storage.get(
                        EntityId(entity_id),
                        archive_id=archive_id,
                    )
                except Exception:
                    entity = None
                if entity is not None and (
                    entity.deleted_at is not None
                    or str(entity.id) != entity_id
                    or str(entity.archive_id) != archive_id
                ):
                    entity = None
                entity_cache[key] = entity
                return entity

            parent_payloads: list[dict[str, object]] = []
            seen_parents: set[tuple[str, str]] = set()
            for value in source.facets.get(CORE_PARENT_AXIS_NAME, ()):
                if not isinstance(value, ReferenceValue):
                    continue
                parent_entity_id = str(value.target)
                parent_archive = str(value.archive_id) if value.archive_id else scope
                key = (parent_archive, parent_entity_id)
                if key in seen_parents:
                    continue
                seen_parents.add(key)
                if not self._graph_archive_allowed(
                    parent_archive,
                    allowed_archive_ids,
                ):
                    continue
                parent_entity = await fetch_entity(parent_archive, parent_entity_id)
                if parent_entity is None:
                    continue
                parent_payloads.append(
                    self._canonical_reference_payload(
                        archive_id=parent_archive,
                        kind=str(parent_entity.kind),
                        entity_id=parent_entity_id,
                    )
                )
            parent_payloads.sort(key=lambda item: (str(item["archive_id"]), str(item["id"])))
            storage_any: Any = storage
            references_to = getattr(storage_any, "references_to", None)
            links = (
                await references_to(
                    EntityId(resolved_entity_id),
                    axes=[CORE_PARENT_AXIS_NAME],
                    archive_id=scope,
                )
                if callable(references_to)
                else ()
            )
            child_keys: list[tuple[str, str]] = []
            seen_children: set[tuple[str, str]] = set()
            for link in links:
                child_archive = str(link.archive_id)
                child_id = str(link.entity_id)
                key = (child_archive, child_id)
                if child_archive == scope and child_id == resolved_entity_id:
                    continue
                if key in seen_children:
                    continue
                seen_children.add(key)
                if not self._graph_archive_allowed(
                    child_archive,
                    allowed_archive_ids,
                ):
                    continue
                child_keys.append(key)
            child_payloads: list[dict[str, object]] = []
            for child_archive, child_id in sorted(child_keys):
                child = await fetch_entity(child_archive, child_id)
                if child is None:
                    continue
                child_payloads.append(self._graph_entity_payload(child, allowed_archive_ids))
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        source_payload = self._graph_entity_payload(source, allowed_archive_ids)
        counts = {"parents": len(parent_payloads), "children": len(child_payloads)}
        return {
            "archive_id": scope,
            "id": str(source.id),
            "entity_id": str(source.id),
            "kind": str(source.kind),
            "object_ref": source_payload["object_ref"],
            "ref": source_payload["ref"],
            "entity": source_payload,
            "parents": parent_payloads,
            "children": child_payloads,
            "parent_count": len(parent_payloads),
            "children_count": len(child_payloads),
            "counts": counts,
        }

    @staticmethod
    def _entity_matches_query(entity: Any, query: str) -> bool:
        needle = query.casefold()
        if needle in str(entity.id).casefold() or needle in str(entity.kind).casefold():
            return True
        for values in entity.facets.values():
            for value in values:
                raw = getattr(value, "value", getattr(value, "target", None))
                if raw is not None and needle in str(raw).casefold():
                    return True
        return False

    async def list_archive_entities(
        self,
        archive_id: str,
        query: Mapping[str, list[str]],
    ) -> dict[str, object]:
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        kind = _query_single(query, "kind")
        if kind is not None and not kind.strip():
            kind = None
        include_deleted_raw = _query_single(query, "include_deleted")
        include_deleted = (
            _parse_bool_text(include_deleted_raw, "include_deleted")
            if include_deleted_raw is not None
            else False
        )
        q_raw = _query_single(query, "q")
        q = q_raw if q_raw is not None and q_raw.strip() else None
        sort_by_raw = _query_single(query, "sort_by")
        sort_by = "id"
        if sort_by_raw is not None:
            sort_by = sort_by_raw.strip().lower()
            if sort_by not in {"id", "kind", "updated_at", "rev"}:
                raise ArchiveCatalogApiError("sort_by must be one of id, kind, updated_at, rev")
        order_raw = _query_single(query, "order")
        order = "asc"
        if order_raw is not None:
            order = order_raw.strip().lower()
            if order not in {"asc", "desc"}:
                raise ArchiveCatalogApiError("order must be asc or desc")
        limit_raw = _query_single(query, "limit")
        limit = 50
        if limit_raw is not None:
            try:
                limit = int(limit_raw)
            except ValueError as error:
                raise ArchiveCatalogApiError("limit must be a non-negative integer") from error
            limit = _parse_nonnegative_int(limit, "limit")
        offset_raw = _query_single(query, "offset")
        offset = 0
        if offset_raw is not None:
            try:
                offset = int(offset_raw)
            except ValueError as error:
                raise ArchiveCatalogApiError("offset must be a non-negative integer") from error
            offset = _parse_nonnegative_int(offset, "offset")
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            all_entities = await scoped.list(include_deleted=True)
            if not all_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        kinds: set[str] | None = None
        if kind is not None:
            normalized_kind = kind.strip()
            if "." in normalized_kind:
                kinds = {normalized_kind}
            else:
                kinds = {
                    manifest.canonical_kind(local)
                    for manifest in scoped.types
                    for local in manifest.object_kinds
                    if local == normalized_kind
                } or {normalized_kind}
        filtered = [
            entity
            for entity in all_entities
            if (include_deleted or entity.deleted_at is None)
            and (kinds is None or str(entity.kind) in kinds)
            and (q is None or self._entity_matches_query(entity, q))
        ]

        def entity_sort_key(entity: Any) -> tuple[Any, str]:
            if sort_by == "kind":
                return (str(entity.kind), str(entity.id))
            if sort_by == "rev":
                return (entity.rev, str(entity.id))
            if sort_by == "updated_at":
                return (
                    self._entity_updated_sort_value(entity),
                    str(entity.id),
                )
            return (str(entity.id), str(entity.kind))

        filtered.sort(key=entity_sort_key, reverse=(order == "desc"))
        total = len(filtered)
        page = filtered[offset : offset + limit]
        payloads = [self._entity_payload(entity) for entity in page]
        return {
            "archive_id": scope,
            "entities": payloads,
            "items": payloads,
            "ids": [str(item["id"]) for item in payloads],
            "count": len(payloads),
            "total": total,
            "limit": limit,
            "offset": offset,
            "include_deleted": include_deleted,
            "sort_by": sort_by,
            "order": order,
        }

    @staticmethod
    def _is_embedding_media_type(media_type: object) -> bool:
        if not isinstance(media_type, str):
            return False
        return media_type == EMBEDDING_MEDIA_TYPE or media_type.startswith(
            EMBEDDING_MEDIA_TYPE_PREFIX
        )

    async def _derived_stats(
        self,
        storage: IStorageEngine,
        entities: list[Any],
    ) -> tuple[int, int]:
        active_entities = [entity for entity in entities if entity.deleted_at is None]
        object_count = len(active_entities)
        unique_refs: dict[str, Any] = {}
        for entity in active_entities:
            for reference in entity.artifacts.values():
                unique_refs[str(reference.content_hash)] = reference
        storage_bytes = 0
        for content_hash in sorted(unique_refs):
            artifact = await storage.get_artifact(content_hash)
            if artifact is None:
                continue
            storage_bytes += artifact.size
        return object_count, storage_bytes

    async def _search_vector_index(
        self,
        *,
        vector: list[float] | tuple[float, ...],
        model: str,
        k: int,
        min_score: float | None,
        scope: str,
        scoped: ArchiveEngine,
    ) -> list[tuple[str, str, float]] | None:
        index = self._vector_index
        if index is None:
            return None
        try:
            search_k = max(k + 32, k * 2)
            raw_hits = list(
                index.search(
                    vector,
                    model_key=model,
                    k=search_k,
                    min_score=min_score,
                    archive_id=scope,
                )
            )
            candidates: dict[str, tuple[str, str, float]] = {}
            skipped_invalid = False
            entity_cache: dict[str, Any] = {}
            for hit in raw_hits:
                ref = getattr(hit, "ref", None)
                hit_archive = str(getattr(hit, "archive_id", getattr(ref, "archive_id", "")))
                ref_archive = str(getattr(ref, "archive_id", hit_archive))
                object_id = getattr(hit, "object_id", None)
                if object_id is None and ref is not None:
                    object_id = getattr(ref, "object_id", None)
                object_kind = getattr(hit, "object_kind", None)
                if object_kind is None and ref is not None:
                    object_kind = getattr(ref, "object_kind", None)
                if not object_id or not str(object_id).strip():
                    skipped_invalid = True
                    continue
                if hit_archive != scope or ref_archive != scope:
                    skipped_invalid = True
                    continue
                resolved_id = str(object_id)
                if resolved_id not in entity_cache:
                    entity_cache[resolved_id] = await scoped.get(EntityId(resolved_id))
                entity = entity_cache[resolved_id]
                if entity is None or entity.deleted_at is not None:
                    skipped_invalid = True
                    continue
                if str(entity.archive_id) != scope:
                    skipped_invalid = True
                    continue
                if object_kind is not None and str(object_kind) != str(entity.kind):
                    skipped_invalid = True
                    continue
                score = float(getattr(hit, "score", 0.0))
                existing = candidates.get(resolved_id)
                if existing is None or score > existing[2]:
                    candidates[resolved_id] = (str(entity.id), scope, score)
            if raw_hits and not candidates and skipped_invalid:
                return None
            normalized = sorted(
                candidates.values(),
                key=lambda item: (-item[2], item[1], item[0]),
            )
            return normalized[:k]
        except Exception:
            return None

    async def similar_archive(
        self,
        archive_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        has_vector = "vector" in payload
        has_entity = "entity_id" in payload
        if has_vector and has_entity:
            raise ArchiveCatalogApiError("pass either vector or entity_id, not both")
        if not has_vector and not has_entity:
            raise ArchiveCatalogApiError("pass vector or entity_id")
        if has_entity:
            allowed = {"entity_id", "model", "k", "min_score", "exclude_source"}
        else:
            allowed = {"vector", "model", "k", "min_score"}
        unknown = set(payload) - allowed
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive similarity fields: {sorted(unknown)}")
        raw_k = payload.get("k", 10)
        if isinstance(raw_k, bool) or not isinstance(raw_k, int):
            raise ArchiveCatalogApiError("k must be a positive integer")
        if raw_k < 1:
            raise ArchiveCatalogApiError("k must be a positive integer")
        k = min(raw_k, MAX_SIMILAR_K)
        raw_min_score = payload.get("min_score")
        min_score: float | None = None
        if raw_min_score is not None:
            if isinstance(raw_min_score, bool) or not isinstance(raw_min_score, (int, float)):
                raise ArchiveCatalogApiError("min_score must be a finite number between -1 and 1")
            min_score = float(raw_min_score)
            if not math.isfinite(min_score) or not -1.0 <= min_score <= 1.0:
                raise ArchiveCatalogApiError("min_score must be a finite number between -1 and 1")
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive similarity storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        similarity_storage = storage if isinstance(storage, ISimilarityIndex) else None
        if self._vector_index is None and similarity_storage is None:
            raise ArchiveCatalogApiError(
                "archive similarity storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        vector: list[float] | tuple[float, ...]
        model: str
        exclude_source = False
        source_entity_id: str | None = None
        try:
            await scoped.sync_manifests()
            existing_entities = await scoped.list(include_deleted=True)
            if not existing_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            if has_entity:
                raw_entity_id = payload.get("entity_id")
                if not isinstance(raw_entity_id, str) or not raw_entity_id.strip():
                    raise ArchiveCatalogApiError("entity_id must be a non-empty string")
                if raw_entity_id != raw_entity_id.strip():
                    raise ArchiveCatalogApiError("entity_id must not have surrounding whitespace")
                if any(
                    ord(char) < 0x20 or ord(char) == 0x7F or char.isspace()
                    for char in raw_entity_id
                ):
                    raise ArchiveCatalogApiError(
                        "entity_id must not contain whitespace/control characters"
                    )
                if len(raw_entity_id) > OBJECT_ID_MAX_LENGTH:
                    raise ArchiveCatalogApiError(
                        f"entity_id is too long (max {OBJECT_ID_MAX_LENGTH})"
                    )
                source_entity_id = raw_entity_id
                source = await scoped.get(EntityId(source_entity_id))
                if source is None:
                    raise ArchiveCatalogApiError(
                        f"entity {source_entity_id!r} not found in archive {scope!r}",
                        code="entity_not_found",
                        status=404,
                    )
                embedding_roles = sorted(
                    role
                    for role in source.artifacts
                    if role == "embedding" or role.startswith("embedding:")
                )
                if not embedding_roles:
                    raise ArchiveCatalogApiError(
                        f"entity {source_entity_id!r} has no embedding artifact",
                        code="embedding_missing",
                        status=409,
                    )
                role = "embedding" if "embedding" in embedding_roles else embedding_roles[0]
                reference = source.artifacts[role]
                if not self._is_embedding_media_type(reference.media_type):
                    raise ArchiveCatalogApiError(
                        f"embedding artifact for entity {source_entity_id!r} "
                        f"has non-embedding media type {reference.media_type!r}",
                        code="embedding_missing",
                        status=409,
                    )
                artifact = await storage.get_artifact(reference.content_hash)
                if artifact is None:
                    raise ArchiveCatalogApiError(
                        f"embedding artifact for entity {source_entity_id!r} is missing",
                        code="embedding_missing",
                        status=409,
                    )
                if not self._is_embedding_media_type(artifact.media_type):
                    raise ArchiveCatalogApiError(
                        f"embedding artifact for entity {source_entity_id!r} "
                        f"has non-embedding stored media type {artifact.media_type!r}",
                        code="embedding_missing",
                        status=409,
                    )
                try:
                    decoded = decode_embedding(artifact.data)
                except (TypeError, ValueError) as error:
                    raise ArchiveCatalogApiError(
                        f"invalid embedding artifact: {error}",
                        code="invalid_embedding",
                        status=400,
                    ) from error
                if not decoded or not any(value != 0.0 for value in decoded):
                    raise ArchiveCatalogApiError(
                        "embedding vector must be non-zero",
                        code="invalid_embedding",
                        status=400,
                    )
                vector = decoded
                derived_model = model_key(reference.derived_by)
                if derived_model is None:
                    raise ArchiveCatalogApiError(
                        f"embedding artifact for entity {source_entity_id!r} "
                        "has no model derivation",
                        code="embedding_model_missing",
                        status=409,
                    )
                try:
                    derived_model = validate_model_key(derived_model)
                except ValueError as error:
                    raise ArchiveCatalogApiError(
                        f"invalid embedding model derivation: {error}",
                        code="embedding_model_missing",
                        status=409,
                    ) from error
                raw_model = payload.get("model")
                if raw_model is not None:
                    if not isinstance(raw_model, str):
                        raise ArchiveCatalogApiError("model must be a non-empty string")
                    try:
                        explicit_model = validate_model_key(raw_model)
                    except ValueError as error:
                        raise ArchiveCatalogApiError(str(error)) from error
                    if explicit_model != derived_model:
                        raise ArchiveCatalogApiError(
                            f"model filter {explicit_model!r} does not match "
                            f"embedding model {derived_model!r}",
                            code="model_mismatch",
                            status=409,
                        )
                    model = explicit_model
                else:
                    model = derived_model
                raw_exclude_source = payload.get("exclude_source", True)
                if not isinstance(raw_exclude_source, bool):
                    raise ArchiveCatalogApiError("exclude_source must be a boolean")
                exclude_source = raw_exclude_source
            else:
                raw_vector = payload.get("vector")
                if not isinstance(raw_vector, list) or not raw_vector:
                    raise ArchiveCatalogApiError(
                        "vector must be a non-empty list of finite numbers"
                    )
                parsed_vector: list[float] = []
                for value in raw_vector:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ArchiveCatalogApiError(
                            "vector must be a non-empty list of finite numbers"
                        )
                    numeric = float(value)
                    if not math.isfinite(numeric):
                        raise ArchiveCatalogApiError(
                            "vector must be a non-empty list of finite numbers"
                        )
                    parsed_vector.append(numeric)
                if not any(value != 0.0 for value in parsed_vector):
                    raise ArchiveCatalogApiError("vector must be non-zero")
                vector = parsed_vector
                raw_model = payload.get("model")
                if not isinstance(raw_model, str):
                    raise ArchiveCatalogApiError("model must be a non-empty string")
                try:
                    model = validate_model_key(raw_model)
                except ValueError as error:
                    raise ArchiveCatalogApiError(str(error)) from error
            fetch_k = k + 1 if exclude_source else k
            hits_tuples: list[tuple[str, str, float]] | None = None
            if self._vector_index is not None:
                hits_tuples = await self._search_vector_index(
                    vector=vector,
                    model=model,
                    k=fetch_k,
                    min_score=min_score,
                    scope=scope,
                    scoped=scoped,
                )
            if hits_tuples is None:
                if similarity_storage is None:
                    raise ArchiveCatalogApiError(
                        "archive similarity storage is not configured",
                        code="archives_unavailable",
                        status=503,
                    )
                raw_hits = await similarity_storage.similar_to(
                    vector,
                    model=model,
                    k=fetch_k,
                    min_score=min_score,
                    archive_id=scope,
                )
                hits_tuples = [
                    (str(hit.id), hit.archive_id, float(hit.score))
                    for hit in raw_hits
                    if hit.archive_id == scope
                ]
            if exclude_source and source_entity_id is not None:
                hits_tuples = [
                    item
                    for item in hits_tuples
                    if not (item[0] == source_entity_id and item[1] == scope)
                ][:k]
            hits = hits_tuples
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        hit_payloads = [
            {
                "id": hit_id,
                "archive_id": hit_archive,
                "score": score,
            }
            for hit_id, hit_archive, score in hits
            if hit_archive == scope
        ]
        return {
            "archive_id": scope,
            "hits": hit_payloads,
            "items": hit_payloads,
            "count": len(hit_payloads),
            "model": model,
            "k": k,
        }

    @staticmethod
    def _validate_entity_id(raw_entity_id: str) -> str:
        entity_id = unquote(raw_entity_id)
        if not isinstance(entity_id, str) or not entity_id:
            raise ArchiveCatalogApiError("entity_id must be a non-empty id")
        if entity_id != entity_id.strip():
            raise ArchiveCatalogApiError("entity_id must not have surrounding whitespace")
        if any(ord(char) < 0x20 or ord(char) == 0x7F or char.isspace() for char in entity_id):
            raise ArchiveCatalogApiError("entity_id must not contain whitespace/control characters")
        if len(entity_id) > OBJECT_ID_MAX_LENGTH:
            raise ArchiveCatalogApiError(f"entity_id is too long (max {OBJECT_ID_MAX_LENGTH})")
        return entity_id

    async def restore_entity(
        self,
        archive_id: str,
        entity_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        resolved_entity_id = self._validate_entity_id(entity_id)
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown entity restore fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        context = CommandContext(
            actor=ArchiveActor.USER,
            scopes=frozenset({ArchiveScope.WRITE}),
        )
        try:
            await scoped.sync_manifests()
            existing_entities = await scoped.list(include_deleted=True)
            if not existing_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            result = await scoped.restore(
                EntityId(resolved_entity_id),
                context,
                expected_rev=expected_rev,
            )
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        if isinstance(result, list):
            detail = "; ".join(error.detail for error in result)
            if "does not exist" in detail:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            if "expected_rev must" in detail:
                raise ArchiveCatalogApiError(detail)
            raise ArchiveCatalogApiError(
                detail or "entity cannot be restored",
                code="entity_conflict",
                status=409,
            )
        entity_payload = self._entity_payload(result)
        response: dict[str, object] = {**entity_payload, "entity": entity_payload}
        storage = (
            self._storage
            if self._storage is not None
            else cast(IStorageEngine, catalog_engine.storage)
        )
        text_ack = await self._sync_text_index_restore(
            scope,
            resolved_entity_id,
            storage,
        )
        vector_ack = await self._sync_vector_index_rebuild(storage)
        return self._attach_index_acks(
            response,
            text_ack=text_ack,
            vector_ack=vector_ack,
        )

    async def delete_entity(
        self,
        archive_id: str,
        entity_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        resolved_entity_id = self._validate_entity_id(entity_id)
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown entity delete fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        context = CommandContext(
            actor=ArchiveActor.USER,
            scopes=frozenset({ArchiveScope.DELETE}),
        )
        try:
            await scoped.sync_manifests()
            existing_entities = await scoped.list(include_deleted=True)
            if not existing_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            target = await scoped.get(EntityId(resolved_entity_id))
            if target is None:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            if expected_rev is not None and target.rev != expected_rev:
                raise ArchiveCatalogApiError(
                    f"rev conflict for entity {resolved_entity_id!r}: "
                    f"expected {expected_rev}, current {target.rev}",
                    code="entity_conflict",
                    status=409,
                )
            result = await scoped.delete(EntityId(resolved_entity_id), context)
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        if isinstance(result, list) and result:
            detail = "; ".join(error.detail for error in result)
            codes = {
                getattr(getattr(error, "code", None), "value", str(getattr(error, "code", "")))
                for error in result
            }
            if "does not exist" in detail:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            if "reference_in_use" in codes:
                raise ArchiveCatalogApiError(
                    detail,
                    code="reference_in_use",
                    status=409,
                )
            raise ArchiveCatalogApiError(
                detail or "entity cannot be deleted",
                code="entity_conflict",
                status=409,
            )
        tombstones = await scoped.list(include_deleted=True)
        deleted_entity = next(
            (
                entity
                for entity in tombstones
                if str(entity.id) == resolved_entity_id and entity.deleted_at is not None
            ),
            None,
        )
        if deleted_entity is None:
            raise ArchiveCatalogApiError(
                f"deleted entity {resolved_entity_id!r} disappeared",
                code="entity_conflict",
                status=409,
            )
        entity_payload = self._entity_payload(deleted_entity)
        response: dict[str, object] = {
            **entity_payload,
            "entity": entity_payload,
            "status": "deleted",
        }
        text_ack = await self._sync_text_index_delete(scope, resolved_entity_id)
        storage = (
            self._storage
            if self._storage is not None
            else cast(IStorageEngine, catalog_engine.storage)
        )
        vector_ack = await self._sync_vector_index_rebuild(storage)
        return self._attach_index_acks(
            response,
            text_ack=text_ack,
            vector_ack=vector_ack,
        )

    async def refresh_stats(
        self,
        archive_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive stats refresh fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            entities = await scoped.list(include_deleted=False)
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        active_entities = [entity for entity in entities if entity.deleted_at is None]
        if not active_entities:
            card_entry = await self._catalog.get_with_rev(scope)
            if card_entry is None:
                raise ArchiveCatalogApiError(
                    f"archive {scope!r} not found",
                    code="archive_not_found",
                    status=404,
                )
            raise ArchiveCatalogApiError(
                f"archive {scope!r} has no active entities",
                code="archive_empty",
                status=409,
            )
        try:
            object_count, storage_bytes = await self._derived_stats(
                storage,
                active_entities,
            )
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        try:
            card = await self._catalog.update_stats(
                scope,
                object_count=object_count,
                storage_bytes=storage_bytes,
                expected_rev=expected_rev,
            )
            rev = await self._rev_for(str(card.archive_id))
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event("archive.card.stats_updated", card, rev)
        return self._card_response(card, rev)

    async def export_archive(self, archive_id: str) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        try:
            await scoped.sync_manifests()
            entities = await scoped.list(include_deleted=True)
            if not entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        try:
            bundle = await ArchiveBundle(storage).export(scope)
        except ArchiveBundleError as error:
            raise ArchiveCatalogApiError(
                str(error),
                code="archive_bundle_error",
                status=400,
            ) from error
        return dict(bundle)

    async def import_archive(
        self,
        payload: Mapping[str, object] | None = None,
        *,
        target_query: str | None = None,
        principal: ClientToken | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        if not isinstance(body, Mapping):
            raise ArchiveCatalogApiError("import body must be a JSON object")
        wrapper = "bundle" in body
        body_target_keys: tuple[str, ...]
        if wrapper:
            allowed = {"bundle", "target_archive_id", "archive_id", "target"}
            unknown = set(body) - allowed
            if unknown:
                raise ArchiveCatalogApiError(f"unknown archive import fields: {sorted(unknown)}")
            bundle: object = body.get("bundle")
            body_target_keys = ("target_archive_id", "archive_id", "target")
        else:
            bundle = body
            body_target_keys = ("target_archive_id", "target")
        targets: list[str] = []
        for key in body_target_keys:
            if key not in body:
                continue
            value = body[key]
            if not isinstance(value, str) or not value.strip():
                raise ArchiveCatalogApiError(f"{key} must be a non-empty archive id")
            targets.append(value)
        if target_query is not None:
            targets.append(target_query)
        if not targets:
            raise ArchiveCatalogApiError("target archive_id is required")
        if len(set(targets)) > 1:
            raise ArchiveCatalogApiError("conflicting target archive_id values")
        try:
            parsed_target = ArchiveId.parse(targets[0])
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid target archive_id: {error}") from error
        if is_reserved_archive_id(parsed_target):
            raise ArchiveCatalogApiError(
                f"archive {parsed_target!s} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        target = str(parsed_target)
        if principal is not None and not principal.allows_archive(target):
            raise ArchiveCatalogApiError(
                f"archive {target!r} is not allowed for this token",
                code="forbidden",
                status=403,
            )
        if not isinstance(bundle, (Mapping, str)):
            raise ArchiveCatalogApiError("bundle must be a JSON object or JSON string")
        storage = self._storage
        if storage is None:
            raise ArchiveCatalogApiError(
                "archive storage is not configured",
                code="archives_unavailable",
                status=503,
            )
        try:
            schema_before = await storage.get_schema()
            artifacts_before = {
                reference.content_hash for reference in await storage.list_artifacts()
            }
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        try:
            result = await ArchiveBundle(storage).import_bundle(bundle, target)
        except ArchiveBundleError as error:
            message = str(error)
            if "not empty" in message:
                raise ArchiveCatalogApiError(
                    message,
                    code="archive_not_empty",
                    status=409,
                ) from error
            if "conflict" in message.lower() or "collision" in message.lower():
                raise ArchiveCatalogApiError(
                    message,
                    code="archive_conflict",
                    status=409,
                ) from error
            raise ArchiveCatalogApiError(
                message,
                code="archive_bundle_error",
                status=400,
            ) from error
        owner = principal.principal if principal is not None else "master"
        now = self._catalog.engine.clock()
        try:
            source_entry = await self._catalog.get_with_rev(result.source_archive_id)
            source_card = source_entry[0] if source_entry is not None else None
            object_count, storage_bytes = await self._derived_stats(
                storage,
                list(result.entities),
            )
            card_fields = self._import_card_fields(
                target=target,
                source_card=source_card,
                owner=owner,
                now=now,
                object_count=object_count,
                storage_bytes=storage_bytes,
            )
            card = await self._catalog.create(**card_fields)
            rev = await self._rev_for(str(card.archive_id))
        except ArchiveCatalogConflictError as error:
            await self._rollback_import(
                storage=storage,
                target=target,
                artifacts_before=artifacts_before,
                schema_before=schema_before,
            )
            raise ArchiveCatalogApiError(
                f"archive card for {target!r} already exists; import rolled back",
                code="archive_conflict",
                status=409,
            ) from error
        except ArchiveCatalogError as error:
            await self._rollback_import(
                storage=storage,
                target=target,
                artifacts_before=artifacts_before,
                schema_before=schema_before,
            )
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            await self._rollback_import(
                storage=storage,
                target=target,
                artifacts_before=artifacts_before,
                schema_before=schema_before,
            )
            raise ArchiveCatalogApiError(f"archive card creation failed: {error}") from error
        await self._emit_card_event("archive.card.created", card, rev)
        summary = result.to_dict()
        response: dict[str, object] = {
            **summary,
            "target_archive_id": result.archive_id,
            "card": self._card_payload(card, rev),
        }
        text_ack = await self._sync_text_index_import(
            storage,
            target,
            result.entities,
        )
        vector_ack = await self._sync_vector_index_rebuild(storage)
        return self._attach_index_acks(
            response,
            text_ack=text_ack,
            vector_ack=vector_ack,
        )

    @staticmethod
    def _import_card_fields(
        *,
        target: str,
        source_card: ArchiveCard | None,
        owner: str,
        now: datetime,
        object_count: int,
        storage_bytes: int,
    ) -> dict[str, Any]:
        if source_card is not None:
            return {
                "archive_id": target,
                "title": source_card.title,
                "description": source_card.description,
                "primary_type_id": source_card.primary_type_id,
                "type_version": source_card.type_version,
                "owner": source_card.owner,
                "tags": source_card.tags,
                "favorite": source_card.favorite,
                "icon": source_card.icon,
                "color": source_card.color,
                "status": "active",
                "created_at": now,
                "updated_at": now,
                "object_count": object_count,
                "storage_bytes": storage_bytes,
            }
        return {
            "archive_id": target,
            "title": target,
            "description": "",
            "primary_type_id": "hellen.session",
            "type_version": "1",
            "owner": owner,
            "tags": (),
            "favorite": False,
            "icon": None,
            "color": None,
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "object_count": object_count,
            "storage_bytes": storage_bytes,
        }

    async def _rollback_import(
        self,
        *,
        storage: IStorageEngine,
        target: str,
        artifacts_before: set[str],
        schema_before: Any,
    ) -> None:
        with contextlib.suppress(Exception):
            entities = await storage.list_entities(
                include_deleted=True,
                archive_id=target,
            )
            for entity in entities:
                with contextlib.suppress(Exception):
                    await storage.delete(entity.id, archive_id=target)
        with contextlib.suppress(Exception):
            for reference in await storage.list_artifacts():
                if reference.content_hash not in artifacts_before:
                    with contextlib.suppress(Exception):
                        await storage.delete_artifact(reference.content_hash)
        with contextlib.suppress(Exception):
            current_schema = await storage.get_schema()
            if current_schema != schema_before:
                await storage.set_schema(schema_before)

    async def batch_purge_tombstones(
        self,
        payload: Mapping[str, object] | None = None,
        *,
        allowed_archive_ids: frozenset[str] | None = None,
        dry_run_query: str | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        if not isinstance(body, Mapping):
            raise ArchiveCatalogApiError("request body must be a JSON object")
        unknown = set(body) - {"archives", "dry_run"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive gc fields: {sorted(unknown)}")
        dry_run = True
        if "dry_run" in body:
            raw_dry = body["dry_run"]
            if not isinstance(raw_dry, bool):
                raise ArchiveCatalogApiError("dry_run must be a boolean")
            dry_run = raw_dry
        if dry_run_query is not None:
            parsed_dry = _parse_bool_text(dry_run_query, "dry_run")
            if "dry_run" in body and parsed_dry != dry_run:
                raise ArchiveCatalogApiError("conflicting dry_run values")
            dry_run = parsed_dry
        archive_list: list[str] = []
        if "archives" in body:
            raw_archives = body["archives"]
            if not isinstance(raw_archives, list) or not raw_archives:
                raise ArchiveCatalogApiError("archives must be a non-empty list of archive ids")
            seen: set[str] = set()
            for raw in raw_archives:
                if not isinstance(raw, str) or not raw.strip():
                    raise ArchiveCatalogApiError(
                        "archives must contain non-empty archive id strings"
                    )
                try:
                    parsed = ArchiveId.parse(raw)
                except (TypeError, ValueError) as error:
                    raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
                archive = str(parsed)
                if archive not in seen:
                    seen.add(archive)
                    archive_list.append(archive)
        else:
            try:
                cards = await self._catalog.list(include_deleted=False)
            except ArchiveCatalogError as error:
                raise _map_catalog_error(error) from error
            allowed: set[str] = set()
            for card in cards:
                archive = str(card.archive_id)
                try:
                    parsed = ArchiveId.parse(archive)
                except (TypeError, ValueError):
                    continue
                if is_reserved_archive_id(parsed):
                    continue
                if allowed_archive_ids is not None and archive not in allowed_archive_ids:
                    continue
                allowed.add(archive)
            archive_list = sorted(allowed)
        for archive in archive_list:
            parsed = ArchiveId.parse(archive)
            if is_reserved_archive_id(parsed):
                raise ArchiveCatalogApiError(
                    f"archive {archive!r} is reserved for the system catalog; "
                    "use /api/v1/archives for cards",
                    code="archive_not_found",
                    status=404,
                )
            if allowed_archive_ids is not None and archive not in allowed_archive_ids:
                raise ArchiveCatalogApiError(
                    f"archive {archive!r} is not allowed for this token",
                    code="forbidden",
                    status=403,
                )
        catalog_engine = self._catalog.engine
        engine_cache: dict[str, tuple[ArchiveEngine, list[Any]]] = {}
        try:
            for archive in archive_list:
                scoped = ArchiveEngine(
                    catalog_engine.registry,
                    catalog_engine.storage,
                    clock=catalog_engine.clock,
                    archive_id=archive,
                )
                await scoped.sync_manifests()
                all_entities = list(await scoped.list(include_deleted=True))
                if not all_entities:
                    card_entry = await self._catalog.get_with_rev(archive)
                    if card_entry is None:
                        raise ArchiveCatalogApiError(
                            f"archive {archive!r} not found",
                            code="archive_not_found",
                            status=404,
                        )
                engine_cache[archive] = (scoped, all_entities)
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        context = CommandContext(
            actor=ArchiveActor.USER,
            scopes=frozenset({ArchiveScope.DELETE}),
        )
        entries: list[dict[str, object]] = []
        total_purged = 0
        total_skipped = 0
        total_failed = 0
        total_would = 0
        for archive in archive_list:
            scoped, all_entities = engine_cache[archive]
            tombstones = sorted(
                (entity for entity in all_entities if entity.deleted_at is not None),
                key=lambda entity: str(entity.id),
            )
            purged_ids: list[str] = []
            would_purge_ids: list[str] = []
            skipped_items: list[dict[str, object]] = []
            failed_items: list[dict[str, object]] = []
            for tombstone in tombstones:
                entity_id = str(tombstone.id)
                if dry_run:
                    try:
                        links = await scoped.references_to(
                            EntityId(entity_id),
                            include_deleted=True,
                        )
                    except Exception:
                        failed_items.append({"entity_id": entity_id, "reason": "failed"})
                        continue
                    if links:
                        skipped_items.append(
                            {
                                "entity_id": entity_id,
                                "reason": "reference_in_use",
                            }
                        )
                    else:
                        would_purge_ids.append(entity_id)
                    continue
                try:
                    result = await scoped.purge(EntityId(entity_id), context)
                except Exception:
                    failed_items.append({"entity_id": entity_id, "reason": "failed"})
                    continue
                if result is True:
                    purged_ids.append(entity_id)
                    continue
                if isinstance(result, list):
                    detail = "; ".join(str(getattr(error, "detail", "")) for error in result)
                    codes = {
                        getattr(
                            getattr(error, "code", None),
                            "value",
                            str(getattr(error, "code", "")),
                        )
                        for error in result
                    }
                    if "reference_in_use" in codes or "incoming references" in detail:
                        skipped_items.append(
                            {
                                "entity_id": entity_id,
                                "reason": "reference_in_use",
                            }
                        )
                    else:
                        failed_items.append({"entity_id": entity_id, "reason": "failed"})
                else:
                    failed_items.append({"entity_id": entity_id, "reason": "failed"})
            scanned = len(tombstones)
            purged = len(purged_ids)
            skipped = len(skipped_items)
            failed = len(failed_items)
            would_count = len(would_purge_ids) if dry_run else purged
            total_purged += purged
            total_skipped += skipped
            total_failed += failed
            total_would += would_count
            entries.append(
                {
                    "archive_id": archive,
                    "scanned": scanned,
                    "tombstones": scanned,
                    "purged": purged,
                    "skipped": skipped,
                    "failed": failed,
                    "would_purge": would_count,
                    "purged_ids": purged_ids,
                    "would_purge_ids": would_purge_ids if dry_run else purged_ids,
                    "skipped_items": skipped_items,
                    "failed_items": failed_items,
                }
            )
        return {
            "dry_run": dry_run,
            "archives": entries,
            "results": entries,
            "purged": total_purged,
            "skipped": total_skipped,
            "failed": total_failed,
            "would_purge": total_would,
            "total_purged": total_purged,
            "total_skipped": total_skipped,
            "total_failed": total_failed,
            "totals": {
                "purged": total_purged,
                "skipped": total_skipped,
                "failed": total_failed,
                "would_purge": total_would,
            },
        }

    async def purge_entity(
        self,
        archive_id: str,
        entity_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        archive_id = unquote(archive_id)
        try:
            parsed_archive = ArchiveId.parse(archive_id)
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(f"invalid archive_id: {error}") from error
        scope = str(parsed_archive)
        if is_reserved_archive_id(parsed_archive):
            raise ArchiveCatalogApiError(
                f"archive {scope!r} is reserved for the system catalog; "
                "use /api/v1/archives for cards",
                code="archive_not_found",
                status=404,
            )
        resolved_entity_id = self._validate_entity_id(entity_id)
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown entity purge fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        catalog_engine = self._catalog.engine
        scoped = ArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=scope,
        )
        context = CommandContext(
            actor=ArchiveActor.USER,
            scopes=frozenset({ArchiveScope.DELETE}),
        )
        try:
            await scoped.sync_manifests()
            existing_entities = await scoped.list(include_deleted=True)
            if not existing_entities:
                card_entry = await self._catalog.get_with_rev(scope)
                if card_entry is None:
                    raise ArchiveCatalogApiError(
                        f"archive {scope!r} not found",
                        code="archive_not_found",
                        status=404,
                    )
            result = await scoped.purge(
                EntityId(resolved_entity_id),
                context,
                expected_rev=expected_rev,
            )
        except ArchiveCatalogApiError:
            raise
        except ArchiveCatalogError as error:
            raise _map_catalog_error(error) from error
        except (TypeError, ValueError) as error:
            raise ArchiveCatalogApiError(str(error)) from error
        if isinstance(result, list):
            detail = "; ".join(error.detail for error in result)
            codes = {
                getattr(getattr(error, "code", None), "value", str(getattr(error, "code", "")))
                for error in result
            }
            if "does not exist" in detail:
                raise ArchiveCatalogApiError(
                    f"entity {resolved_entity_id!r} not found in archive {scope!r}",
                    code="entity_not_found",
                    status=404,
                )
            if "expected_rev must be" in detail:
                raise ArchiveCatalogApiError(
                    detail,
                    code="bad_request",
                    status=400,
                )
            if "reference_in_use" in codes:
                raise ArchiveCatalogApiError(
                    detail,
                    code="reference_in_use",
                    status=409,
                )
            raise ArchiveCatalogApiError(
                detail or "entity cannot be purged",
                code="entity_conflict",
                status=409,
            )
        if result is not True:
            raise ArchiveCatalogApiError(
                "entity purge failed unexpectedly",
                code="entity_conflict",
                status=409,
            )
        response: dict[str, object] = {
            "archive_id": scope,
            "entity_id": resolved_entity_id,
            "purged": True,
        }
        text_ack = await self._sync_text_index_delete(scope, resolved_entity_id)
        storage = (
            self._storage
            if self._storage is not None
            else cast(IStorageEngine, catalog_engine.storage)
        )
        vector_ack = await self._sync_vector_index_rebuild(storage)
        return self._attach_index_acks(
            response,
            text_ack=text_ack,
            vector_ack=vector_ack,
        )

    async def _rev_for(self, archive_id: str) -> int:
        entry = await self._catalog.get_with_rev(archive_id)
        return entry[1] if entry is not None else 0

    async def list_archives(
        self,
        query: Mapping[str, list[str]],
        *,
        allowed_archive_ids: frozenset[str] | None = None,
    ) -> dict[str, object]:
        owner = _query_single(query, "owner")
        status_values = query.get("status")
        status: object | None = None
        if status_values:
            status_items: list[str] = []
            for raw in status_values:
                for item in raw.split(","):
                    text = item.strip()
                    if not text:
                        raise ArchiveCatalogApiError("status filter must not be empty")
                    status_items.append(text)
            status = status_items[0] if len(status_items) == 1 else tuple(status_items)
        favorite_raw = _query_single(query, "favorite")
        favorite = _parse_bool_text(favorite_raw, "favorite") if favorite_raw is not None else None
        include_deleted_raw = _query_single(query, "include_deleted")
        include_deleted = (
            _parse_bool_text(include_deleted_raw, "include_deleted")
            if include_deleted_raw is not None
            else False
        )
        type_values: list[str] = []
        for key in ("type", "type_id", "primary_type_id"):
            value = _query_single(query, key)
            if value is not None and value not in type_values:
                type_values.append(value)
        if len(type_values) > 1:
            raise ArchiveCatalogApiError("type filter aliases conflict")
        type_filter = type_values[0] if type_values else None
        title = _query_single(query, "title")
        sort_by = _query_single(query, "sort_by")
        sort_alias = _query_single(query, "sort")
        if sort_by is not None and sort_alias is not None and sort_by != sort_alias:
            raise ArchiveCatalogApiError("sort_by and sort disagree")
        resolved_sort = sort_by if sort_by is not None else sort_alias
        order_raw = _query_single(query, "order")
        order: str | None = None
        if order_raw is not None:
            order = order_raw.strip().lower()
            if order not in {"asc", "desc"}:
                raise ArchiveCatalogApiError("order must be asc or desc")
        descending_raw = _query_single(query, "descending")
        descending = (
            _parse_bool_text(descending_raw, "descending") if descending_raw is not None else None
        )
        limit_raw = _query_single(query, "limit")
        limit: int | None = None
        if limit_raw is not None:
            try:
                limit = int(limit_raw)
            except ValueError as error:
                raise ArchiveCatalogApiError("limit must be a non-negative integer") from error
            limit = _parse_nonnegative_int(limit, "limit")
        offset_raw = _query_single(query, "offset")
        offset = 0
        if offset_raw is not None:
            try:
                offset = int(offset_raw)
            except ValueError as error:
                raise ArchiveCatalogApiError("offset must be a non-negative integer") from error
            offset = _parse_nonnegative_int(offset, "offset")
        try:
            all_cards = await self._catalog.list(
                owner=owner,
                status=status,  # type: ignore[arg-type]
                favorite=favorite,
                type_id=type_filter,
                title=title,
                include_deleted=include_deleted,
                sort_by=resolved_sort,
                order=order,
                descending=descending,
            )
        except ArchiveCatalogApiError:
            raise
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, (ArchiveCatalogError,)):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        if allowed_archive_ids is not None:
            all_cards = tuple(
                card for card in all_cards if str(card.archive_id) in allowed_archive_ids
            )
        total = len(all_cards)
        page = all_cards[offset:] if limit is None else all_cards[offset : offset + limit]
        payloads: list[dict[str, object]] = []
        for card in page:
            entry = await self._catalog.get_with_rev(card.archive_id)
            rev = entry[1] if entry is not None else 0
            payloads.append(self._card_payload(card, rev))
        return {
            "archives": payloads,
            "items": payloads,
            "cards": payloads,
            "count": len(payloads),
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    async def create_archive(self, payload: Mapping[str, object]) -> dict[str, object]:
        unknown = set(payload) - _CREATE_FIELDS
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive fields: {sorted(unknown)}")
        archive_id = _merge_alias(payload, ("archive_id", "id"), "archive_id")
        if not isinstance(archive_id, str) or not archive_id.strip():
            raise ArchiveCatalogApiError("archive_id must be a non-empty string")
        title = payload.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ArchiveCatalogApiError("title must be a non-empty string")
        primary_type = _merge_alias(
            payload,
            ("primary_type_id", "type_id", "type"),
            "primary_type_id",
        )
        if not isinstance(primary_type, str) or not primary_type.strip():
            raise ArchiveCatalogApiError("primary_type_id must be a non-empty string")
        fields: dict[str, Any] = {
            "archive_id": archive_id,
            "title": title,
            "primary_type_id": primary_type,
        }
        for key in (
            "description",
            "type_version",
            "config_rev",
            "owner",
            "tags",
            "favorite",
            "icon",
            "color",
            "status",
            "created_at",
            "updated_at",
            "last_opened_at",
            "object_count",
            "storage_bytes",
        ):
            if key in payload:
                fields[key] = payload[key]
        try:
            card = await self._catalog.create(**fields)
            rev = await self._rev_for(str(card.archive_id))
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event("archive.card.created", card, rev)
        return self._card_response(card, rev)

    async def get_archive(self, archive_id: str) -> dict[str, object]:
        try:
            entry = await self._catalog.get_with_rev(archive_id)
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        if entry is None:
            raise ArchiveCatalogApiError(
                f"archive {archive_id!r} not found",
                code="archive_not_found",
                status=404,
            )
        card, rev = entry
        return self._card_response(card, rev)

    @staticmethod
    def _normalize_update_fields(payload: Mapping[str, object]) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if "primary_type_id" in payload or "type_id" in payload or "type" in payload:
            fields["primary_type_id"] = _merge_alias(
                payload,
                ("primary_type_id", "type_id", "type"),
                "primary_type_id",
            )
        for key in _MUTABLE_FIELDS:
            if key in {"primary_type_id", "type_id", "type"}:
                continue
            if key in payload:
                fields[key] = payload[key]
        return fields

    async def update_archive(
        self,
        archive_id: str,
        payload: Mapping[str, object],
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        if ("object_count" in payload or "storage_bytes" in payload) and set(payload) <= {
            "expected_rev",
            "object_count",
            "storage_bytes",
        }:
            return await self.update_stats(
                archive_id,
                payload,
                expected_rev_query=expected_rev_query,
            )
        unknown = set(payload) - _MUTABLE_FIELDS - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(payload, expected_rev_query),
            required=True,
        )
        fields = self._normalize_update_fields(payload)
        if not fields:
            raise ArchiveCatalogApiError("no archive fields to update")
        try:
            card = await self._catalog.update(
                archive_id,
                expected_rev=expected_rev,
                **fields,
            )
            rev = await self._rev_for(str(card.archive_id))
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event("archive.card.updated", card, rev)
        return self._card_response(card, rev)

    async def delete_archive(
        self,
        archive_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        try:
            card = await self._catalog.delete(archive_id, expected_rev=expected_rev)
            rev = await self._rev_for(str(card.archive_id))
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event("archive.card.deleted", card, rev)
        return self._card_response(card, rev)

    async def restore_archive(
        self,
        archive_id: str,
        payload: Mapping[str, object] | None = None,
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        unknown = set(body) - {"expected_rev"}
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive fields: {sorted(unknown)}")
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(body, expected_rev_query),
        )
        try:
            card = await self._catalog.restore(archive_id, expected_rev=expected_rev)
            rev = await self._rev_for(str(card.archive_id))
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event("archive.card.restored", card, rev)
        return self._card_response(card, rev)

    async def update_stats(
        self,
        archive_id: str,
        payload: Mapping[str, object],
        *,
        expected_rev_query: str | None = None,
    ) -> dict[str, object]:
        allowed = {"object_count", "storage_bytes", "expected_rev"}
        unknown = set(payload) - allowed
        if unknown:
            raise ArchiveCatalogApiError(f"unknown archive stats fields: {sorted(unknown)}")
        if "object_count" not in payload and "storage_bytes" not in payload:
            raise ArchiveCatalogApiError("object_count or storage_bytes is required")
        object_count: int | None = None
        storage_bytes: int | None = None
        if "object_count" in payload:
            object_count = _parse_nonnegative_int(
                payload["object_count"],
                "object_count",
            )
        if "storage_bytes" in payload:
            storage_bytes = _parse_nonnegative_int(
                payload["storage_bytes"],
                "storage_bytes",
            )
        expected_rev = _parse_expected_rev(
            _merge_expected_rev(payload, expected_rev_query),
        )
        try:
            card = await self._catalog.update_stats(
                archive_id,
                object_count=object_count,
                storage_bytes=storage_bytes,
                expected_rev=expected_rev,
            )
            rev = await self._rev_for(str(card.archive_id))
        except (ArchiveCatalogError, TypeError, ValueError) as error:
            if isinstance(error, ArchiveCatalogError):
                raise _map_catalog_error(error) from error
            raise ArchiveCatalogApiError(str(error)) from error
        await self._emit_card_event(
            "archive.card.stats_updated",
            card,
            rev,
        )
        return self._card_response(card, rev)


__all__ = [
    "ArchiveCatalogApiError",
    "ArchiveCatalogService",
    "archive_catalog_metadata",
]
