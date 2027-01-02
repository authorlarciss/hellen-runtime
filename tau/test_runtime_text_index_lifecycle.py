"""tau: lifecycle sync of runtime text index on entity/archive operations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.alpha import (
    ITextSearchIndex,
    TextSearchHit,
    TextSearchMode,
    TextSearchQuery,
    TextSearchStats,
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


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    title: str,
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
            facets[axis] = (TextValue(value=f"/text-sync/{entity_id}"),)
        else:
            facets[axis] = values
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
        tomb = replace(stored, deleted_at=NOW)
        errors = await storage.upsert(tomb)
        assert not errors, errors
        stored_entities = await storage.list_entities(
            include_deleted=True,
            archive_id=archive_id,
        )
        current = next(
            (item for item in stored_entities if str(item.id) == entity_id),
            None,
        )
        assert current is not None
        assert current.deleted_at is not None
        entity = current
    return entity


async def _index_list(runtime: Runtime, archive_id: str | None) -> tuple[TextSearchHit, ...]:
    async def call() -> tuple[TextSearchHit, ...]:
        index = runtime.text_index
        assert index is not None
        return index.list(archive_id=archive_id)

    return await runtime._call_on_loop(call())


async def _index_search(runtime: Runtime, query: str, archive_id: str) -> tuple[TextSearchHit, ...]:
    async def call() -> tuple[TextSearchHit, ...]:
        index = runtime.text_index
        assert index is not None
        return index.search(TextSearchQuery(query=query, archive_id=archive_id, limit=50))

    return await runtime._call_on_loop(call())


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


async def _index_upsert(runtime: Runtime, entity: Entity, axes: tuple[str, ...]) -> None:
    async def call() -> None:
        index = runtime.text_index
        assert index is not None
        index.upsert(entity, axes=axes)

    await runtime._call_on_loop(call())


async def _index_stats(runtime: Runtime) -> TextSearchStats:
    async def call() -> TextSearchStats:
        index = runtime.text_index
        assert index is not None
        return index.stats(archive_id=None)

    return await runtime._call_on_loop(call())


def _entries(metadata: dict[str, object]) -> int:
    value = metadata["entries"]
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


async def test_lifecycle_delete_restore_purge_sync_search_index_metadata_and_scope(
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
    index_path = tmp_path / "text.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="del-doc",
            title="deletekeyword alpha",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="restore-doc",
            title="restorekeyword revived",
            deleted=True,
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="purge-doc",
            title="purgekeyword gone",
            deleted=True,
        )
        await _seed_entity(
            seed_runtime,
            archive_id="legacy",
            entity_id="live-doc",
            title="sharedkey live",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="arc-a",
            entity_id="del-doc",
            title="deletekeyword arc",
        )
        await _seed_entity(
            seed_runtime,
            archive_id="arc-a",
            entity_id="restore-doc",
            title="restorekeyword arc",
        )
    finally:
        seed_runtime.stop()

    runtime = Runtime(
        data_dir,
        text_index_path=index_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        legacy_search = base + "/legacy/search/text"
        arc_search = base + "/arc-a/search/text"
        assert runtime.text_index is not None
        assert info.text_index["enabled"] is True
        assert info.text_index["path"] == str(index_path)
        initial_entries = _entries(info.text_index)
        assert initial_entries >= 4
        assert _entries(runtime.text_index_metadata) == initial_entries
        status, before_delete = _request(
            legacy_search,
            method="POST",
            token=reader,
            payload={"query": "deletekeyword"},
        )
        assert status == 200
        assert [hit["id"] for hit in before_delete["hits"]] == ["del-doc"]
        status, before_arc = _request(
            arc_search,
            method="POST",
            token=reader,
            payload={"query": "deletekeyword"},
        )
        assert status == 200
        assert [hit["id"] for hit in before_arc["hits"]] == ["del-doc"]

        # delete_entity removes FTS rows for exact archive scope only.
        status, deleted = _request(
            base + "/legacy/entities/del-doc",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert deleted["status"] == "deleted"
        assert deleted["warning"] is None
        delete_ack = deleted["text_index"]
        assert isinstance(delete_ack, dict)
        assert delete_ack["enabled"] is True
        assert delete_ack["synced"] is True
        assert delete_ack["warning"] is None
        assert _entries(delete_ack) == initial_entries - 1
        after_delete_stats = await _index_stats(runtime)
        assert after_delete_stats.count == initial_entries - 1
        assert _entries(runtime.text_index_metadata) == after_delete_stats.count
        assert "warning" not in runtime.text_index_metadata
        legacy_rows = await _index_list(runtime, "legacy")
        assert not any(
            str(row.entity_id) == "del-doc" and "deletekeyword" in row.text for row in legacy_rows
        )
        arc_rows = await _index_list(runtime, "arc-a")
        assert any(
            str(row.entity_id) == "del-doc" and "deletekeyword arc" in row.text for row in arc_rows
        )
        status, after_delete_search = _request(
            legacy_search,
            method="POST",
            token=reader,
            payload={"query": "deletekeyword"},
        )
        assert status == 200
        assert after_delete_search["hits"] == []
        status, after_arc_search = _request(
            arc_search,
            method="POST",
            token=reader,
            payload={"query": "deletekeyword"},
        )
        assert status == 200
        assert [hit["id"] for hit in after_arc_search["hits"]] == ["del-doc"]

        # restore_entity fetches live entity and upserts searchable axes, replacing stale rows.
        restore_tomb = await _raw_entity(runtime, "legacy", "restore-doc")
        assert restore_tomb is not None
        stale_restore = replace(
            restore_tomb,
            facets={
                **restore_tomb.facets,
                "hellen.session.session_title": (TextValue(value="restorekeyword oldstale"),),
            },
        )
        await _index_upsert(
            runtime,
            stale_restore,
            ("hellen.session.session_title",),
        )
        assert await _index_search(runtime, "oldstale", "legacy")
        status, restored = _request(
            base + "/legacy/entities/restore-doc/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert restored["deleted"] is False
        assert restored["warning"] is None
        restore_ack = restored["text_index"]
        assert isinstance(restore_ack, dict)
        assert restore_ack["enabled"] is True
        assert restore_ack["synced"] is True
        assert restore_ack["warning"] is None
        restored_rows = await _index_search(runtime, "restorekeyword", "legacy")
        assert {str(row.entity_id) for row in restored_rows} == {"restore-doc"}
        assert not await _index_search(runtime, "oldstale", "legacy")
        assert _entries(runtime.text_index_metadata) == (await _index_stats(runtime)).count
        status, restored_search = _request(
            legacy_search,
            method="POST",
            token=reader,
            payload={"query": "restorekeyword"},
        )
        assert status == 200
        assert [hit["id"] for hit in restored_search["hits"]] == ["restore-doc"]
        assert restored_search["hits"][0]["archive_id"] == "legacy"

        # purge_entity removes stale FTS rows.
        purge_tomb = await _raw_entity(runtime, "legacy", "purge-doc")
        assert purge_tomb is not None
        await _index_upsert(
            runtime,
            purge_tomb,
            ("hellen.session.session_title",),
        )
        assert await _index_search(runtime, "purgekeyword", "legacy")
        status, purged = _request(
            base + "/legacy/entities/purge-doc/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert purged["purged"] is True
        assert purged["warning"] is None
        purge_ack = purged["text_index"]
        assert isinstance(purge_ack, dict)
        assert purge_ack["enabled"] is True
        assert purge_ack["synced"] is True
        assert not await _index_search(runtime, "purgekeyword", "legacy")
        assert _entries(runtime.text_index_metadata) == (await _index_stats(runtime)).count

        # Shared metadata visible in capabilities/config/ready; safe and updated.
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        caps_meta = caps["text_index"]
        assert isinstance(caps_meta, dict)
        assert caps_meta["enabled"] is True
        assert caps_meta["entries"] == _entries(runtime.text_index_metadata)
        assert caps["config"]["text_index"] == caps_meta
        archived = caps_meta["archives"]
        assert isinstance(archived, list)
        assert "arc-a" in archived
        assert "legacy" in archived
        assert caps_meta["backend"] == "sqlite"
        assert caps_meta["path"] == str(index_path)
        ready_text = ready_payload(info)["text_index"]
        assert isinstance(ready_text, dict)
        assert ready_text["enabled"] is True
    finally:
        runtime.stop()


async def test_import_archive_syncs_imported_entities_searchable_axes_into_text_index(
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
    index_path = tmp_path / "import-text.sqlite"
    runtime = Runtime(
        tmp_path / "data",
        text_index_path=index_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        status, _ = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "src-search",
                "title": "Source Search",
                "primary_type_id": "acme.notes",
                "type_version": "1.0.0",
            },
        )
        assert status == 201
        await _seed_entity(
            runtime,
            archive_id="src-search",
            entity_id="import-live",
            title="importkeyword live",
        )
        await _seed_entity(
            runtime,
            archive_id="src-search",
            entity_id="import-dead",
            title="importkeyword dead",
            deleted=True,
        )
        status, exported = _request(
            base + "/src-search/export",
            token=reader,
        )
        assert status == 200
        status, imported = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "dst-search"},
        )
        assert status == 201
        assert imported["target_archive_id"] == "dst-search"
        assert imported["warning"] is None
        import_ack = imported["text_index"]
        assert isinstance(import_ack, dict)
        assert import_ack["enabled"] is True
        assert import_ack["synced"] is True
        assert import_ack["warning"] is None
        stats = await _index_stats(runtime)
        assert _entries(runtime.text_index_metadata) == stats.count
        status, target_search = _request(
            base + "/dst-search/search/text",
            method="POST",
            token=reader,
            payload={"query": "importkeyword"},
        )
        assert status == 200
        assert [hit["id"] for hit in target_search["hits"]] == ["import-live"]
        assert target_search["hits"][0]["archive_id"] == "dst-search"
        target_rows = await _index_list(runtime, "dst-search")
        assert {str(row.entity_id) for row in target_rows} == {"import-live"}
        assert all(row.archive_id == "dst-search" for row in target_rows)
        source_rows = await _index_list(runtime, "src-search")
        assert all(row.archive_id == "src-search" for row in source_rows)
        assert not any(row.archive_id == "dst-search" for row in source_rows)
        metadata_archives = runtime.text_index_metadata["archives"]
        assert isinstance(metadata_archives, list)
        assert "dst-search" in metadata_archives
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        cap_archives = caps["text_index"]["archives"]
        assert isinstance(cap_archives, list)
        assert "dst-search" in cap_archives
    finally:
        runtime.stop()


async def test_disabled_text_index_lifecycle_is_noop_and_preserves_responses(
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
    runtime = Runtime(tmp_path / "data", client_tokens=client_tokens)
    info = await runtime.start()
    try:
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="noop-del",
            title="noop del",
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="noop-restore",
            title="noop restore",
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="noop-purge",
            title="noop purge",
            deleted=True,
        )
        assert runtime.text_index is None
        assert info.text_index == {"enabled": False, "path": None, "entries": 0}
        base = info.api_url + "/api/v1/archives"
        status, deleted = _request(
            base + "/legacy/entities/noop-del",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert set(deleted) == {
            "id",
            "kind",
            "archive_id",
            "rev",
            "deleted",
            "updated_at",
            "facets",
            "object_ref",
            "ref",
            "entity",
            "status",
        }
        status, restored = _request(
            base + "/legacy/entities/noop-restore/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        assert set(restored) == {
            "id",
            "kind",
            "archive_id",
            "rev",
            "deleted",
            "updated_at",
            "facets",
            "object_ref",
            "ref",
            "entity",
        }
        status, purged = _request(
            base + "/legacy/entities/noop-purge/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert purged == {
            "archive_id": "legacy",
            "entity_id": "noop-purge",
            "purged": True,
        }
        assert runtime.text_index_metadata == info.text_index
    finally:
        runtime.stop()


class FailingTextIndex(ITextSearchIndex):
    def __init__(self, real: ITextSearchIndex) -> None:
        self.real = real
        self.calls: list[str] = []

    def upsert(self, entity: Entity, axes: Sequence[str] | None = None) -> None:
        self.calls.append("upsert")
        raise RuntimeError("sensitive-index-error-message")

    def delete(
        self,
        entity: Entity | EntityId | str,
        archive_id: str | None = None,
    ) -> bool:
        self.calls.append("delete")
        raise RuntimeError("sensitive-index-error-message")

    def clear(self, archive_id: str | None = "legacy") -> None:
        self.calls.append("clear")
        raise RuntimeError("sensitive-index-error-message")

    def rebuild(self, entities: Any, axes: Any = None) -> None:
        self.calls.append("rebuild")
        raise RuntimeError("sensitive-index-error-message")

    def search(
        self,
        query: TextSearchQuery | str,
        *,
        archive_id: str | None = "legacy",
        limit: int = 50,
        axes: Any = None,
        mode: TextSearchMode | str = TextSearchMode.UNICODE,
        snippet: bool = False,
    ) -> tuple[TextSearchHit, ...]:
        del query, archive_id, limit, axes, mode, snippet
        return ()

    def list(self, archive_id: str | None = "legacy") -> tuple[TextSearchHit, ...]:
        del archive_id
        return ()

    def stats(self, archive_id: str | None = "legacy") -> TextSearchStats:
        del archive_id
        return TextSearchStats()


async def test_text_index_sync_failure_is_best_effort_without_entity_rollback(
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
        text_index_path=tmp_path / "fail-text.sqlite",
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-del",
            title="fail delete",
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-restore",
            title="fail restore",
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="fail-purge",
            title="fail purge",
            deleted=True,
        )
        service = runtime._api._archives_service if runtime._api is not None else None
        assert service is not None
        real_index = service.text_index
        assert real_index is not None
        failing = FailingTextIndex(real_index)
        cast(Any, service)._text_index = failing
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
        assert deleted["deleted"] is True
        assert "sensitive-index-error-message" not in json.dumps(deleted)
        warning = deleted["warning"]
        assert isinstance(warning, str)
        assert "text_index_sync_failed" in warning
        ack = deleted["text_index"]
        assert isinstance(ack, dict)
        assert ack["synced"] is False
        assert ack["warning"] == warning
        metadata_warning = runtime.text_index_metadata["warning"]
        assert isinstance(metadata_warning, str)
        assert "text_index_sync_failed" in metadata_warning
        assert "sensitive-index-error-message" not in json.dumps(runtime.text_index_metadata)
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
        assert restored["text_index"]["synced"] is False
        assert "text_index_sync_failed" in restored["warning"]
        live = await storage.get(EntityId("fail-restore"), archive_id="legacy")
        assert live is not None and live.deleted_at is None

        status, purged = _request(
            base + "/legacy/entities/fail-purge/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert purged["purged"] is True
        assert purged["text_index"]["synced"] is False
        assert "text_index_sync_failed" in purged["warning"]
        assert await _raw_entity(runtime, "legacy", "fail-purge") is None
        assert set(failing.calls) >= {"delete", "upsert"}
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        cap_warning = caps["text_index"]["warning"]
        assert isinstance(cap_warning, str)
        assert "text_index_sync_failed" in cap_warning
        assert "sensitive-index-error-message" not in json.dumps(caps)

        # Import remains committed and card created even when text sync fails.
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
        await _seed_entity(
            runtime,
            archive_id="fail-src",
            entity_id="fail-import",
            title="fail import",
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
        assert imported["text_index"]["synced"] is False
        assert "text_index_sync_failed" in imported["warning"]
        assert await storage.get(EntityId("fail-import"), archive_id="fail-dst") is not None
        status, card = _request(base + "/fail-dst", token=reader)
        assert status == 200
        assert card["archive_id"] == "fail-dst"
    finally:
        runtime.stop()
