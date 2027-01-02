"""tau: runtime storage decorator keeps text index in sync on direct writes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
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


async def _make_entity(
    runtime: Runtime,
    *,
    entity_id: str,
    title: str,
    archive_id: str = "legacy",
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
            facets[axis] = (TextValue(value=f"/decorator/{entity_id}"),)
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
    if deleted:
        entity = replace(entity, deleted_at=NOW)
    return entity


async def _index_rows(
    runtime: Runtime,
    archive_id: str | None = None,
) -> tuple[TextSearchHit, ...]:
    async def call() -> tuple[TextSearchHit, ...]:
        index = runtime.text_index
        assert index is not None
        return index.list(archive_id=archive_id)

    return await runtime._call_on_loop(call())


async def _search_http(
    info: Any,
    token: str,
    archive_id: str,
    query: str,
) -> dict[str, Any]:
    status, payload = _request(
        info.api_url + f"/api/v1/archives/{archive_id}/search/text",
        method="POST",
        token=token,
        payload={"query": query, "limit": 50},
    )
    assert status == 200, payload
    return payload


def _entries(metadata: dict[str, object]) -> int:
    value = metadata["entries"]
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


async def test_storage_decorator_direct_upsert_update_delete_tombstone_bulk_and_sessions(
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
    runtime = Runtime(
        tmp_path / "data",
        text_index_path=tmp_path / "indices" / "text.sqlite",
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        assert runtime.text_index is not None
        initial_entries = _entries(info.text_index)

        # Direct storage upsert live entity is searchable without rebuild.
        live = await _make_entity(runtime, entity_id="direct-1", title="directkeyword alpha")
        errors = await storage.upsert(live)
        assert not errors
        assert _entries(runtime.text_index_metadata) == initial_entries + 1
        assert "warning" not in runtime.text_index_metadata
        found = await _search_http(info, reader, "legacy", "directkeyword")
        assert [hit["id"] for hit in found["hits"]] == ["direct-1"]

        # Direct update replaces rows without duplicates.
        stored = await storage.get(EntityId("direct-1"), archive_id="legacy")
        assert stored is not None
        updated = replace(
            stored,
            facets={
                **stored.facets,
                "hellen.session.session_title": (TextValue(value="updatedkeyword beta"),),
            },
        )
        errors = await storage.upsert(updated)
        assert not errors
        assert (await _search_http(info, reader, "legacy", "directkeyword"))["hits"] == []
        changed = await _search_http(info, reader, "legacy", "updatedkeyword")
        assert [hit["id"] for hit in changed["hits"]] == ["direct-1"]
        rows = await _index_rows(runtime, "legacy")
        title_rows = [
            row
            for row in rows
            if str(row.entity_id) == "direct-1" and row.axis == "hellen.session.session_title"
        ]
        assert len(title_rows) == 1
        assert title_rows[0].text == "updatedkeyword beta"

        # Archive scope: same entity id in another archive stays isolated.
        arc_entity = await _make_entity(
            runtime,
            entity_id="direct-1",
            title="directkeyword arc",
            archive_id="arc-a",
        )
        errors = await storage.upsert(arc_entity)
        assert not errors
        assert (await _search_http(info, reader, "legacy", "directkeyword"))["hits"] == []
        arc_hits = await _search_http(info, reader, "arc-a", "directkeyword")
        assert [hit["id"] for hit in arc_hits["hits"]] == ["direct-1"]
        assert arc_hits["hits"][0]["archive_id"] == "arc-a"
        assert await storage.delete(EntityId("direct-1"), archive_id="legacy") is True
        assert (await _search_http(info, reader, "legacy", "updatedkeyword"))["hits"] == []
        arc_after = await _search_http(info, reader, "arc-a", "directkeyword")
        assert [hit["id"] for hit in arc_after["hits"]] == ["direct-1"]

        # Direct tombstone upsert removes rows from text index.
        tomb = await _make_entity(runtime, entity_id="tomb-direct", title="tombkeyword live")
        assert not await storage.upsert(tomb)
        assert [
            hit["id"] for hit in (await _search_http(info, reader, "legacy", "tombkeyword"))["hits"]
        ] == ["tomb-direct"]
        stored_tomb = await storage.get(EntityId("tomb-direct"), archive_id="legacy")
        assert stored_tomb is not None
        assert not await storage.upsert(replace(stored_tomb, deleted_at=NOW))
        assert (await _search_http(info, reader, "legacy", "tombkeyword"))["hits"] == []
        tomb_rows = await _index_rows(runtime, "legacy")
        assert not any(str(row.entity_id) == "tomb-direct" for row in tomb_rows)

        # Direct delete removes rows; repeat delete is idempotent.
        deleted_entity = await _make_entity(
            runtime,
            entity_id="del-direct",
            title="delkeyword live",
        )
        assert not await storage.upsert(deleted_entity)
        assert [
            hit["id"] for hit in (await _search_http(info, reader, "legacy", "delkeyword"))["hits"]
        ] == ["del-direct"]
        assert await storage.delete(EntityId("del-direct"), archive_id="legacy") is True
        assert (await _search_http(info, reader, "legacy", "delkeyword"))["hits"] == []
        assert await storage.delete(EntityId("del-direct"), archive_id="legacy") is False
        del_rows = await _index_rows(runtime, "legacy")
        assert not any(str(row.entity_id) == "del-direct" for row in del_rows)

        # bulk_upsert syncs live rows and removes tombstones.
        bulk_live = await _make_entity(
            runtime,
            entity_id="bulk-live",
            title="bulkkeyword live",
        )
        bulk_tomb = await _make_entity(
            runtime,
            entity_id="bulk-tomb",
            title="bulkkeyword tomb",
            deleted=True,
        )
        assert not await storage.bulk_upsert([bulk_live, bulk_tomb])
        bulk_hits = await _search_http(info, reader, "legacy", "bulkkeyword")
        assert [hit["id"] for hit in bulk_hits["hits"]] == ["bulk-live"]
        bulk_rows = await _index_rows(runtime, "legacy")
        assert not any(str(row.entity_id) == "bulk-tomb" for row in bulk_rows)

        # Internal session/participant storage writes are indexed too.
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={
                "role": "role-assistant",
                "cwd": str(tmp_path),
                "participants": [
                    {
                        "participant_id": "p-direct",
                        "kind": "user",
                        "display_name": "Decorated Participant",
                    }
                ],
            },
        )
        assert status == 201, created
        session_id = str(created["id"])
        participant_hits = await _search_http(info, reader, "legacy", "Decorated")
        assert any(
            hit["archive_id"] == "legacy"
            and hit["axis"] == "hellen.session.participant_display_name"
            for hit in participant_hits["hits"]
        )
        participant_id_hits = await _search_http(info, reader, "legacy", "p-direct")
        assert any(
            hit["archive_id"] == "legacy" and hit["axis"] == "hellen.session.participant_id"
            for hit in participant_id_hits["hits"]
        )
        session_entity = next(
            (
                entity
                for entity in await storage.list_entities(
                    include_deleted=False,
                    archive_id="legacy",
                )
                if str(entity.id) == session_id
            ),
            None,
        )
        assert session_entity is not None
        title_values = session_entity.facets.get("hellen.session.session_title") or ()
        if title_values:
            title_value = title_values[0]
            title_text = str(
                title_value.value if isinstance(title_value, TextValue) else title_value
            )
        else:
            title_text = "Decorated Session Title"
            updated_session = replace(
                session_entity,
                facets={
                    **session_entity.facets,
                    "hellen.session.session_title": (TextValue(value=title_text),),
                },
            )
            errors = await storage.upsert(updated_session)
            assert not errors, errors
        session_rows = await _index_rows(runtime, "legacy")
        assert any(
            str(row.entity_id) == session_id
            and row.axis == "hellen.session.session_title"
            and row.text == title_text
            for row in session_rows
        )
        title_hits = await _search_http(info, reader, "legacy", title_text)
        assert any(
            hit["id"] == session_id and hit["axis"] == "hellen.session.session_title"
            for hit in title_hits["hits"]
        )
        # Shared metadata/capabilities reflect direct writes; safe entries.
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        caps_meta = caps["text_index"]
        assert isinstance(caps_meta, dict)
        assert caps_meta["enabled"] is True
        assert caps_meta["entries"] == _entries(runtime.text_index_metadata)
        assert "warning" not in caps_meta
        assert caps["config"]["text_index"] == caps_meta
        ready = ready_payload(info)["text_index"]
        assert isinstance(ready, dict)
        assert ready["enabled"] is True
    finally:
        runtime.stop()


async def test_storage_decorator_disabled_noop_preserves_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        assert runtime.text_index is None
        entity = await _make_entity(runtime, entity_id="disabled-doc", title="no index")
        assert not await storage.upsert(entity)
        stored = await storage.get(EntityId("disabled-doc"), archive_id="legacy")
        assert stored is not None
        assert await storage.delete(EntityId("disabled-doc"), archive_id="legacy") is True
        assert runtime.text_index_metadata == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert info.text_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert "warning" not in runtime.text_index_metadata
    finally:
        runtime.stop()


class FailingTextIndex(ITextSearchIndex):
    def __init__(self, real: ITextSearchIndex) -> None:
        self.real = real
        self.calls: list[str] = []

    def upsert(self, entity: Entity, axes: Sequence[str] | None = None) -> None:
        self.calls.append("upsert")
        raise RuntimeError("sensitive-decorator-error-message")

    def delete(
        self,
        entity: Entity | EntityId | str,
        archive_id: str | None = None,
    ) -> bool:
        self.calls.append("delete")
        raise RuntimeError("sensitive-decorator-error-message")

    def clear(self, archive_id: str | None = "legacy") -> None:
        self.calls.append("clear")
        raise RuntimeError("sensitive-decorator-error-message")

    def rebuild(self, entities: Any, axes: Any = None) -> None:
        self.calls.append("rebuild")
        raise RuntimeError("sensitive-decorator-error-message")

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


async def test_storage_decorator_index_error_is_best_effort_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
    }
    runtime = Runtime(
        tmp_path / "data",
        text_index_path=tmp_path / "text.sqlite",
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        storage = runtime.archive_storage
        assert storage is not None
        real_index = runtime.text_index
        assert real_index is not None
        failing = FailingTextIndex(real_index)
        runtime._text_index = failing
        entity = await _make_entity(
            runtime,
            entity_id="fail-direct",
            title="failkeyword direct",
        )
        errors = await storage.upsert(entity)
        assert not errors
        stored = await storage.get(EntityId("fail-direct"), archive_id="legacy")
        assert stored is not None
        assert "upsert" in failing.calls
        metadata_warning = runtime.text_index_metadata["warning"]
        assert isinstance(metadata_warning, str)
        assert "text_index_sync_failed" in metadata_warning
        assert "sensitive-decorator-error-message" not in json.dumps(runtime.text_index_metadata)
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        cap_warning = caps["text_index"]["warning"]
        assert isinstance(cap_warning, str)
        assert "text_index_sync_failed" in cap_warning
        assert "sensitive-decorator-error-message" not in json.dumps(caps)
        assert await storage.delete(EntityId("fail-direct"), archive_id="legacy") is True
        assert "delete" in failing.calls
        assert await storage.get(EntityId("fail-direct"), archive_id="legacy") is None

        # Recover with real index: next successful sync clears warning and works.
        runtime._text_index = real_index
        recovered = await _make_entity(
            runtime,
            entity_id="recover-direct",
            title="recoverkeyword direct",
        )
        assert not await storage.upsert(recovered)
        assert "warning" not in runtime.text_index_metadata
        hits = await _search_http(info, reader, "legacy", "recoverkeyword")
        assert [hit["id"] for hit in hits["hits"]] == ["recover-direct"]
        assert _entries(runtime.text_index_metadata) >= 1
    finally:
        runtime.stop()
