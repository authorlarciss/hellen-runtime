"""tau: text search filters stale tombstones/missing and dedups visible hits."""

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
from hellen_storage.psi.contracts.alpha import TextSearchQuery

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_SETTINGS_WRITE,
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


async def _direct_search(
    runtime: Runtime,
    query: str,
    *,
    limit: int = 50,
) -> tuple[Any, ...]:
    async def call() -> tuple[Any, ...]:
        index = runtime.text_index
        assert index is not None
        return index.search(TextSearchQuery(query=query, archive_id="legacy", limit=limit))

    return await runtime._call_on_loop(call())


async def _inject_non_searchable_entry(
    runtime: Runtime,
    entity: Entity,
    axis: str,
) -> None:
    async def call() -> None:
        index = runtime.text_index
        assert index is not None
        index.upsert(entity, axes=(axis,))

    await runtime._call_on_loop(call())


async def _inject_index_entry(
    runtime: Runtime,
    entity: Entity,
    axis: str,
) -> None:
    async def call() -> None:
        index = runtime.text_index
        assert index is not None
        index.upsert(entity, axes=(axis,))

    await runtime._call_on_loop(call())


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    for entity in await runtime.session_engine.list(include_deleted=True):
        if str(entity.kind) == "hellen.session.session":
            return entity
    raise AssertionError("no session template entity")


async def _seed_entity(
    runtime: Runtime,
    *,
    entity_id: str,
    title: str,
    cwd: str | None = None,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "hellen.session.session_title":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=cwd or f"/stale/{entity_id}"),)
        else:
            facets[axis] = values
    facets["hellen.session.session_title"] = (TextValue(value=title),)
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        archive_id="legacy",
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    return entity


async def test_search_filters_stale_tombstone_missing_dedup_limit_and_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    settings_writer = "settings-writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
    }
    data_dir = tmp_path / "data"
    index_path = tmp_path / "text-index" / "fts.sqlite"

    # Seed runtime: live + stale candidates + participant for multi-axis dedup.
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    seed_info = await seed_runtime.start()
    try:
        status, created = _request(
            seed_info.api_url + "/api/v1/sessions",
            method="POST",
            token=seed_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        sid = str(created["id"])
        status, _ = _request(
            seed_info.api_url + f"/api/v1/sessions/{sid}/participants",
            method="POST",
            token=seed_info.token,
            payload={
                "participant_id": "alice",
                "kind": "agent",
                "display_name": "Alice Worker",
            },
        )
        assert status == 201
        for entity_id, title, cwd in (
            ("live-a", "shared live alpha", None),
            ("live-b", "shared live beta", None),
            ("live-c", "shared live gamma", None),
            ("hidden-only", "other live document", "/hiddenunique"),
            ("stale-tomb", "shared shared shared stale", None),
            ("stale-missing", "shared shared missing", None),
        ):
            await _seed_entity(
                seed_runtime,
                entity_id=entity_id,
                title=title,
                cwd=cwd,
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
        base = info.api_url
        search_url = base + "/api/v1/archives/legacy/search/text"
        storage: Any = runtime.archive_storage
        assert storage is not None
        assert runtime.text_index is not None

        # Inject a stale non-searchable-axis entry into FTS to prove snapshot
        # filtering (session_cwd is not searchable in schema).
        hidden_entity = await storage.get(EntityId("hidden-only"), archive_id="legacy")
        assert hidden_entity is not None
        await _inject_non_searchable_entry(
            runtime,
            hidden_entity,
            "hellen.session.session_cwd",
        )
        assert await _direct_search(runtime, "hiddenunique")

        # Tombstone one indexed entity and hard-delete another after bootstrap:
        # the storage decorator removes their FTS rows; inject stale FTS rows
        # directly to prove endpoint stale filtering and rebuild cleanup.
        stale_tomb = await storage.get(EntityId("stale-tomb"), archive_id="legacy")
        stale_missing = await storage.get(EntityId("stale-missing"), archive_id="legacy")
        assert stale_tomb is not None
        assert stale_missing is not None
        errors = await storage.upsert(replace(stale_tomb, deleted_at=NOW))
        assert not errors, errors
        await storage.delete(EntityId("stale-missing"), archive_id="legacy")
        await _inject_index_entry(
            runtime,
            stale_tomb,
            "hellen.session.session_title",
        )
        await _inject_index_entry(
            runtime,
            stale_missing,
            "hellen.session.session_title",
        )
        direct_shared = await _direct_search(runtime, "shared")
        direct_ids = {str(hit.entity_id) for hit in direct_shared}
        assert {"stale-tomb", "stale-missing"}.issubset(direct_ids)

        # Endpoint filters stale + non-searchable-axis hits, dedups and limits.
        status, filtered = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "shared", "limit": 50},
        )
        assert status == 200
        filtered_ids = [hit["id"] for hit in filtered["hits"]]
        assert set(filtered_ids) == {"live-a", "live-b", "live-c"}
        assert "stale-tomb" not in filtered_ids
        assert "stale-missing" not in filtered_ids
        assert filtered["count"] == 3
        assert all(
            set(hit) == {"id", "archive_id", "axis", "text", "score", "snippet"}
            for hit in filtered["hits"]
        )
        # Limit applies after stale filtering (stale entries rank above live).
        status, limited = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "shared", "limit": 2},
        )
        assert status == 200
        assert limited["count"] == 2
        assert len(limited["hits"]) == 2
        assert all(
            hit["id"].startswith("live-") or hit["id"] == "hidden-doc" for hit in limited["hits"]
        )
        assert all(hit["id"] not in {"stale-tomb", "stale-missing"} for hit in limited["hits"])

        # Non-searchable cwd entry is not exposed.
        status, hidden = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "hiddenunique"},
        )
        assert status == 200
        assert hidden["hits"] == []

        # Multi-axis participant match dedups to one endpoint hit (best score).
        direct_alice = await _direct_search(runtime, "alice")
        assert len(direct_alice) >= 2
        assert len({str(hit.entity_id) for hit in direct_alice}) == 1
        status, deduped = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "alice"},
        )
        assert status == 200
        assert deduped["count"] == 1
        assert len(deduped["hits"]) == 1
        assert deduped["hits"][0]["archive_id"] == "legacy"
        assert deduped["hits"][0]["axis"] in {
            "hellen.session.participant_id",
            "hellen.session.participant_display_name",
        }

        # Snippet remains safe on live hit.
        status, snippet = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "shared", "limit": 1, "snippet": True},
        )
        assert status == 200
        assert len(snippet["hits"]) == 1
        assert snippet["hits"][0]["snippet"] is not None
        assert "<mark>" in snippet["hits"][0]["snippet"]

        # Rebuild builder excludes tombstones/missing and non-searchable axes.
        status, rebuilt = _request(
            base + "/api/v1/text-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert rebuilt["rebuilt"] is True
        direct_after = await _direct_search(runtime, "shared")
        after_ids = {str(hit.entity_id) for hit in direct_after}
        assert after_ids == {"live-a", "live-b", "live-c"}
        assert not await _direct_search(runtime, "hiddenunique")
        status, live_after = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "shared", "limit": 50},
        )
        assert status == 200
        assert {hit["id"] for hit in live_after["hits"]} == {
            "live-a",
            "live-b",
            "live-c",
        }
        status, live_one = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "shared", "limit": 1},
        )
        assert status == 200
        assert len(live_one["hits"]) == 1
        assert live_one["hits"][0]["id"] in {"live-a", "live-b", "live-c"}
    finally:
        runtime.stop()
