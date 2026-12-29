"""tau: import creates target archive catalog card; metadata/fallback/rollback."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

from hellen_runtime.events import RuntimeEvent, Subscription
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


async def _subscribe(runtime: Runtime) -> Subscription:
    async def subscribe() -> Subscription:
        return await runtime._events.subscribe()

    return await runtime._call_on_loop(subscribe())


async def _unsubscribe(runtime: Runtime, subscription: Subscription) -> None:
    async def unsubscribe() -> None:
        await runtime._events.unsubscribe(subscription)

    await runtime._call_on_loop(unsubscribe())


async def _next_event(runtime: Runtime, subscription: Subscription) -> RuntimeEvent:
    async def get() -> RuntimeEvent | None:
        return await subscription.get()

    event = await asyncio.wait_for(runtime._call_on_loop(get()), timeout=2.0)
    if event is None:
        raise AssertionError("subscription closed")
    return event


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    entities = await runtime.session_engine.list(include_deleted=True)
    for entity in entities:
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
) -> None:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/import-card/{entity_id}"),)
        else:
            facets[axis] = values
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


async def _card_ids(info: Any, token: str) -> list[str]:
    status, listed = _request(info.api_url + "/api/v1/archives", token=token)
    assert status == 200
    return [str(item["archive_id"]) for item in listed["archives"]]


async def test_import_creates_card_from_source_metadata_event_and_reopen(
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
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        status, source_card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "src-card",
                "title": "Source Title",
                "description": "Source Description",
                "primary_type_id": "acme.notes",
                "type_version": "2.3.4",
                "owner": "alice",
                "tags": ["work", "important"],
                "favorite": True,
                "icon": "folder",
                "color": "#123456",
                "status": "archived",
                "created_at": "2020-01-01T00:00:00Z",
                "updated_at": "2020-01-01T00:00:00Z",
            },
        )
        assert status == 201
        await _seed_entity(runtime, archive_id="src-card", entity_id="source-entity")
        status, exported = _request(base + "/src-card/export", token=reader)
        assert status == 200

        subscription = await _subscribe(runtime)
        try:
            status, imported = _request(
                base + "/import",
                method="POST",
                token=writer,
                payload={"bundle": exported, "target_archive_id": "dst-card"},
            )
            assert status == 201
            assert imported["archive_id"] == "dst-card"
            assert imported["source_archive_id"] == "src-card"
            card = imported["card"]
            assert card["archive_id"] == "dst-card"
            assert card["title"] == "Source Title"
            assert card["description"] == "Source Description"
            assert card["primary_type_id"] == "acme.notes"
            assert card["type_id"] == "acme.notes"
            assert card["type_version"] == "2.3.4"
            assert card["owner"] == "alice"
            assert card["tags"] == ["work", "important"]
            assert card["favorite"] is True
            assert card["icon"] == "folder"
            assert card["color"] == "#123456"
            assert card["status"] == "active"
            assert card["object_count"] == 1
            assert card["storage_bytes"] == 0
            assert card["rev"] >= 1
            assert card["created_at"] != "2020-01-01T00:00:00Z"
            assert card["updated_at"] != "2020-01-01T00:00:00Z"
            event = await _next_event(runtime, subscription)
            assert event.type == "archive.card.created"
            assert event.data["archive_id"] == "dst-card"
            assert event.data["title"] == "Source Title"
            assert event.data["type_id"] == "acme.notes"
            assert event.data["status"] == "active"
            assert event.data["owner"] == "alice"
            assert event.data["favorite"] is True
            assert event.data["rev"] == card["rev"]
            assert event.data["object_count"] == 1
            assert event.data["storage_bytes"] == 0
        finally:
            await _unsubscribe(runtime, subscription)

        # Card is visible via GET and list; source card untouched.
        status, fetched = _request(base + "/dst-card", token=reader)
        assert status == 200
        assert fetched["archive_id"] == "dst-card"
        assert fetched["title"] == "Source Title"
        assert fetched["description"] == "Source Description"
        assert fetched["owner"] == "alice"
        assert fetched["favorite"] is True
        assert fetched["status"] == "active"
        assert "dst-card" in await _card_ids(info, reader)
        status, source = _request(base + "/src-card", token=reader)
        assert status == 200
        assert source["title"] == "Source Title"
        assert source["status"] == "archived"
        assert source["created_at"] == "2020-01-01T00:00:00Z"
        # Imported entities are visible in target archive.
        status, entities = _request(base + "/dst-card/entities", token=reader)
        assert status == 200
        assert [item["id"] for item in entities["entities"]] == ["source-entity"]
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, fetched = _request(base + "/dst-card", token=reader)
        assert status == 200
        assert fetched["title"] == "Source Title"
        assert fetched["owner"] == "alice"
        assert fetched["tags"] == ["work", "important"]
        assert fetched["favorite"] is True
        assert fetched["status"] == "active"
        assert "dst-card" in await _card_ids(reopened_info, reader)
        status, entities = _request(base + "/dst-card/entities", token=reader)
        assert status == 200
        assert [item["id"] for item in entities["entities"]] == ["source-entity"]
    finally:
        reopened.stop()


async def test_import_card_fallback_metadata_failed_import_no_card_and_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        storage: Any = runtime.archive_storage
        assert storage is not None
        await _seed_entity(runtime, archive_id="src-nocard", entity_id="fallback-entity")
        status, exported = _request(base + "/src-nocard/export", token=reader)
        assert status == 200
        assert exported["archive_id"] == "src-nocard"

        # Fallback card: title=target id, primary_type_id=hellen.session, owner=principal.
        status, imported = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "dst-fallback"},
        )
        assert status == 201
        card = imported["card"]
        assert card["archive_id"] == "dst-fallback"
        assert card["title"] == "dst-fallback"
        assert card["description"] == ""
        assert card["primary_type_id"] == "hellen.session"
        assert card["owner"] == "user:aw"
        assert card["tags"] == []
        assert card["favorite"] is False
        assert card["icon"] is None
        assert card["color"] is None
        assert card["status"] == "active"
        assert card["object_count"] == 1
        assert card["storage_bytes"] == 0
        status, fetched = _request(base + "/dst-fallback", token=reader)
        assert status == 200
        assert fetched["title"] == "dst-fallback"
        assert fetched["owner"] == "user:aw"
        assert fetched["type_id"] == "hellen.session"
        assert "dst-fallback" in await _card_ids(info, reader)

        # Failed import (invalid bundle) leaves no card.
        invalid_status, problem = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={
                "bundle": {**exported, "format": "bad-format"},
                "target_archive_id": "dst-invalid",
            },
        )
        assert invalid_status == 400
        assert problem["code"] in {"archive_bundle_error", "bad_request"}
        status, not_found = _request(base + "/dst-invalid", token=reader)
        assert status == 404
        assert not_found["code"] == "archive_not_found"
        assert "dst-invalid" not in await _card_ids(info, reader)
        assert (
            await storage.list_entities(
                include_deleted=True,
                archive_id="dst-invalid",
            )
            == ()
        )
        # Reserved target leaves no card.
        status, reserved = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "hellen.catalog"},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"

        # Duplicate non-empty target -> 409 archive_not_empty, one card only.
        status, first_dup = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "dst-dup"},
        )
        assert status == 201
        assert first_dup["card"]["archive_id"] == "dst-dup"
        before_entities = await storage.list_entities(
            include_deleted=True,
            archive_id="dst-dup",
        )
        status, duplicate = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "dst-dup"},
        )
        assert status == 409
        assert duplicate["code"] == "archive_not_empty"
        after_entities = await storage.list_entities(
            include_deleted=True,
            archive_id="dst-dup",
        )
        assert after_entities == before_entities
        assert (await _card_ids(info, reader)).count("dst-dup") == 1
        status, dup_card = _request(base + "/dst-dup", token=reader)
        assert status == 200
        assert dup_card["title"] == "dst-dup"

        # Card create conflict after import: rollback imported entities, 409, card preserved.
        status, preexisting = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "dst-preexisting",
                "title": "Existing Card",
                "owner": "bob",
                "primary_type_id": "hellen.session",
                "created_at": "2020-01-01T00:00:00Z",
                "updated_at": "2020-01-01T00:00:00Z",
            },
        )
        assert status == 201
        assert (
            await storage.list_entities(
                include_deleted=True,
                archive_id="dst-preexisting",
            )
            == ()
        )
        status, conflict = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={
                "bundle": exported,
                "target_archive_id": "dst-preexisting",
            },
        )
        assert status == 409
        assert conflict["code"] == "archive_conflict"
        assert (
            await storage.list_entities(
                include_deleted=True,
                archive_id="dst-preexisting",
            )
            == ()
        )
        status, existing_card = _request(base + "/dst-preexisting", token=reader)
        assert status == 200
        assert existing_card["title"] == "Existing Card"
        assert existing_card["owner"] == "bob"
        assert (await _card_ids(info, reader)).count("dst-preexisting") == 1

        # Duplicate empty target: first import creates card; second conflicts/rolls back.
        status, empty_source_card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "empty-source-card",
                "title": "Empty Source",
                "primary_type_id": "hellen.session",
                "created_at": "2020-01-01T00:00:00Z",
                "updated_at": "2020-01-01T00:00:00Z",
            },
        )
        assert status == 201
        status, empty_bundle = _request(base + "/empty-source-card/export", token=reader)
        assert status == 200
        assert empty_bundle["entities"] == []
        status, empty_import = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": empty_bundle, "target_archive_id": "dst-empty"},
        )
        assert status == 201
        assert empty_import["card"]["archive_id"] == "dst-empty"
        assert empty_import["card"]["title"] == "Empty Source"
        status, empty_duplicate = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": empty_bundle, "target_archive_id": "dst-empty"},
        )
        assert status == 409
        assert empty_duplicate["code"] == "archive_conflict"
        status, empty_card = _request(base + "/dst-empty", token=reader)
        assert status == 200
        assert empty_card["title"] == "Empty Source"
        assert (await _card_ids(info, reader)).count("dst-empty") == 1
    finally:
        runtime.stop()
