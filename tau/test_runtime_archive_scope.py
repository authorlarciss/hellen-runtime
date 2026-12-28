"""tau: runtime session/catalog archive scope separation and safe migration."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_agora.beta.public import ArchiveEngine, ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_agora.psi.contracts.alpha import (
    ARCHIVE_CATALOG_MANIFEST,
    CATALOG_ARCHIVE_ID,
)
from hellen_agora.psi.contracts.beta import ARCHIVE_CARD_KIND, DEFAULT_ARCHIVE_ID
from hellen_axis.psi.contracts.alpha import EntityId, ReferenceValue
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    DynOwner,
    Note,
    NoteId,
    Session,
    SessionId,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
SESSION_KIND = "hellen.session.session"


def _clear_env(monkeypatch: Any) -> None:
    for name in (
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


async def _seed_session(
    data_dir: Path,
    session_id: str,
    *,
    scope: str,
    cwd: str,
    with_note: bool = False,
) -> None:
    storage = StorageResolver().make_json_storage(data_dir / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
        archive_id=scope,
    )
    store = ArchiveSessionStore(engine)
    await store.ensure_schema()
    session = Session(
        id=SessionId(session_id),
        role="role-assistant",
        cwd=cwd,
        created_at=NOW,
    )
    await store.create_session(session)
    if with_note:
        await store.append_note(
            SessionId(session_id),
            Note(
                id=NoteId(f"{session_id}-note"),
                session_id=SessionId(session_id),
                text="migrated note",
                created_at=NOW,
                owner=DynOwner.SHARED,
            ),
        )


async def _seed_catalog_scope_session(
    data_dir: Path,
    session_id: str,
    *,
    cwd: str,
    with_note: bool = False,
) -> None:
    """Seed non-card entities in hellen.catalog (bug-era archive scope)."""
    temp_id = f"seed-{session_id}"
    await _seed_session(
        data_dir,
        temp_id,
        scope="legacy",
        cwd=cwd,
        with_note=with_note,
    )
    raw = StorageResolver().make_json_storage(data_dir / "ledger")
    legacy_entities = await raw.list_entities(include_deleted=True, archive_id="legacy")
    wanted_ids = {temp_id}
    if with_note:
        wanted_ids.add(f"{temp_id}-note")
    selected = [item for item in legacy_entities if str(item.id) in wanted_ids]
    assert len(selected) == len(wanted_ids)

    def rewrite(entity: Any) -> Any:
        facets: dict[str, tuple[Any, ...]] = {}
        for axis, values in entity.facets.items():
            new_values = []
            for value in values:
                if isinstance(value, ReferenceValue) and str(value.target) == temp_id:
                    new_values.append(replace(value, target=EntityId(session_id)))
                else:
                    new_values.append(value)
            facets[axis] = tuple(new_values)
        new_id = session_id if str(entity.id) == temp_id else f"{session_id}-note"
        return replace(
            entity,
            id=EntityId(new_id),
            archive_id="hellen.catalog",
            rev=0,
            facets=facets,
        )

    copies = [rewrite(item) for item in selected]
    errors = await raw.bulk_upsert(copies)
    assert not errors, errors
    for item in selected:
        await raw.delete(item.id, archive_id="legacy")


def _card_payload(archive_id: str, *, title: str = "Catalog Card") -> dict[str, Any]:
    return {
        "archive_id": archive_id,
        "title": title,
        "primary_type_id": "hellen.session",
        "owner": "alice",
        "created_at": "2026-01-01T10:00:00Z",
        "updated_at": "2026-01-01T10:00:00Z",
    }


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


def _session_ids(body: dict[str, Any]) -> list[str]:
    return [str(item["id"]) for item in body["sessions"]]


def _entity_ids(body: dict[str, Any]) -> list[str]:
    return [str(item) for item in body["ids"]]


async def test_legacy_sessions_visible_new_sessions_legacy_and_cards_only_archives(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    await _seed_session(
        data_dir,
        "legacy-session",
        scope=DEFAULT_ARCHIVE_ID,
        cwd="/legacy-work",
    )
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        assert runtime.session_engine is not None
        assert runtime.catalog_engine is not None
        assert runtime.archive_engine is runtime.session_engine
        assert runtime._archive_engine is runtime.session_engine
        assert runtime.session_engine.archive_id == DEFAULT_ARCHIVE_ID == "legacy"
        assert runtime.catalog_engine.archive_id == str(CATALOG_ARCHIVE_ID) == "hellen.catalog"
        assert runtime.session_engine.storage is runtime.catalog_engine.storage
        assert runtime.session_engine.registry is runtime.catalog_engine.registry
        assert info.archives["session_archive_id"] == "legacy"
        assert info.archives["catalog_archive_id"] == "hellen.catalog"
        ready = ready_payload(info)
        assert _dict(ready["archives"])["session_archive_id"] == "legacy"

        # Existing legacy session is visible after bootstrap; no replacement
        # default session gets invented in another archive.
        status, listed = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        assert "legacy-session" in _session_ids(listed)
        assert len(_session_ids(listed)) == 1
        status, legacy = _request(
            info.api_url + "/api/v1/sessions/legacy-session",
            token=info.token,
        )
        assert status == 200
        assert legacy["cwd"] == "/legacy-work"

        # New sessions are stored in legacy scope, not catalog scope.
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path / "new-cwd")},
        )
        assert status == 201
        new_session_id = str(created["id"])
        legacy_entity = await runtime.session_engine.get(EntityId(new_session_id))
        assert legacy_entity is not None
        assert legacy_entity.archive_id == "legacy"
        assert await runtime.catalog_engine.get(EntityId(new_session_id)) is None
        status, listed = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        assert {"legacy-session", new_session_id} <= set(_session_ids(listed))

        # Sessions API on /entities shows both legacy sessions.
        status, entities = _request(
            info.api_url + "/api/v1/entities?kind=session&limit=100",
            token=info.token,
        )
        assert status == 200
        assert {"legacy-session", new_session_id} <= set(_entity_ids(entities))
        assert entities["total"] >= 2

        # Catalog card lives only in catalog scope and is served by /archives.
        status, card = _request(
            info.api_url + "/api/v1/archives",
            method="POST",
            token=info.token,
            payload=_card_payload("card-only"),
        )
        assert status == 201
        assert card["archive_id"] == "card-only"
        card_entity = await runtime.catalog_engine.get(EntityId("card-only"))
        assert card_entity is not None
        assert card_entity.archive_id == "hellen.catalog"
        assert str(card_entity.kind) == str(ARCHIVE_CARD_KIND)
        assert await runtime.session_engine.get(EntityId("card-only")) is None
        status, archived = _request(
            info.api_url + "/api/v1/archives/card-only",
            token=info.token,
        )
        assert status == 200
        assert archived["archive_id"] == "card-only"

        # /api/v1/entities must not expose catalog cards (all or kind query).
        status, all_entities = _request(
            info.api_url + "/api/v1/entities?limit=200",
            token=info.token,
        )
        assert status == 200
        assert "card-only" not in _entity_ids(all_entities)
        status, card_entities = _request(
            info.api_url + "/api/v1/entities?kind=archive_card&limit=200",
            token=info.token,
        )
        assert status == 200
        assert card_entities["total"] == 0
        assert _entity_ids(card_entities) == []
        status, card_by_id = _request(
            info.api_url + "/api/v1/entities/card-only",
            token=info.token,
        )
        assert status == 404

        # Shared schema contains both manifests and does not break session writes.
        schema = await runtime.session_engine.storage.get_schema()
        axis_names = {axis.name for axis in schema.user_axes}
        assert set(manifest().canonical_axis_ids) <= axis_names
        assert set(ARCHIVE_CATALOG_MANIFEST.canonical_axis_ids) <= axis_names
        kinds = {str(policy.kind) for policy in schema.kind_policies}
        assert SESSION_KIND in kinds
        assert str(ARCHIVE_CARD_KIND) in kinds
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{new_session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello after scope split"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "echo: hello after scope split"
        assert (await runtime.session_engine.get(EntityId("card-only"))) is None
        status, archived = _request(
            info.api_url + "/api/v1/archives/card-only",
            token=info.token,
        )
        assert status == 200
    finally:
        runtime.stop()

    # Reopen keeps legacy sessions in legacy and cards only in catalog/archives.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        assert reopened.session_engine is not None
        assert reopened.catalog_engine is not None
        assert reopened.session_engine.archive_id == "legacy"
        assert reopened.catalog_engine.archive_id == "hellen.catalog"
        status, listed = _request(
            reopened_info.api_url + "/api/v1/sessions",
            token=reopened_info.token,
        )
        assert status == 200
        assert {"legacy-session", new_session_id} <= set(_session_ids(listed))
        status, card = _request(
            reopened_info.api_url + "/api/v1/archives/card-only",
            token=reopened_info.token,
        )
        assert status == 200
        status, card_entities = _request(
            reopened_info.api_url + "/api/v1/entities?kind=archive_card&limit=200",
            token=reopened_info.token,
        )
        assert status == 200
        assert card_entities["total"] == 0
        status, created_after = _request(
            reopened_info.api_url + "/api/v1/sessions",
            method="POST",
            token=reopened_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path / "reopen-cwd")},
        )
        assert status == 201
        after_entity = await reopened.session_engine.get(EntityId(str(created_after["id"])))
        assert after_entity is not None
        assert after_entity.archive_id == "legacy"
        assert await reopened.catalog_engine.get(EntityId(str(created_after["id"]))) is None
    finally:
        reopened.stop()


async def test_bug_era_catalog_non_card_entities_migrate_safely_to_legacy(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    await _seed_session(
        data_dir,
        "old-legacy",
        scope="legacy",
        cwd="/old-legacy",
    )
    await _seed_catalog_scope_session(
        data_dir,
        "bug-catalog",
        cwd="/bug-catalog",
        with_note=True,
    )
    raw = StorageResolver().make_json_storage(data_dir / "ledger")
    before_catalog = await raw.list_entities(
        include_deleted=True,
        archive_id="hellen.catalog",
    )
    assert {"bug-catalog", "bug-catalog-note"} <= {str(item.id) for item in before_catalog}

    runtime = Runtime(data_dir)
    info = await runtime.start()
    raw = StorageResolver().make_json_storage(data_dir / "ledger")
    try:
        assert runtime.session_engine is not None
        assert runtime.catalog_engine is not None
        status, listed = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        assert {"old-legacy", "bug-catalog"} <= set(_session_ids(listed))
        status, bug_session = _request(
            info.api_url + "/api/v1/sessions/bug-catalog",
            token=info.token,
        )
        assert status == 200
        assert bug_session["cwd"] == "/bug-catalog"
        # Session engine now sees migrated session and note in legacy scope.
        for entity_id in ("bug-catalog", "bug-catalog-note"):
            entity = await runtime.session_engine.get(EntityId(entity_id))
            assert entity is not None, entity_id
            assert entity.archive_id == "legacy"
            assert await raw.get(EntityId(entity_id), archive_id="hellen.catalog") is None
        status, notes = _request(
            info.api_url + "/api/v1/sessions/bug-catalog/notes?active_only=false",
            token=info.token,
        )
        assert status == 200
        assert [item["id"] for item in notes["notes"]] == ["bug-catalog-note"]
        remaining_catalog = await raw.list_entities(
            include_deleted=True,
            archive_id="hellen.catalog",
        )
        non_cards = [item for item in remaining_catalog if str(item.kind) != str(ARCHIVE_CARD_KIND)]
        assert non_cards == []
        # Migrated session accepts normal runtime operations.
        status, sent = _request(
            info.api_url + "/api/v1/sessions/bug-catalog/messages",
            method="POST",
            token=info.token,
            payload={"text": "after migration"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "echo: after migration"
        # Catalog cards work alongside migrated legacy data.
        status, created = _request(
            info.api_url + "/api/v1/archives",
            method="POST",
            token=info.token,
            payload=_card_payload("post-migration-card", title="Post Migration"),
        )
        assert status == 201
        status, entities = _request(
            info.api_url + "/api/v1/entities?limit=200",
            token=info.token,
        )
        assert status == 200
        assert "post-migration-card" not in _entity_ids(entities)
        assert "bug-catalog" in _entity_ids(entities)
    finally:
        runtime.stop()

    # Migration is idempotent across reopen.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, listed = _request(
            reopened_info.api_url + "/api/v1/sessions",
            token=reopened_info.token,
        )
        assert status == 200
        assert {"old-legacy", "bug-catalog"} <= set(_session_ids(listed))
        raw = StorageResolver().make_json_storage(data_dir / "ledger")
        remaining_catalog = await raw.list_entities(
            include_deleted=True,
            archive_id="hellen.catalog",
        )
        assert [
            item for item in remaining_catalog if str(item.kind) != str(ARCHIVE_CARD_KIND)
        ] == []
        assert any(str(item.kind) == str(ARCHIVE_CARD_KIND) for item in remaining_catalog)
    finally:
        reopened.stop()


async def test_migration_does_not_overwrite_existing_legacy_conflict(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    await _seed_session(
        data_dir,
        "conflict-session",
        scope="legacy",
        cwd="/legacy-wins",
    )
    await _seed_catalog_scope_session(
        data_dir,
        "conflict-session",
        cwd="/catalog-copy",
    )
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        status, session = _request(
            info.api_url + "/api/v1/sessions/conflict-session",
            token=info.token,
        )
        assert status == 200
        assert session["cwd"] == "/legacy-wins"
        raw = StorageResolver().make_json_storage(data_dir / "ledger")
        legacy = await raw.get(EntityId("conflict-session"), archive_id="legacy")
        assert legacy is not None
        source = await raw.get(EntityId("conflict-session"), archive_id="hellen.catalog")
        assert source is not None
        assert source.archive_id == "hellen.catalog"
        assert runtime.session_engine is not None
        entity = await runtime.session_engine.get(EntityId("conflict-session"))
        assert entity is not None
        assert entity.archive_id == "legacy"
    finally:
        runtime.stop()
