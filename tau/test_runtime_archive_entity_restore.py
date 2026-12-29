"""tau: archive-scoped entity tombstone restore endpoint."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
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
    cwd: str,
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=cwd),)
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
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors
        entities = await storage.list_entities(
            include_deleted=True,
            archive_id=archive_id,
        )
        tombstone = next(item for item in entities if str(item.id) == entity_id)
        return cast(Entity, tombstone)
    return entity


async def _raw_entity(
    runtime: Runtime, archive_id: str, entity_id: str, *, deleted: bool = False
) -> Entity:
    storage: Any = runtime.archive_storage
    assert storage is not None
    if deleted:
        entities = await storage.list_entities(include_deleted=True, archive_id=archive_id)
        for entity in entities:
            if str(entity.id) == entity_id:
                return cast(Entity, entity)
        raise AssertionError(f"missing entity {entity_id}")
    entity = await storage.get(EntityId(entity_id), archive_id=archive_id)
    assert entity is not None
    return cast(Entity, entity)


async def test_entity_restore_tombstone_safe_payload_validation_permissions_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "restore-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    data_dir = tmp_path / "data"
    runtime = Runtime(
        data_dir,
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        tombstone = await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="t-restore",
            cwd="/restore/target",
            deleted=True,
        )
        tombstone_rev = tombstone.rev
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="t-active",
            cwd="/restore/active",
        )

        # Scope archive.write required; read-only/sessions tokens forbidden.
        for token in (reader, sessions_reader):
            status, forbidden = _request(
                base + "/arc-a/entities/t-restore/restore",
                method="POST",
                token=token,
                payload={},
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"

        # Invalid archive/entity id -> 400; body validation -> 400.
        for path in (
            "/bad%20id/entities/t-restore/restore",
            "/arc-a/entities/bad%20id/restore",
            "/arc-a/entities/bad%00id/restore",
            f"/arc-a/entities/{'x' * 513}/restore",
        ):
            status, problem = _request(
                base + path,
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 400, path
            assert problem["code"] == "bad_request"
        for payload in (
            {"expected_rev": -1},
            {"expected_rev": True},
            {"expected_rev": "1"},
            {"expected_rev": 1, "unknown": True},
        ):
            status, problem = _request(
                base + "/arc-a/entities/t-restore/restore",
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # Stale CAS conflict -> 409, tombstone remains deleted.
        status, stale = _request(
            base + "/arc-a/entities/t-restore/restore",
            method="POST",
            token=writer,
            payload={"expected_rev": tombstone_rev - 1},
        )
        assert status == 409
        assert stale["code"] == "entity_conflict"
        assert "rev conflict" in stale["message"]
        assert (
            len(
                [
                    item
                    for item in await runtime.archive_storage.list_entities(  # type: ignore[union-attr]
                        include_deleted=True,
                        archive_id="arc-a",
                    )
                    if str(item.id) == "t-restore" and item.deleted_at is not None
                ]
            )
            == 1
        )

        # Successful restore with matching expected_rev.
        status, restored = _request(
            base + "/arc-a/entities/t-restore/restore",
            method="POST",
            token=writer,
            payload={"expected_rev": tombstone_rev},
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
        entity = restored["entity"]
        assert set(entity) == {
            "id",
            "kind",
            "archive_id",
            "rev",
            "deleted",
            "updated_at",
            "facets",
            "object_ref",
            "ref",
        }
        assert entity["id"] == "t-restore"
        assert entity["archive_id"] == "arc-a"
        assert entity["deleted"] is False
        assert entity["rev"] == tombstone_rev + 1
        assert entity["facets"] == restored["facets"]
        assert "/restore/target" in json.dumps(entity["facets"])
        assert "provenance" not in entity
        assert secret not in json.dumps(restored)
        stored = await _raw_entity(runtime, "arc-a", "t-restore")
        assert stored.deleted_at is None
        assert stored.rev == entity["rev"]
        # Restored entity becomes visible in default entities listing.
        status, listed = _request(
            base + "/arc-a/entities?kind=session",
            token=reader,
        )
        assert status == 200
        assert "t-restore" in [str(item) for item in listed["ids"]]

        # Restoring active entity -> 409 conflict, unchanged rev.
        status, active = _request(
            base + "/arc-a/entities/t-active/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 409
        assert active["code"] == "entity_conflict"
        assert "already active" in active["message"]
        # Second restore of now-active entity -> 409.
        status, twice = _request(
            base + "/arc-a/entities/t-restore/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 409
        assert twice["code"] == "entity_conflict"

        # Missing archive -> archive_not_found; missing entity -> entity_not_found.
        status, missing_archive = _request(
            base + "/no-such-archive/entities/t-restore/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 404
        assert missing_archive["code"] == "archive_not_found"
        # Missing entity/tombstone -> 404.
        for entity_id in ("no-such-entity", "session-only-elsewhere"):
            status, missing = _request(
                base + f"/arc-a/entities/{entity_id}/restore",
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 404, entity_id
            assert missing["code"] == "entity_not_found"

        # Reserved catalog archive -> 404; cards do not leak or get restored.
        status, card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "card-only",
                "title": "Card",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        status, reserved = _request(
            base + "/hellen.catalog/entities/card-only/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
        assert "card-only" not in json.dumps(reserved)
        status, card_get = _request(base + "/card-only", token=reader)
        assert status == 200
        # GET method not allowed on restore route.
        status, method_problem = _request(
            base + "/arc-a/entities/t-active/restore",
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        # Seed a tombstone to restore after reopen.
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="reopen-tomb",
            cwd="/restore/reopen",
            deleted=True,
        )
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        # Restored tombstone stays active after reopen.
        restored_entity = await _raw_entity(reopened, "arc-a", "t-restore")
        assert restored_entity.deleted_at is None
        status, tomb = _request(
            base + "/arc-a/entities/reopen-tomb/restore",
            method="POST",
            token=reopened_info.token,
            payload={},
        )
        assert status == 200
        assert tomb["entity"]["id"] == "reopen-tomb"
        assert tomb["entity"]["deleted"] is False
        assert tomb["entity"]["archive_id"] == "arc-a"
        status, after_reopen = _request(
            base + "/arc-a/entities/reopen-tomb/restore",
            method="POST",
            token=reopened_info.token,
            payload={},
        )
        assert status == 409
    finally:
        reopened.stop()


async def test_entity_restore_archive_isolation_same_raw_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="same-id",
            cwd="/a-version",
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="arc-b",
            entity_id="same-id",
            cwd="/b-version",
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="arc-b",
            entity_id="only-b",
            cwd="/b-only",
            deleted=True,
        )
        # Restore arc-a tombstone; arc-b tombstone with same raw id stays deleted.
        status, restored_a = _request(
            base + "/arc-a/entities/same-id/restore",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert restored_a["archive_id"] == "arc-a"
        assert restored_a["entity"]["archive_id"] == "arc-a"
        assert restored_a["entity"]["deleted"] is False
        assert "/a-version" in json.dumps(restored_a["facets"])
        still_b = await _raw_entity(runtime, "arc-b", "same-id", deleted=True)
        assert still_b.deleted_at is not None
        assert "/b-version" in json.dumps(
            {
                axis: [getattr(v, "value", None) for v in values]
                for axis, values in still_b.facets.items()
            },
            default=str,
        )
        # arc-a cannot see/restore tombstone that exists only in arc-b.
        status, missing_a = _request(
            base + "/arc-a/entities/only-b/restore",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 404
        assert missing_a["code"] == "entity_not_found"
        # arc-b restore of same-id succeeds with its own facets/archive.
        status, restored_b = _request(
            base + "/arc-b/entities/same-id/restore",
            method="POST",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert restored_b["archive_id"] == "arc-b"
        assert restored_b["entity"]["archive_id"] == "arc-b"
        assert "/b-version" in json.dumps(restored_b["facets"])
        assert (
            restored_b["rev"] != restored_a["rev"] or restored_b["facets"] != restored_a["facets"]
        )
        # arc-a copy still live.
        live_a = await _raw_entity(runtime, "arc-a", "same-id")
        assert live_a.deleted_at is None
    finally:
        runtime.stop()
