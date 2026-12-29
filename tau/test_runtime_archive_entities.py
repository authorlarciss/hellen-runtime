"""tau: read-only archive-scoped entities endpoint."""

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

from hellen_runtime.main import ready_payload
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


async def _template_session_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    entities = await runtime.session_engine.list(include_deleted=True)
    for entity in entities:
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity found")


async def _seed_scoped_session(
    runtime: Runtime,
    *,
    archive_id: str,
    session_id: str,
    cwd: str,
    deleted: bool = False,
) -> Entity:
    template = await _template_session_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=cwd),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(session_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        archive_id=archive_id,
    )
    assert runtime.catalog_engine is not None
    storage = runtime.catalog_engine.storage
    errors = await storage.put(entity, expected_rev=0)
    assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(session_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.put(
            replace(stored, deleted_at=NOW),
            expected_rev=stored.rev,
        )
        assert not errors, errors
    return entity


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


def _entity_ids(body: dict[str, Any]) -> list[str]:
    return [str(item) for item in body["ids"]]


async def test_archive_entities_legacy_filters_pagination_q_deleted_and_safe_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert "archives.entities" in info.capabilities
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "archives.entities" in caps["capabilities"]
        base = info.api_url + "/api/v1/archives"

        await _seed_scoped_session(
            runtime,
            archive_id="legacy",
            session_id="legacy-a",
            cwd="/work/Needle-Legacy",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="legacy",
            session_id="legacy-b",
            cwd="/work/other",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="legacy",
            session_id="legacy-deleted",
            cwd="/work/deleted",
            deleted=True,
        )
        status, listed = _request(base + "/legacy/entities", token=info.token)
        assert status == 200
        assert listed["archive_id"] == "legacy"
        assert listed["include_deleted"] is False
        assert listed["limit"] == 50
        assert listed["offset"] == 0
        assert {"legacy-a", "legacy-b"} <= set(_entity_ids(listed))
        assert "legacy-deleted" not in _entity_ids(listed)
        assert listed["items"] == listed["entities"]
        assert listed["count"] == len(listed["entities"])
        assert listed["total"] == len(listed["entities"])
        entity = next(item for item in listed["entities"] if item["id"] == "legacy-a")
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
        assert entity["archive_id"] == "legacy"
        assert entity["deleted"] is False
        assert isinstance(entity["rev"], int)
        assert entity["updated_at"]
        assert "/work/Needle-Legacy" in json.dumps(entity["facets"])
        assert "provenance" not in entity

        # include_deleted returns tombstones flagged deleted.
        status, all_listed = _request(
            base + "/legacy/entities?include_deleted=true",
            token=info.token,
        )
        assert status == 200
        assert "legacy-deleted" in _entity_ids(all_listed)
        deleted_entity = next(
            item for item in all_listed["entities"] if item["id"] == "legacy-deleted"
        )
        assert deleted_entity["deleted"] is True

        # Kind filter canonical + local alias; q filter case-insensitive.
        kind = entity["kind"]
        status, by_kind = _request(
            base + f"/legacy/entities?kind={kind}",
            token=info.token,
        )
        assert status == 200
        assert {"legacy-a", "legacy-b"} <= set(_entity_ids(by_kind))
        assert all(item["kind"] == kind for item in by_kind["entities"])
        status, by_local_kind = _request(
            base + "/legacy/entities?kind=session",
            token=info.token,
        )
        assert status == 200
        assert {"legacy-a", "legacy-b"} <= set(_entity_ids(by_local_kind))
        status, by_q = _request(
            base + "/legacy/entities?q=needle",
            token=info.token,
        )
        assert status == 200
        assert _entity_ids(by_q) == ["legacy-a"]
        status, no_match = _request(
            base + "/legacy/entities?kind=no.such.kind",
            token=info.token,
        )
        assert status == 200
        assert no_match["total"] == 0
        assert no_match["entities"] == []

        # Pagination: limit/offset/limit=0 and validation.
        status, page1 = _request(
            base + "/legacy/entities?kind=session&limit=2&offset=0",
            token=info.token,
        )
        assert status == 200
        assert page1["limit"] == 2
        assert page1["offset"] == 0
        assert len(page1["entities"]) == 2
        assert page1["total"] >= 3
        status, page2 = _request(
            base + "/legacy/entities?kind=session&limit=2&offset=2",
            token=info.token,
        )
        assert status == 200
        assert page2["offset"] == 2
        assert page2["total"] == page1["total"]
        assert set(_entity_ids(page1)).isdisjoint(set(_entity_ids(page2)))
        status, empty_page = _request(
            base + "/legacy/entities?limit=0",
            token=info.token,
        )
        assert status == 200
        assert empty_page["entities"] == []
        assert empty_page["total"] >= 1
        for suffix in (
            "?limit=-1",
            "?offset=-1",
            "?limit=abc",
            "?offset=abc",
            "?include_deleted=maybe",
        ):
            status, problem = _request(base + "/legacy/entities" + suffix, token=info.token)
            assert status == 400, suffix
            assert problem["code"] == "bad_request"
    finally:
        runtime.stop()

    # Reopen preserves legacy scope entities endpoint behavior.
    reopened = Runtime(tmp_path / "data")
    reopened_info = await reopened.start()
    try:
        status, listed = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/entities?q=needle",
            token=reopened_info.token,
        )
        assert status == 200
        assert _entity_ids(listed) == ["legacy-a"]
    finally:
        reopened.stop()


async def test_archive_entities_arbitrary_cross_archive_catalog_reserved_and_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    archive_reader = "archive-reader"
    archive_writer = "archive-writer"
    sessions_reader = "sessions-reader"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            archive_reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            archive_writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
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
        await _seed_scoped_session(
            runtime,
            archive_id="arc-alpha",
            session_id="same-id",
            cwd="/alpha-version",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="arc-alpha",
            session_id="alpha-2",
            cwd="/alpha-needle",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="arc-beta",
            session_id="same-id",
            cwd="/beta-version",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="arc-page",
            session_id="p1",
            cwd="/page/1",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="arc-page",
            session_id="p2",
            cwd="/page/2",
        )
        await _seed_scoped_session(
            runtime,
            archive_id="arc-page",
            session_id="p3",
            cwd="/page/3",
        )

        # Same raw entity id in two archives is distinguished by archive_id.
        status, alpha = _request(
            base + "/arc-alpha/entities?kind=session",
            token=archive_reader,
        )
        assert status == 200
        assert alpha["archive_id"] == "arc-alpha"
        alpha_same = next(item for item in alpha["entities"] if item["id"] == "same-id")
        assert alpha_same["archive_id"] == "arc-alpha"
        assert "/alpha-version" in json.dumps(alpha_same["facets"])
        assert "alpha-2" in _entity_ids(alpha)
        status, beta = _request(
            base + "/arc-beta/entities?kind=session",
            token=archive_reader,
        )
        assert status == 200
        assert beta["archive_id"] == "arc-beta"
        beta_same = next(item for item in beta["entities"] if item["id"] == "same-id")
        assert beta_same["archive_id"] == "arc-beta"
        assert "/beta-version" in json.dumps(beta_same["facets"])
        assert "alpha-2" not in _entity_ids(beta)
        assert alpha_same["rev"] != beta_same["rev"] or alpha_same["facets"] != beta_same["facets"]

        # Arbitrary archive pagination is stable and archive-scoped.
        status, page1 = _request(
            base + "/arc-page/entities?limit=2&offset=0",
            token=archive_reader,
        )
        assert status == 200
        assert page1["total"] == 3
        assert page1["count"] == 2
        assert _entity_ids(page1) == ["p1", "p2"]
        status, page2 = _request(
            base + "/arc-page/entities?limit=2&offset=2",
            token=archive_reader,
        )
        assert status == 200
        assert page2["total"] == 3
        assert page2["count"] == 1
        assert _entity_ids(page2) == ["p3"]
        status, q_filtered = _request(
            base + "/arc-alpha/entities?q=NEEDLE",
            token=archive_reader,
        )
        assert status == 200
        assert _entity_ids(q_filtered) == ["alpha-2"]

        # Catalog cards live in hellen.catalog only and never leak here.
        status, card = _request(
            base,
            method="POST",
            token=archive_writer,
            payload={
                "archive_id": "card-only",
                "title": "Card Only",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        status, legacy_entities = _request(
            base + "/legacy/entities",
            token=archive_reader,
        )
        assert status == 200
        assert "card-only" not in _entity_ids(legacy_entities)
        assert "card-only" not in json.dumps(legacy_entities)
        status, reserved = _request(
            base + "/hellen.catalog/entities",
            token=archive_reader,
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
        assert "card-only" not in json.dumps(reserved)
        status, card_get = _request(base + "/card-only", token=archive_reader)
        assert status == 200
        assert card_get["archive_id"] == "card-only"

        # Missing archive 404; invalid archive id 400.
        status, missing = _request(
            base + "/no-such-archive/entities",
            token=archive_reader,
        )
        assert status == 404
        assert missing["code"] == "archive_not_found"
        status, invalid = _request(
            base + "/bad%20id/entities",
            token=archive_reader,
        )
        assert status == 400
        assert invalid["code"] == "bad_request"

        # Scope enforcement: archive.read required; sessions.read/write-only 403.
        status, forbidden = _request(
            base + "/legacy/entities",
            token=sessions_reader,
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"
        status, forbidden = _request(
            base + "/legacy/entities",
            token=archive_writer,
        )
        assert status == 403
        assert forbidden["scope"] == "archive.read"

        # Metadata advertises entities operation safely.
        ready = ready_payload(info)
        assert "entities" in _dict(ready["archives"])["operations"]
    finally:
        runtime.stop()


async def test_archive_entities_configured_archive_scope_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "tenant-arc")
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        assert info.archives["session_archive_id"] == "tenant-arc"
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path / "tenant")},
        )
        assert status == 201
        session_id = str(created["id"])
        await _seed_scoped_session(
            runtime,
            archive_id="tenant-arc",
            session_id="tenant-extra",
            cwd="/tenant/needle",
        )
        status, listed = _request(
            base + "/tenant-arc/entities?kind=session&limit=100",
            token=info.token,
        )
        assert status == 200
        assert listed["archive_id"] == "tenant-arc"
        assert {session_id, "tenant-extra"} <= set(_entity_ids(listed))
        assert all(item["archive_id"] == "tenant-arc" for item in listed["entities"])
        # Legacy scope has no data in this configured run -> missing 404.
        status, legacy_missing = _request(
            base + "/legacy/entities",
            token=info.token,
        )
        assert status == 404
        assert legacy_missing["code"] == "archive_not_found"
        # Catalog card remains catalog-only.
        status, card = _request(
            base,
            method="POST",
            token=info.token,
            payload={
                "archive_id": "tenant-card",
                "title": "Tenant Card",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        status, tenant_entities = _request(
            base + "/tenant-arc/entities?limit=200",
            token=info.token,
        )
        assert status == 200
        assert "tenant-card" not in _entity_ids(tenant_entities)
        status, catalog_entities = _request(
            base + "/hellen.catalog/entities",
            token=info.token,
        )
        assert status == 404
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, listed = _request(
            base + "/tenant-arc/entities?q=needle",
            token=reopened_info.token,
        )
        assert status == 200
        assert listed["archive_id"] == "tenant-arc"
        assert "tenant-extra" in _entity_ids(listed)
        status, card_get = _request(base + "/tenant-card", token=reopened_info.token)
        assert status == 200
    finally:
        reopened.stop()
