"""tau: runtime archive allowlist ACL for client tokens."""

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

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
    client_token_from_mapping,
    parse_client_token,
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


def test_client_token_archive_allowlist_validation_and_parser() -> None:
    token = ClientToken(
        "c",
        "user:c",
        frozenset({SCOPE_ARCHIVE_READ}),
        archive_ids=frozenset({"arc-a", "arc-b"}),
    )
    assert token.archive_ids == frozenset({"arc-a", "arc-b"})
    assert token.archives == token.archive_ids
    assert token.allows_archive("arc-a") is True
    assert token.allows_archive("arc-b") is True
    assert token.allows_archive("arc-c") is False
    assert token.allows_archive("hellen.catalog") is False
    assert token.allows_archive("bad/id") is False
    unrestricted = ClientToken("u", "user:u", frozenset({SCOPE_ARCHIVE_READ}))
    assert unrestricted.archive_ids is None
    assert unrestricted.allows_archive("arc-a") is True
    assert unrestricted.allows_archive("hellen.catalog") is True
    for bad_archives in (
        "arc-a",
        b"arc-a",
        ["bad/id"],
        ["arc-a", ""],
        [123],
    ):
        with pytest.raises(ValueError):
            ClientToken(
                "bad",
                "user:bad",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=bad_archives,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        ClientToken.from_mapping(
            {
                "client_id": "c",
                "principal": "user:c",
                "scopes": [SCOPE_ARCHIVE_READ],
                "archive_ids": ["arc-a"],
                "archives": ["arc-b"],
            }
        )
    for key in ("archive_ids", "archives"):
        parsed = ClientToken.from_mapping(
            {
                "client_id": "cfg",
                "principal": "user:cfg",
                "scopes": [SCOPE_ARCHIVE_READ],
                key: ["arc-a"],
            }
        )
        assert parsed.archive_ids == frozenset({"arc-a"})
    assert client_token_from_mapping(
        {
            "client_id": "cfg",
            "principal": "user:cfg",
            "scopes": ["archive.read"],
            "archives": ["arc-a"],
        }
    ).archive_ids == frozenset({"arc-a"})
    assert parse_client_token(
        {
            "client_id": "cfg",
            "principal": "user:cfg",
            "scopes": ["archive.read"],
            "archive_ids": ["arc-a"],
        }
    ).archive_ids == frozenset({"arc-a"})


async def test_archive_allowlist_enforced_across_endpoints_list_import_sessions_and_master(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    restricted_reader = "restricted-reader"
    restricted = "restricted-both"
    restricted_writer = "restricted-writer"
    reader_all = "reader-all"
    sessions_restricted = "sessions-restricted"
    sessions_allowed = "sessions-allowed"
    sessions_old = "sessions-old"
    reserved_token = "reserved-token"
    legacy_archive_reader = "legacy-archive-reader"
    cfg_token = "cfg-token"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            restricted_reader: ClientToken(
                "rr",
                "user:rr",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a"}),
            ),
            restricted: ClientToken(
                "rb",
                "user:rb",
                frozenset({SCOPE_ARCHIVE_READ, SCOPE_ARCHIVE_WRITE}),
                archive_ids=frozenset({"arc-a", "arc-ops", "arc-import"}),
            ),
            restricted_writer: ClientToken(
                "rw",
                "user:rw",
                frozenset({SCOPE_ARCHIVE_WRITE}),
                archive_ids=frozenset({"arc-a", "arc-ops", "arc-import"}),
            ),
            reader_all: ClientToken(
                "ra",
                "user:ra",
                frozenset({SCOPE_ARCHIVE_READ}),
            ),
            sessions_restricted: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
                archive_ids=frozenset({"arc-a"}),
            ),
            sessions_allowed: ClientToken(
                "sa",
                "user:sa",
                frozenset({SCOPE_SESSIONS_READ}),
                archive_ids=frozenset({"legacy"}),
            ),
            sessions_old: ClientToken(
                "so",
                "user:so",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
            reserved_token: ClientToken(
                "rt",
                "user:rt",
                frozenset({SCOPE_ARCHIVE_READ, SCOPE_ARCHIVE_WRITE}),
                archive_ids=frozenset({"hellen.catalog"}),
            ),
            legacy_archive_reader: ClientToken(
                "lr",
                "user:lr",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"legacy"}),
            ),
            cfg_token: {
                "client_id": "cfg",
                "principal": "user:cfg",
                "scopes": [SCOPE_ARCHIVE_READ],
                "archives": ["arc-b"],
            },
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        assert runtime.archive_id == "legacy"
        storage: Any = runtime.archive_storage
        assert storage is not None

        templates = await runtime.session_engine.list(include_deleted=True)  # type: ignore[union-attr]
        template = next(item for item in templates if "session" in str(item.kind))

        async def seed(archive_id: str, entity_id: str, *, deleted: bool = False) -> None:
            facets: dict[str, tuple[Any, ...]] = {}
            for axis, values in template.facets.items():
                if "cwd" in axis:
                    facets[axis] = (TextValue(value=f"/acl/{entity_id}"),)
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
            errors = await storage.upsert(entity)
            assert not errors, errors
            if deleted:
                stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
                assert stored is not None
                errors = await storage.upsert(replace(stored, deleted_at=NOW))
                assert not errors, errors

        # Master creates cards and seed data in multiple archives.
        card_revs: dict[str, int] = {}
        for archive_id in ("arc-a", "arc-b", "arc-ops"):
            status, created = _request(
                base,
                method="POST",
                token=info.token,
                payload={
                    "archive_id": archive_id,
                    "title": f"Archive {archive_id}",
                    "primary_type_id": "hellen.session",
                    "created_at": "2026-01-01T10:00:00Z",
                    "updated_at": "2026-01-01T10:00:00Z",
                },
            )
            assert status == 201, created
            card_revs[archive_id] = int(created["rev"])
        await seed("arc-a", "a-entity")
        await seed("arc-b", "b-entity")
        await seed("arc-b", "b-tomb", deleted=True)
        await seed("arc-ops", "ops-entity")
        await seed("arc-ops", "ops-tomb", deleted=True)
        await seed("arc-ops", "ops-delete")

        # List filtering: restricted sees only allowed cards; old behavior unchanged.
        for token, expected in (
            (restricted_reader, {"arc-a"}),
            (cfg_token, {"arc-b"}),
            (restricted, {"arc-a", "arc-ops"}),
            (reader_all, {"arc-a", "arc-b", "arc-ops"}),
            (info.token, {"arc-a", "arc-b", "arc-ops"}),
        ):
            status, listed = _request(base, token=token)
            assert status == 200, token
            ids = {item["archive_id"] for item in listed["archives"]}
            assert ids == expected, token
            if token in {restricted_reader, cfg_token, restricted}:
                assert listed["count"] == len(expected)
                assert listed["total"] == len(expected)
            if token in {reader_all, info.token}:
                assert {"arc-a", "arc-b", "arc-ops"} <= ids

        # Restricted GET card: allowed 200, forbidden 403.
        status, fetched_a = _request(base + "/arc-a", token=restricted_reader)
        assert status == 200
        assert fetched_a["archive_id"] == "arc-a"
        status, forbidden = _request(base + "/arc-b", token=restricted_reader)
        assert status == 403
        assert forbidden["code"] == "forbidden"

        # Forbidden archive on every archive endpoint -> 403, no changes.
        forbidden_requests: list[tuple[str, str, dict[str, Any] | None]] = [
            ("GET", "/arc-b", None),
            ("PATCH", "/arc-b", {"title": "Nope"}),
            ("DELETE", "/arc-b", {}),
            ("POST", "/arc-b/restore", {}),
            ("PATCH", "/arc-b/stats", {"object_count": 99}),
            ("POST", "/arc-b/stats/refresh", {}),
            ("GET", "/arc-b/export", None),
            ("GET", "/arc-b/entities", None),
            ("POST", "/arc-b/similar", {"vector": [1.0, 0.0], "model": "clip@1"}),
            ("DELETE", "/arc-b/entities/b-entity", {}),
            ("POST", "/arc-b/entities/b-tomb/restore", {}),
            ("POST", "/arc-b/similarity", {"vector": [1.0, 0.0], "model": "clip@1"}),
        ]
        for method, path, payload in forbidden_requests:
            status, problem = _request(
                base + path,
                method=method,
                token=restricted,
                payload=payload,
            )
            assert status == 403, (method, path, problem)
            assert problem["code"] == "forbidden"
            assert problem["archive_id"] == "arc-b"
        # Forbidden card remained untouched, entities untouched.
        status, card_b = _request(base + "/arc-b", token=info.token)
        assert status == 200
        assert card_b["title"] == "Archive arc-b"
        status, entities_b = _request(
            base + "/arc-b/entities?include_deleted=true",
            token=info.token,
        )
        assert status == 200
        by_id_b = {item["id"]: item for item in entities_b["entities"]}
        assert by_id_b["b-entity"]["deleted"] is False
        assert by_id_b["b-tomb"]["deleted"] is True

        # Allowed mutations on arc-ops work.
        status, patched = _request(
            base + "/arc-ops",
            method="PATCH",
            token=restricted_writer,
            payload={
                "title": "Ops Updated",
                "expected_rev": card_revs["arc-ops"],
            },
        )
        assert status == 200
        assert patched["title"] == "Ops Updated"
        status, stats = _request(
            base + "/arc-ops/stats",
            method="PATCH",
            token=restricted_writer,
            payload={"object_count": 5},
        )
        assert status == 200
        assert stats["object_count"] == 5
        status, refreshed = _request(
            base + "/arc-ops/stats/refresh",
            method="POST",
            token=restricted_writer,
            payload={},
        )
        assert status == 200
        assert refreshed["object_count"] == 2
        status, exported_ops = _request(base + "/arc-ops/export", token=restricted)
        assert status == 200
        assert exported_ops["archive_id"] == "arc-ops"
        status, entities_ops = _request(
            base + "/arc-ops/entities?include_deleted=true",
            token=restricted,
        )
        assert status == 200
        assert {"ops-entity", "ops-tomb", "ops-delete"} <= {
            item["id"] for item in entities_ops["entities"]
        }
        status, similar_ops = _request(
            base + "/arc-ops/similar",
            method="POST",
            token=restricted,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert similar_ops["archive_id"] == "arc-ops"
        status, restore_ops = _request(
            base + "/arc-ops/entities/ops-tomb/restore",
            method="POST",
            token=restricted_writer,
            payload={},
        )
        assert status == 200
        assert restore_ops["deleted"] is False
        status, delete_ops = _request(
            base + "/arc-ops/entities/ops-delete",
            method="DELETE",
            token=restricted_writer,
            payload={},
        )
        assert status == 200
        assert delete_ops["deleted"] is True
        status, deleted_card = _request(
            base + "/arc-ops",
            method="DELETE",
            token=restricted_writer,
            payload={},
        )
        assert status == 200
        status, restored_card = _request(
            base + "/arc-ops/restore",
            method="POST",
            token=restricted_writer,
            payload={},
        )
        assert status == 200
        assert restored_card["status"] == "active"

        # Create archive allowlist.
        status, forbidden_create = _request(
            base,
            method="POST",
            token=restricted_writer,
            payload={
                "archive_id": "arc-b",
                "title": "Forbidden Create",
                "primary_type_id": "hellen.session",
            },
        )
        assert status == 403
        assert forbidden_create["code"] == "forbidden"
        status, allowed_create = _request(
            base,
            method="POST",
            token=restricted_writer,
            payload={
                "archive_id": "arc-a",
                "title": "Duplicate",
                "primary_type_id": "hellen.session",
            },
        )
        # Allowed archive id reaches catalog conflict (already exists), not ACL 403.
        assert status == 409

        # Import target must be allowed.
        status, exported_a = _request(base + "/arc-a/export", token=restricted)
        assert status == 200
        status, forbidden_import = _request(
            base + "/import",
            method="POST",
            token=restricted_writer,
            payload={"bundle": exported_a, "target_archive_id": "arc-b"},
        )
        assert status == 403
        assert forbidden_import["code"] == "forbidden"
        status, forbidden_import_query = _request(
            base + "/import?archive_id=arc-b",
            method="POST",
            token=restricted_writer,
            payload=exported_a,
        )
        assert status == 403
        assert forbidden_import_query["code"] == "forbidden"
        # Forbidden import left no card for new target.
        status, no_import_card = _request(base + "/arc-import", token=info.token)
        assert status == 404
        status, allowed_import = _request(
            base + "/import",
            method="POST",
            token=restricted_writer,
            payload={"bundle": exported_a, "target_archive_id": "arc-import"},
        )
        assert status == 201
        assert allowed_import["archive_id"] == "arc-import"
        assert allowed_import["card"]["archive_id"] == "arc-import"
        status, import_card = _request(base + "/arc-import", token=info.token)
        assert status == 200
        assert import_card["title"] == "arc-a" or import_card["title"] == "Archive arc-a"
        # Restricted list still hides arc-import when not in allowlist.
        status, rr_list = _request(base, token=restricted_reader)
        assert status == 200
        assert "arc-import" not in {item["archive_id"] for item in rr_list["archives"]}

        # Reserved catalog always denied for restricted tokens (even if listed).
        for token in (restricted, reserved_token):
            for path in (
                "/hellen.catalog",
                "/hellen.catalog/export",
                "/hellen.catalog/entities",
            ):
                status, problem = _request(base + path, token=token)
                assert status == 403, (token, path, problem)
                assert problem["code"] == "forbidden"
            status, problem = _request(
                base + "/hellen.catalog",
                method="PATCH",
                token=token,
                payload={"title": "Nope"},
            )
            assert status == 403
        # Restricted import target reserved remains denied.
        status, reserved_import = _request(
            base + "/import",
            method="POST",
            token=reserved_token,
            payload={"bundle": exported_a, "target_archive_id": "hellen.catalog"},
        )
        assert status == 404
        assert reserved_import["code"] == "archive_not_found"
        # Master/unrestricted reserved behavior remains 404 archive_not_found.
        status, master_reserved = _request(
            base + "/hellen.catalog/export",
            token=info.token,
        )
        assert status == 404
        assert master_reserved["code"] == "archive_not_found"

        # Master/unrestricted old behavior: full list + forbidden archive accessible.
        status, master_list = _request(base, token=info.token)
        assert status == 200
        assert {
            "arc-a",
            "arc-b",
            "arc-ops",
            "arc-import",
        } <= {item["archive_id"] for item in master_list["archives"]}
        status, master_b = _request(base + "/arc-b", token=info.token)
        assert status == 200
        status, all_reader_b = _request(base + "/arc-b", token=reader_all)
        assert status == 200

        # Sessions and read-only /api/v1/entities use configured session archive.
        status, old_sessions = _request(
            info.api_url + "/api/v1/sessions",
            token=sessions_old,
        )
        assert status == 200
        status, allowed_sessions = _request(
            info.api_url + "/api/v1/sessions",
            token=sessions_allowed,
        )
        assert status == 200
        status, forbidden_sessions = _request(
            info.api_url + "/api/v1/sessions",
            token=sessions_restricted,
        )
        assert status == 403
        assert forbidden_sessions["code"] == "forbidden"
        status, old_entities = _request(
            info.api_url + "/api/v1/entities?limit=5",
            token=reader_all,
        )
        assert status == 200
        status, allowed_entities = _request(
            info.api_url + "/api/v1/entities?limit=5",
            token=sessions_allowed,
        )
        # sessions_allowed lacks archive.read scope -> 403 scope, use master/archive token.
        assert status == 403
        status, allowed_entities_master = _request(
            info.api_url + "/api/v1/entities?limit=5",
            token=info.token,
        )
        assert status == 200
        # archive.read token with configured session archive allowed.
        status, configured_entity = _request(
            info.api_url + "/api/v1/entities?limit=5",
            token=legacy_archive_reader,
        )
        assert status == 200
        status, session_archive_entity = _request(
            info.api_url + "/api/v1/entities?limit=5",
            token=restricted_reader,
        )
        assert status == 403
        assert session_archive_entity["code"] == "forbidden"
        # capabilities exposes archive_ids for clients.
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=restricted)
        assert status == 200
        assert caps["archive_ids"] == ["arc-a", "arc-import", "arc-ops"]
        status, master_caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert master_caps["archive_ids"] is None
    finally:
        runtime.stop()
