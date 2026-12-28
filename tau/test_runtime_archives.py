"""tau: runtime Agora ArchiveCatalog HTTP API, persistence, metadata and scopes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _card_payload(
    archive_id: str,
    *,
    title: str | None = None,
    owner: str = "alice",
    primary_type_id: str = "hellen.session",
    favorite: bool = False,
    status: str = "active",
    created_at: str = "2026-01-01T10:00:00Z",
    description: str = "Card description",
    tags: tuple[str, ...] = ("work", "important"),
    object_count: int = 0,
    storage_bytes: int = 0,
) -> dict[str, Any]:
    return {
        "archive_id": archive_id,
        "title": title or f"Archive {archive_id}",
        "description": description,
        "primary_type_id": primary_type_id,
        "type_version": "1.2.3",
        "config_rev": 3,
        "owner": owner,
        "tags": list(tags),
        "favorite": favorite,
        "icon": "folder",
        "color": "#336699",
        "status": status,
        "created_at": created_at,
        "updated_at": created_at,
        "object_count": object_count,
        "storage_bytes": storage_bytes,
    }


def _ids(body: dict[str, Any], key: str = "archives") -> list[str]:
    return [str(item["archive_id"]) for item in body[key]]


async def test_archives_catalog_create_list_filter_sort_metadata_and_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "archives-secret-api-key"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archives-reader"
    writer = "archives-writer"
    sessions_reader = "sessions-reader"
    sessions_writer = "sessions-writer"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
            sessions_writer: ClientToken(
                "sw",
                "user:sw",
                frozenset({SCOPE_SESSIONS_WRITE}),
            ),
        },
    )
    info = await runtime.start()
    try:
        assert runtime.archive_catalog is not None
        assert "archives.catalog" in info.capabilities
        assert info.archives["enabled"] is True
        assert info.archives["catalog_archive_id"] == "hellen.catalog"
        assert info.archives["archive_card_kind"] == "hellen.archive.archive_card"
        assert info.archives["read_scope"] == "archive.read"
        assert info.archives["write_scope"] == "archive.write"
        assert info.archive_catalog == info.archives
        ready = ready_payload(info)
        assert ready["archives"] == info.archives
        assert ready["archive_catalog"] == info.archives
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "archives.catalog" in caps["capabilities"]
        assert caps["archives"] == info.archives
        assert caps["archive_catalog"] == info.archives
        assert caps["config"]["archives"] == info.archives
        assert caps["config"]["archive_catalog"] == info.archives
        for surface in (
            json.dumps(info.archives),
            json.dumps(ready),
            json.dumps(caps),
        ):
            assert secret not in surface
            assert "hellen.catalog" not in json.dumps(info.archives["operations"])

        base = info.api_url + "/api/v1/archives"
        cards = [
            _card_payload(
                "zeta",
                title="Alpha work",
                owner="alice",
                favorite=True,
                primary_type_id="hellen.session",
                created_at="2026-01-01T10:01:00Z",
            ),
            _card_payload(
                "beta",
                title="Beta notes",
                owner="bob",
                primary_type_id="acme.notes",
                status="archived",
                created_at="2026-01-01T10:05:00Z",
            ),
            _card_payload(
                "gamma",
                title="Gamma archive",
                owner="alice",
                favorite=True,
                status="deleted",
                created_at="2026-01-01T10:10:00Z",
            ),
            _card_payload(
                "alpha",
                title="Alpha notes",
                owner="bob",
                favorite=True,
                created_at="2026-01-01T10:03:00Z",
            ),
        ]
        for item in cards:
            status, created = _request(
                base,
                method="POST",
                token=writer,
                payload=item,
            )
            assert status == 201, created
            assert created["archive_id"] == item["archive_id"]
            assert created["title"] == item["title"]
            assert created["type_id"] == item["primary_type_id"]
            assert isinstance(created["rev"], int) and created["rev"] >= 1
            assert created["card"]["archive_id"] == created["archive_id"]
            assert created["archive"]["rev"] == created["rev"]

        # Scope enforcement: archive scopes required, sessions scopes forbidden.
        status, forbidden = _request(base, token=sessions_reader)
        assert status == 403
        assert forbidden["code"] == "forbidden"
        status, forbidden = _request(
            base,
            method="POST",
            token=sessions_writer,
            payload=_card_payload("denied"),
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"
        status, forbidden = _request(base, token=writer)
        assert status == 403
        status, forbidden = _request(
            base,
            method="POST",
            token=reader,
            payload=_card_payload("denied-reader"),
        )
        assert status == 403
        assert forbidden["scope"] == "archive.write"

        # Default listing excludes deleted, sorts updated_at desc, exposes rev.
        status, listed = _request(base, token=reader)
        assert status == 200
        assert _ids(listed) == ["beta", "alpha", "zeta"]
        assert listed["items"] == listed["archives"]
        assert listed["cards"] == listed["archives"]
        assert listed["count"] == 3
        assert listed["total"] == 3
        assert listed["limit"] is None
        assert listed["offset"] == 0
        assert all(isinstance(item["rev"], int) for item in listed["archives"])

        # Filters: owner/status/favorite/type/title.
        status, body = _request(base + "?owner=alice", token=reader)
        assert _ids(body) == ["zeta"]
        status, body = _request(base + "?status=archived", token=reader)
        assert _ids(body) == ["beta"]
        status, body = _request(base + "?status=deleted", token=reader)
        assert _ids(body) == ["gamma"]
        status, body = _request(base + "?status=active,archived", token=reader)
        assert set(_ids(body)) == {"beta", "alpha", "zeta"}
        status, body = _request(base + "?favorite=true", token=reader)
        assert _ids(body) == ["alpha", "zeta"]
        status, body = _request(base + "?favorite=0", token=reader)
        assert _ids(body) == ["beta"]
        status, body = _request(base + "?type=hellen.session", token=reader)
        assert _ids(body) == ["alpha", "zeta"]
        status, body = _request(base + "?type_id=acme.notes", token=reader)
        assert _ids(body) == ["beta"]
        status, body = _request(base + "?title=alpha", token=reader)
        assert _ids(body) == ["alpha", "zeta"]
        status, body = _request(base + "?include_deleted=true", token=reader)
        assert _ids(body) == ["gamma", "beta", "alpha", "zeta"]

        # Sort/order + pagination.
        status, body = _request(
            base + "?sort_by=created_at&order=asc",
            token=reader,
        )
        assert _ids(body) == ["zeta", "alpha", "beta"]
        status, body = _request(
            base + "?sort_by=title&order=desc",
            token=reader,
        )
        assert _ids(body) == ["beta", "zeta", "alpha"]
        status, body = _request(
            base + "?sort_by=created_at&order=asc&offset=1&limit=2",
            token=reader,
        )
        assert _ids(body) == ["alpha", "beta"]
        assert body["count"] == 2
        assert body["total"] == 3
        assert body["limit"] == 2
        assert body["offset"] == 1
        status, body = _request(
            base + "?sort_by=archive_id&order=asc&offset=2",
            token=reader,
        )
        assert _ids(body) == ["zeta"]
        status, body = _request(base + "?limit=0", token=reader)
        assert _ids(body) == []
        assert body["total"] == 3

        # GET card with rev/type alias/aliases.
        status, fetched = _request(base + "/alpha", token=reader)
        assert status == 200
        assert fetched["archive_id"] == "alpha"
        assert fetched["title"] == "Alpha notes"
        assert fetched["type_id"] == "hellen.session"
        assert fetched["rev"] >= 1
        assert fetched["card"]["archive_id"] == "alpha"
        assert fetched["archive"]["archive_id"] == "alpha"

        # Validation 400 for bad filters/pagination and creation payloads.
        bad_queries = [
            "?status=bad",
            "?favorite=maybe",
            "?sort_by=missing&order=asc",
            "?order=sideways",
            "?limit=-1",
            "?offset=-1",
            "?limit=abc",
            "?offset=abc",
            "?type=a&type_id=b",
            "?sort_by=title&sort=owner",
        ]
        for suffix in bad_queries:
            status, problem = _request(base + suffix, token=reader)
            assert status == 400, (suffix, problem)
            assert problem["code"] == "bad_request"
        invalid_creates: list[dict[str, Any]] = [
            {},
            {"title": "x", "primary_type_id": "hellen.session"},
            {"archive_id": "x", "primary_type_id": "hellen.session"},
            {"archive_id": "x", "title": "x"},
            {"archive_id": "x", "title": "x", "primary_type_id": "bad type"},
            {"archive_id": "bad id", "title": "x", "primary_type_id": "hellen.session"},
            {"archive_id": "x", "title": "x", "primary_type_id": "hellen.session", "unknown": 1},
            {
                "archive_id": "x",
                "title": "x",
                "primary_type_id": "hellen.session",
                "type_id": "other",
            },
            {
                "archive_id": "x",
                "title": "x",
                "primary_type_id": "hellen.session",
                "favorite": "yes",
            },
            {
                "archive_id": "x",
                "title": "x",
                "primary_type_id": "hellen.session",
                "status": "bogus",
            },
            {
                "archive_id": "x",
                "title": "x",
                "primary_type_id": "hellen.session",
                "object_count": -1,
            },
            {
                "archive_id": "x",
                "title": "x",
                "primary_type_id": "hellen.session",
                "created_at": "not-a-date",
            },
        ]
        for payload in invalid_creates:
            status, problem = _request(
                base,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        status, duplicate = _request(
            base,
            method="POST",
            token=writer,
            payload=_card_payload("alpha"),
        )
        assert status == 409
        assert duplicate["code"] == "archive_exists"
        status, missing = _request(base + "/missing", token=reader)
        assert status == 404
        assert missing["code"] == "archive_not_found"
    finally:
        runtime.stop()


async def test_archives_catalog_update_cas_delete_restore_stats_reserved_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    base = ""
    try:
        base = info.api_url + "/api/v1/archives"
        status, created = _request(
            base,
            method="POST",
            token=info.token,
            payload=_card_payload(
                "arc-cas",
                title="Original",
                object_count=1,
                storage_bytes=10,
            ),
        )
        assert status == 201
        rev1 = int(created["rev"])

        # PATCH requires expected_rev and applies CAS.
        status, missing_rev = _request(
            base + "/arc-cas",
            method="PATCH",
            token=info.token,
            payload={"title": "No rev"},
        )
        assert status == 400
        assert missing_rev["code"] == "bad_request"
        for bad_rev in (-1, True, "1", 1.5):
            status, problem = _request(
                base + "/arc-cas",
                method="PATCH",
                token=info.token,
                payload={"title": "bad rev", "expected_rev": bad_rev},
            )
            assert status == 400, bad_rev
        status, updated = _request(
            base + "/arc-cas",
            method="PATCH",
            token=info.token,
            payload={
                "expected_rev": rev1,
                "title": "Renamed",
                "tags": ["new"],
                "favorite": True,
                "owner": "bob",
                "type_id": "acme.notes",
                "description": "Changed",
            },
        )
        assert status == 200
        assert updated["title"] == "Renamed"
        assert updated["tags"] == ["new"]
        assert updated["favorite"] is True
        assert updated["owner"] == "bob"
        assert updated["primary_type_id"] == "acme.notes"
        assert updated["type_id"] == "acme.notes"
        assert updated["description"] == "Changed"
        rev2 = int(updated["rev"])
        assert rev2 == rev1 + 1

        # Stale CAS conflict does not overwrite.
        status, stale = _request(
            base + "/arc-cas",
            method="PATCH",
            token=info.token,
            payload={"expected_rev": rev1, "title": "Stale"},
        )
        assert status == 409
        assert stale["code"] == "archive_conflict"
        assert "rev conflict" in stale["message"]
        status, current = _request(base + "/arc-cas", token=info.token)
        assert current["title"] == "Renamed"
        assert current["rev"] == rev2

        # Immutable/derived/unknown fields are rejected 400.
        for field in (
            {"created_at": "2020-01-01T00:00:00Z", "expected_rev": rev2},
            {"archive_id": "other", "expected_rev": rev2},
            {"unknown": 1, "expected_rev": rev2},
            {"object_count": 5, "title": "mix", "expected_rev": rev2},
        ):
            status, problem = _request(
                base + "/arc-cas",
                method="PATCH",
                token=info.token,
                payload=field,
            )
            assert status == 400, field
            assert problem["code"] == "bad_request"
        status, empty = _request(
            base + "/arc-cas",
            method="PATCH",
            token=info.token,
            payload={"expected_rev": rev2},
        )
        assert status == 400

        # Stats update via PATCH /stats, PUT /stats, and stats-only PATCH card.
        status, stats = _request(
            base + "/arc-cas/stats",
            method="PATCH",
            token=info.token,
            payload={
                "object_count": 12,
                "storage_bytes": 4096,
                "expected_rev": rev2,
            },
        )
        assert status == 200
        assert stats["object_count"] == 12
        assert stats["storage_bytes"] == 4096
        rev3 = int(stats["rev"])
        assert rev3 == rev2 + 1
        status, stats2 = _request(
            base + "/arc-cas/stats",
            method="PUT",
            token=info.token,
            payload={"object_count": 7, "expected_rev": rev3},
        )
        assert status == 200
        assert stats2["object_count"] == 7
        assert stats2["storage_bytes"] == 4096
        rev4 = int(stats2["rev"])
        status, stats3 = _request(
            base + "/arc-cas",
            method="PATCH",
            token=info.token,
            payload={"storage_bytes": 8192, "expected_rev": rev4},
        )
        assert status == 200
        assert stats3["object_count"] == 7
        assert stats3["storage_bytes"] == 8192
        rev5 = int(stats3["rev"])
        status, stale_stats = _request(
            base + "/arc-cas/stats",
            method="PATCH",
            token=info.token,
            payload={"object_count": 1, "expected_rev": rev4},
        )
        assert status == 409
        assert stale_stats["code"] == "archive_conflict"
        for payload in (
            {},
            {"object_count": -1},
            {"storage_bytes": -1},
            {"object_count": True},
            {"object_count": "5"},
            {"object_count": 1, "unknown": 1},
            {"object_count": 1, "expected_rev": -1},
        ):
            status, problem = _request(
                base + "/arc-cas/stats",
                method="PATCH",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # DELETE marks status deleted (card stays queryable, hidden from default list).
        status, deleted = _request(base + "/arc-cas", method="DELETE", token=info.token)
        assert status == 200
        assert deleted["status"] == "deleted"
        rev6 = int(deleted["rev"])
        assert rev6 == rev5 + 1
        status, listed = _request(base, token=info.token)
        assert _ids(listed) == []
        status, deleted_list = _request(base + "?status=deleted", token=info.token)
        assert _ids(deleted_list) == ["arc-cas"]
        status, deleted_get = _request(base + "/arc-cas", token=info.token)
        assert status == 200
        assert deleted_get["status"] == "deleted"
        status, stale_delete = _request(
            base + "/arc-cas",
            method="DELETE",
            token=info.token,
            payload={"expected_rev": rev5},
        )
        assert status == 409

        # Restore returns to active and appears in default list.
        status, restored = _request(
            base + "/arc-cas/restore",
            method="POST",
            token=info.token,
            payload={"expected_rev": rev6},
        )
        assert status == 200
        assert restored["status"] == "active"
        rev7 = int(restored["rev"])
        assert rev7 == rev6 + 1
        status, listed = _request(base, token=info.token)
        assert _ids(listed) == ["arc-cas"]
        status, stale_restore = _request(
            base + "/arc-cas/restore",
            method="POST",
            token=info.token,
            payload={"expected_rev": rev6},
        )
        assert status == 409

        # Missing resources 404 for all mutations/stats.
        missing_cases: list[tuple[str, str, dict[str, Any] | None]] = [
            ("GET", "/missing", None),
            ("PATCH", "/missing", {"expected_rev": 1, "title": "x"}),
            ("DELETE", "/missing", None),
            ("POST", "/missing/restore", None),
            ("PATCH", "/missing/stats", {"object_count": 1}),
        ]
        for method, path, body_payload in missing_cases:
            status, problem = _request(
                base + path,
                method=method,
                token=info.token,
                payload=body_payload,
            )
            assert status == 404, (method, path)
            assert problem["code"] == "archive_not_found"

        # Reserved system catalog archive is non-recursive and rejected.
        status, problem = _request(
            base,
            method="POST",
            token=info.token,
            payload=_card_payload("hellen.catalog"),
        )
        assert status == 409
        assert problem["code"] == "archive_conflict"
        assert "reserved" in problem["message"]
        status, problem = _request(base + "/hellen.catalog", token=info.token)
        assert status == 404
        assert problem["code"] == "archive_not_found"
        reserved_cases: list[tuple[str, str, dict[str, Any] | None]] = [
            ("PATCH", "/hellen.catalog", {"expected_rev": 1, "title": "x"}),
            ("DELETE", "/hellen.catalog", None),
            ("POST", "/hellen.catalog/restore", None),
            ("PATCH", "/hellen.catalog/stats", {"object_count": 1}),
        ]
        for method, path, body_payload in reserved_cases:
            status, problem = _request(
                base + path,
                method=method,
                token=info.token,
                payload=body_payload,
            )
            assert status == 409, (method, path)
            assert problem["code"] == "archive_conflict"
            assert "reserved" in problem["message"]
        status, listed = _request(base + "?include_deleted=true", token=info.token)
        assert "hellen.catalog" not in _ids(listed)

        # Successful update via PATCH with body + query expected_rev agreement.
        status, query_updated = _request(
            base + f"/arc-cas?expected_rev={rev7}",
            method="PATCH",
            token=info.token,
            payload={"title": "Query CAS"},
        )
        assert status == 200
        assert query_updated["title"] == "Query CAS"
        rev8 = int(query_updated["rev"])
        status, mismatch = _request(
            base + f"/arc-cas?expected_rev={rev8}",
            method="PATCH",
            token=info.token,
            payload={"title": "conflict", "expected_rev": rev7},
        )
        assert status == 400
        assert mismatch["code"] == "bad_request"
    finally:
        runtime.stop()

    # Reopen: catalog cards/schema persist with reserved catalog and rev.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        assert reopened.archive_catalog is not None
        assert "archives.catalog" in reopened_info.capabilities
        base = reopened_info.api_url + "/api/v1/archives"
        status, listed = _request(base, token=reopened_info.token)
        assert status == 200
        assert _ids(listed) == ["arc-cas"]
        item = listed["archives"][0]
        assert item["title"] == "Query CAS"
        assert item["object_count"] == 7
        assert item["storage_bytes"] == 8192
        assert item["owner"] == "bob"
        assert item["favorite"] is True
        status, fetched = _request(base + "/arc-cas", token=reopened_info.token)
        assert status == 200
        assert fetched["title"] == "Query CAS"
        assert fetched["rev"] == rev8
        status, created = _request(
            base,
            method="POST",
            token=reopened_info.token,
            payload=_card_payload("arc-new", title="After reopen"),
        )
        assert status == 201
        status, listed = _request(
            base + "?sort_by=archive_id&order=asc",
            token=reopened_info.token,
        )
        assert _ids(listed) == ["arc-cas", "arc-new"]
        status, problem = _request(
            base,
            method="POST",
            token=reopened_info.token,
            payload=_card_payload("hellen.catalog"),
        )
        assert status == 409
        assert problem["code"] == "archive_conflict"
    finally:
        reopened.stop()
