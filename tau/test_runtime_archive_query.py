"""tau: cross-archive query first slice."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.alpha import ObjectRef
from hellen_axis.psi.contracts.alpha import (
    Entity,
    EntityId,
    Kind,
    TextValue,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
SESSION_KIND = "hellen.session.session"
NOTE_KIND = "hellen.session.note"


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


async def _seed_session_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    cwd: str,
    deleted: bool = False,
) -> None:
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


async def _seed_note_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    text: str,
) -> None:
    template = await _template_entity(runtime)
    entity = Entity(
        id=EntityId(entity_id),
        kind=Kind(NOTE_KIND),
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets={"hellen.session.note_text": (TextValue(value=text),)},
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors


def _expected_uri(archive_id: str, kind: str, entity_id: str) -> str:
    return ObjectRef(archive_id=archive_id, kind=kind, object_id=entity_id).to_uri()


def _assert_safe_item(item: dict[str, Any]) -> None:
    for key in (
        "archive_id",
        "id",
        "kind",
        "rev",
        "deleted",
        "updated_at",
        "facets",
        "object_ref",
        "ref",
    ):
        assert key in item
    assert item["object_ref"] == item["ref"]
    assert item["object_ref"] == _expected_uri(
        item["archive_id"],
        item["kind"],
        item["id"],
    )
    for forbidden in (
        "provenance",
        "owners",
        "derived_by",
        "artifacts",
        "origin",
        "capabilities",
    ):
        assert forbidden not in item


async def test_cross_archive_query_merge_filters_pagination_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "query-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    restricted_ab = "restricted-ab"
    restricted_a = "restricted-a"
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
            restricted_ab: ClientToken(
                "rab",
                "user:rab",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a", "arc-b"}),
            ),
            restricted_a: ClientToken(
                "ra",
                "user:ra",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a"}),
            ),
        },
    )
    info = await runtime.start()
    try:
        assert "archives.query" in info.capabilities
        base = info.api_url
        await _seed_session_entity(
            runtime,
            archive_id="arc-a",
            entity_id="same-id",
            cwd="/query/needle-a",
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-a",
            entity_id="a2",
            cwd="/query/other-a",
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-a",
            entity_id="a-del",
            cwd="/query/del-a",
            deleted=True,
        )
        await _seed_note_entity(
            runtime,
            archive_id="arc-a",
            entity_id="a-note",
            text="note alpha",
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-b",
            entity_id="same-id",
            cwd="/query/needle-b",
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-b",
            entity_id="b2",
            cwd="/query/other-b",
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-b",
            entity_id="b-del",
            cwd="/query/del-b",
            deleted=True,
        )
        await _seed_note_entity(
            runtime,
            archive_id="arc-b",
            entity_id="b-note",
            text="note beta",
        )
        # Empty existing archive (card only) is valid and returns no items.
        status, created_card = _request(
            base + "/api/v1/archives",
            method="POST",
            token=info.token,
            payload={
                "archive_id": "arc-empty",
                "title": "Empty",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201

        # Default cross-archive query: active items merged sorted by (archive_id, id).
        payload = {"archives": ["arc-b", "arc-a"]}
        status, result = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 200
        assert result["archives"] == ["arc-b", "arc-a"]
        expected_active = [
            ("arc-a", "a-note"),
            ("arc-a", "a2"),
            ("arc-a", "same-id"),
            ("arc-b", "b-note"),
            ("arc-b", "b2"),
            ("arc-b", "same-id"),
        ]
        assert [(item["archive_id"], item["id"]) for item in result["items"]] == expected_active
        assert result["entities"] == result["items"]
        assert result["count"] == 6
        assert result["total"] == 6
        assert result["limit"] == 50
        assert result["offset"] == 0
        assert result["include_deleted"] is False
        assert result["kind"] is None
        for item in result["items"]:
            _assert_safe_item(item)
        same_items = [item for item in result["items"] if item["id"] == "same-id"]
        assert {item["archive_id"] for item in same_items} == {"arc-a", "arc-b"}
        assert same_items[0]["object_ref"] != same_items[1]["object_ref"]
        assert secret not in json.dumps(result)

        # Alias /api/v1/archives/query is identical.
        status, alias = _request(
            base + "/api/v1/archives/query",
            method="POST",
            token=reader,
            payload=payload,
        )
        assert status == 200
        assert alias == result

        # kind filter local/full kind.
        status, sessions_only = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "kind": "session"},
        )
        assert status == 200
        assert [item["id"] for item in sessions_only["items"]] == [
            "a2",
            "same-id",
            "b2",
            "same-id",
        ]
        assert sessions_only["kind"] == "session"
        status, full_sessions = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "kind": SESSION_KIND},
        )
        assert status == 200
        assert full_sessions["items"] == sessions_only["items"]
        status, notes = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "kind": "note"},
        )
        assert status == 200
        assert [item["id"] for item in notes["items"]] == ["a-note", "b-note"]
        assert all(item["kind"] == NOTE_KIND for item in notes["items"])
        status, unknown_kind = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "kind": "missing_kind"},
        )
        assert status == 200
        assert unknown_kind["items"] == []
        assert unknown_kind["total"] == 0

        # q substring filter on id/kind/facets; combined with kind.
        status, q_result = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "q": "needle"},
        )
        assert status == 200
        assert [(item["archive_id"], item["id"]) for item in q_result["items"]] == [
            ("arc-a", "same-id"),
            ("arc-b", "same-id"),
        ]
        assert q_result["q"] == "needle"
        status, combo = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={
                "archives": ["arc-a", "arc-b"],
                "kind": "note",
                "q": "alpha",
            },
        )
        assert status == 200
        assert [item["id"] for item in combo["items"]] == ["a-note"]
        status, no_q = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "q": "no-such-substring"},
        )
        assert status == 200
        assert no_q["items"] == []
        assert no_q["total"] == 0

        # include_deleted true includes tombstones; false/default excludes them.
        status, with_deleted = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={
                "archives": ["arc-a", "arc-b"],
                "include_deleted": True,
            },
        )
        assert status == 200
        assert with_deleted["include_deleted"] is True
        assert with_deleted["total"] == 8
        by_key = {(item["archive_id"], item["id"]): item for item in with_deleted["items"]}
        assert by_key[("arc-a", "a-del")]["deleted"] is True
        assert by_key[("arc-b", "b-del")]["deleted"] is True
        assert ("arc-a", "a-del") not in {
            (item["archive_id"], item["id"]) for item in result["items"]
        }

        # Pagination, deterministic order and limit cap.
        status, page1 = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "limit": 2, "offset": 0},
        )
        assert status == 200
        assert page1["limit"] == 2
        assert page1["offset"] == 0
        assert page1["count"] == 2
        assert page1["total"] == 6
        assert [(item["archive_id"], item["id"]) for item in page1["items"]] == [
            ("arc-a", "a-note"),
            ("arc-a", "a2"),
        ]
        status, page2 = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "limit": 2, "offset": 2},
        )
        assert status == 200
        assert [(item["archive_id"], item["id"]) for item in page2["items"]] == [
            ("arc-a", "same-id"),
            ("arc-b", "b-note"),
        ]
        status, past_end = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "limit": 2, "offset": 99},
        )
        assert status == 200
        assert past_end["items"] == []
        assert past_end["count"] == 0
        assert past_end["total"] == 6
        status, capped = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-a", "arc-b"], "limit": 1000},
        )
        assert status == 200
        assert capped["limit"] == 200
        assert capped["count"] == 6

        # Empty existing archive is valid; missing archive -> 404.
        status, empty = _request(
            base + "/api/v1/query",
            method="POST",
            token=reader,
            payload={"archives": ["arc-empty"]},
        )
        assert status == 200
        assert empty["archives"] == ["arc-empty"]
        assert empty["items"] == []
        assert empty["total"] == 0
        for archives in (
            ["no-such-archive"],
            ["arc-a", "no-such-archive"],
        ):
            status, missing = _request(
                base + "/api/v1/query",
                method="POST",
                token=reader,
                payload={"archives": archives},
            )
            assert status == 404, archives
            assert missing["code"] == "archive_not_found"

        # Reserved catalog -> 404 (fixed behavior), even for restricted token.
        for token in (reader, info.token, restricted_ab):
            status, reserved = _request(
                base + "/api/v1/query",
                method="POST",
                token=token,
                payload={"archives": ["hellen.catalog"]},
            )
            assert status == 404, token
            assert reserved["code"] == "archive_not_found"

        # Token allowlist: any requested forbidden archive -> 403 (no partial).
        for token, archives in (
            (restricted_ab, ["arc-a"]),
            (restricted_ab, ["arc-b"]),
            (restricted_ab, ["arc-a", "arc-b"]),
        ):
            status, allowed = _request(
                base + "/api/v1/query",
                method="POST",
                token=token,
                payload={"archives": archives},
            )
            assert status == 200, archives
            expected_archives = [item for item in archives]
            assert allowed["archives"] == expected_archives
        for token, payload in (
            (restricted_a, {"archives": ["arc-b"]}),
            (restricted_a, {"archives": ["arc-a", "arc-b"]}),
        ):
            status, forbidden = _request(
                base + "/api/v1/query",
                method="POST",
                token=token,
                payload=payload,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        status, alias_forbidden = _request(
            base + "/api/v1/archives/query",
            method="POST",
            token=restricted_a,
            payload={"archives": ["arc-b"]},
        )
        assert status == 403
        assert alias_forbidden["code"] == "forbidden"
        status, alias_allowed = _request(
            base + "/api/v1/archives/query",
            method="POST",
            token=restricted_a,
            payload={"archives": ["arc-a"]},
        )
        assert status == 200
        assert alias_allowed["archives"] == ["arc-a"]

        # Scope and method enforcement.
        for token in (writer, sessions_reader):
            for path in ("/api/v1/query", "/api/v1/archives/query"):
                status, forbidden = _request(
                    base + path,
                    method="POST",
                    token=token,
                    payload={"archives": ["arc-a"]},
                )
                assert status == 403, (token, path)
                assert forbidden["code"] == "forbidden"
        for path in ("/api/v1/query", "/api/v1/archives/query"):
            status, method_problem = _request(
                base + path,
                method="GET",
                token=reader,
            )
            assert status == 405, path
            assert method_problem["code"] == "method_not_allowed"
        status, write_alias = _request(
            base + "/api/v1/archives/query",
            method="POST",
            token=writer,
            payload={"archives": ["arc-a"]},
        )
        assert status == 403
        assert write_alias["code"] == "forbidden"

        # Invalid bodies -> 400.
        invalid_payloads: list[dict[str, Any]] = [
            {},
            {"archives": []},
            {"archives": "arc-a"},
            {"archives": ["arc-a", ""]},
            {"archives": [123]},
            {"archives": ["bad/id"]},
            {"archives": ["arc-a"], "kind": 123},
            {"archives": ["arc-a"], "kind": ""},
            {"archives": ["arc-a"], "q": 123},
            {"archives": ["arc-a"], "include_deleted": "true"},
            {"archives": ["arc-a"], "include_deleted": 1},
            {"archives": ["arc-a"], "limit": 0},
            {"archives": ["arc-a"], "limit": -1},
            {"archives": ["arc-a"], "limit": True},
            {"archives": ["arc-a"], "limit": "10"},
            {"archives": ["arc-a"], "limit": 1.5},
            {"archives": ["arc-a"], "offset": -1},
            {"archives": ["arc-a"], "offset": True},
            {"archives": ["arc-a"], "offset": "0"},
            {"archives": ["arc-a"], "unknown": 1},
        ]
        for invalid in invalid_payloads:
            status, problem = _request(
                base + "/api/v1/query",
                method="POST",
                token=reader,
                payload=invalid,
            )
            assert status == 400, invalid
            assert problem["code"] == "bad_request"
    finally:
        runtime.stop()
