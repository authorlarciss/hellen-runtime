"""tau: archive entities listing sort_by/order before pagination."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import (
    Entity,
    EntityId,
    Kind,
    Provenance,
    TextValue,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

SESSION_KIND = Kind("hellen.session.session")
NOTE_KIND = Kind("hellen.session.note")


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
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


def _entity(entity_id: str, kind: Kind, at: datetime) -> Entity:
    facets: dict[str, tuple[Any, ...]]
    if kind == SESSION_KIND:
        facets = {"hellen.session.session_cwd": (TextValue(value=f"/sort/{entity_id}"),)}
    else:
        facets = {"hellen.session.note_text": (TextValue(value=entity_id),)}
    return Entity(
        id=EntityId(entity_id),
        kind=kind,
        provenance=Provenance(actor=Actor.USER, source="sort-test", at=at),
        facets=facets,
        archive_id="arc-sort",
    )


async def _seed(
    runtime: Runtime,
    *,
    entity_id: str,
    kind: Kind,
    at: datetime,
    revisions: int,
    deleted: bool = False,
) -> None:
    storage: Any = runtime.archive_storage
    assert storage is not None
    entity = _entity(entity_id, kind, at)
    for _ in range(revisions):
        errors = await storage.upsert(entity)
        assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id="arc-sort")
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=at))
        assert not errors, errors


def _ids(body: dict[str, Any]) -> list[str]:
    return [str(item["id"]) for item in body["items"]]


async def test_entities_sort_all_fields_order_pagination_filters_and_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "sort-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    restricted_reader = "restricted-reader"
    restricted_other = "restricted-other"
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
            restricted_reader: ClientToken(
                "rr",
                "user:rr",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-sort"}),
            ),
            restricted_other: ClientToken(
                "ro",
                "user:ro",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-other"}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives/arc-sort/entities"
        # id order: a, b, m, z
        # kind order: b(note), m(note), a(session), z(session)
        # rev order: m(1), a(2), z(3), b(4)
        # updated_at order: b(t1), z(t2), m(t3), a(t4)
        await _seed(
            runtime,
            entity_id="a-session",
            kind=SESSION_KIND,
            at=datetime(2026, 1, 4, 10, 0, tzinfo=UTC),
            revisions=2,
        )
        await _seed(
            runtime,
            entity_id="b-note",
            kind=NOTE_KIND,
            at=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
            revisions=4,
        )
        await _seed(
            runtime,
            entity_id="m-note",
            kind=NOTE_KIND,
            at=datetime(2026, 1, 3, 10, 0, tzinfo=UTC),
            revisions=1,
        )
        await _seed(
            runtime,
            entity_id="z-session",
            kind=SESSION_KIND,
            at=datetime(2026, 1, 2, 10, 0, tzinfo=UTC),
            revisions=3,
        )
        await _seed(
            runtime,
            entity_id="c-del",
            kind=SESSION_KIND,
            at=datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
            revisions=1,
            deleted=True,
        )

        # Default sort: id/asc, excludes deleted.
        status, default = _request(base, token=reader)
        assert status == 200
        assert default["sort_by"] == "id"
        assert default["order"] == "asc"
        assert _ids(default) == [
            "a-session",
            "b-note",
            "m-note",
            "z-session",
        ]
        assert default["total"] == 4
        assert default["count"] == 4
        for item in default["items"]:
            for key in (
                "id",
                "kind",
                "archive_id",
                "rev",
                "deleted",
                "updated_at",
                "facets",
                "object_ref",
                "ref",
            ):
                assert key in item
            for forbidden_key in (
                "provenance",
                "owners",
                "derived_by",
                "artifacts",
                "origin",
                "capabilities",
            ):
                assert forbidden_key not in item
        assert secret not in json.dumps(default)

        # id ordering explicit asc/desc.
        for order, expected in (
            ("asc", ["a-session", "b-note", "m-note", "z-session"]),
            ("desc", ["z-session", "m-note", "b-note", "a-session"]),
        ):
            status, body = _request(
                base + f"?sort_by=id&order={order}",
                token=reader,
            )
            assert status == 200
            assert body["sort_by"] == "id"
            assert body["order"] == order
            assert _ids(body) == expected

        # kind ordering.
        for order, expected in (
            ("asc", ["b-note", "m-note", "a-session", "z-session"]),
            ("desc", ["z-session", "a-session", "m-note", "b-note"]),
        ):
            status, body = _request(
                base + f"?sort_by=kind&order={order}",
                token=reader,
            )
            assert status == 200
            assert _ids(body) == expected

        # rev ordering.
        for order, expected in (
            ("asc", ["m-note", "a-session", "z-session", "b-note"]),
            ("desc", ["b-note", "z-session", "a-session", "m-note"]),
        ):
            status, body = _request(
                base + f"?sort_by=rev&order={order}",
                token=reader,
            )
            assert status == 200
            assert _ids(body) == expected

        # updated_at ordering (provenance timestamps).
        for order, expected in (
            ("asc", ["b-note", "z-session", "m-note", "a-session"]),
            ("desc", ["a-session", "m-note", "z-session", "b-note"]),
        ):
            status, body = _request(
                base + f"?sort_by=updated_at&order={order}",
                token=reader,
            )
            assert status == 200
            assert _ids(body) == expected

        # include_deleted + sorting.
        status, with_deleted = _request(
            base + "?include_deleted=true&sort_by=id&order=desc",
            token=reader,
        )
        assert status == 200
        assert _ids(with_deleted) == [
            "z-session",
            "m-note",
            "c-del",
            "b-note",
            "a-session",
        ]
        assert with_deleted["total"] == 5
        deleted_item = next(item for item in with_deleted["items"] if item["id"] == "c-del")
        assert deleted_item["deleted"] is True

        # Sorting happens before pagination.
        status, page1 = _request(
            base + "?sort_by=rev&order=desc&limit=2&offset=0",
            token=reader,
        )
        assert status == 200
        assert _ids(page1) == ["b-note", "z-session"]
        assert page1["count"] == 2
        assert page1["total"] == 4
        status, page2 = _request(
            base + "?sort_by=rev&order=desc&limit=2&offset=2",
            token=reader,
        )
        assert status == 200
        assert _ids(page2) == ["a-session", "m-note"]
        assert page2["count"] == 2
        assert page2["total"] == 4
        status, past_end = _request(
            base + "?sort_by=rev&order=desc&limit=2&offset=99",
            token=reader,
        )
        assert status == 200
        assert past_end["items"] == []
        assert past_end["count"] == 0
        assert past_end["total"] == 4

        # Combined kind/q/include_deleted + sorting.
        status, combined = _request(
            base + "?kind=note&q=note&include_deleted=true&sort_by=rev&order=desc",
            token=reader,
        )
        assert status == 200
        assert _ids(combined) == ["b-note", "m-note"]
        assert combined["total"] == 2
        assert combined["include_deleted"] is True
        status, combined_deleted = _request(
            base + "?q=-del&include_deleted=true&sort_by=rev&order=desc",
            token=reader,
        )
        assert status == 200
        assert _ids(combined_deleted) == ["c-del"]
        status, hidden_deleted = _request(
            base + "?q=-del&include_deleted=false&sort_by=rev&order=desc",
            token=reader,
        )
        assert status == 200
        assert _ids(hidden_deleted) == []

        # Invalid sort/order -> 400.
        for query_string in (
            "?sort_by=title",
            "?sort_by=",
            "?sort_by=unknown",
            "?order=up",
            "?order=",
            "?order=1",
            "?sort_by=id&sort_by=rev",
            "?order=asc&order=desc",
        ):
            status, problem = _request(base + query_string, token=reader)
            assert status == 400, query_string
            assert problem["code"] == "bad_request"

        # Scope and allowlist preserved.
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                base + "?sort_by=rev&order=desc",
                token=token,
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        status, restricted = _request(
            base + "?sort_by=rev&order=desc",
            token=restricted_reader,
        )
        assert status == 200
        assert _ids(restricted) == [
            "b-note",
            "z-session",
            "a-session",
            "m-note",
        ]
        status, denied = _request(
            base + "?sort_by=rev&order=desc",
            token=restricted_other,
        )
        assert status == 403
        assert denied["code"] == "forbidden"
        status, reserved = _request(
            info.api_url + "/api/v1/archives/hellen.catalog/entities?sort_by=id",
            token=info.token,
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
    finally:
        runtime.stop()
