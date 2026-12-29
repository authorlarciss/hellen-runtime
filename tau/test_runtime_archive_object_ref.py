"""tau: canonical ObjectRef/ref URI in safe archive entity payloads."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.alpha import ObjectRef
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

from hellen_runtime.archives import (
    ArchiveCatalogApiError,
    canonical_entity_ref,
)
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
ENTITY_KIND = "hellen.session.session"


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
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/refs/{entity_id}"),)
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
    return entity


def _expected_ref(archive_id: str, kind: str, entity_id: str) -> str:
    return ObjectRef(archive_id=archive_id, kind=kind, object_id=entity_id).to_uri()


def _assert_no_internal(payload: dict[str, Any]) -> None:
    for forbidden in (
        "provenance",
        "owners",
        "derived_by",
        "artifacts",
        "origin",
        "capabilities",
    ):
        assert forbidden not in payload


def _assert_canonical_payload(
    payload: dict[str, Any],
    *,
    archive_id: str,
    entity_id: str,
    kind: str = ENTITY_KIND,
    deleted: bool = False,
) -> str:
    expected = _expected_ref(archive_id, kind, entity_id)
    assert payload["id"] == entity_id
    assert payload["kind"] == kind
    assert payload["archive_id"] == archive_id
    assert payload["deleted"] is deleted
    assert payload["object_ref"] == expected
    assert payload["ref"] == expected
    assert payload["object_ref"] == payload["ref"]
    assert ObjectRef.from_uri(payload["object_ref"]) == ObjectRef(
        archive_id=archive_id,
        kind=kind,
        object_id=entity_id,
    )
    for key in ("rev", "updated_at", "facets"):
        assert key in payload
    _assert_no_internal(payload)
    return expected


def test_canonical_entity_ref_validates_archive_kind_id() -> None:
    valid = canonical_entity_ref(
        archive_id="arc-a",
        kind=ENTITY_KIND,
        entity_id="same-id",
    )
    assert valid == "hellen://archive/arc-a/hellen.session.session/same-id"
    for kwargs in (
        {"archive_id": "bad/id", "kind": ENTITY_KIND, "entity_id": "x"},
        {"archive_id": "", "kind": ENTITY_KIND, "entity_id": "x"},
        {"archive_id": "arc-a", "kind": "Bad-Kind", "entity_id": "x"},
        {"archive_id": "arc-a", "kind": ENTITY_KIND, "entity_id": ""},
        {"archive_id": "arc-a", "kind": ENTITY_KIND, "entity_id": " x "},
        {"archive_id": "arc-a", "kind": ENTITY_KIND, "entity_id": "x\x01"},
        {"archive_id": "arc-a", "kind": ENTITY_KIND, "entity_id": "x" * 513},
    ):
        with pytest.raises(ArchiveCatalogApiError) as exc_info:
            canonical_entity_ref(**kwargs)
        assert exc_info.value.http_status == 400
        assert exc_info.value.code == "bad_request"


async def test_object_ref_payloads_list_restore_delete_percent_cross_and_readonly(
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
        special_id = "id/with:chars % ? #"
        encoded_restore_id = "enc/with:chars%?#"
        encoded_delete_id = "del/with:chars%?#"
        await _seed_entity(runtime, archive_id="arc-a", entity_id="same-id")
        await _seed_entity(runtime, archive_id="arc-b", entity_id="same-id")
        await _seed_entity(runtime, archive_id="arc-a", entity_id=special_id)
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id=encoded_restore_id,
            deleted=True,
        )
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id=encoded_delete_id,
        )

        # List payloads: canonical refs + existing safe fields, no internals.
        for archive_id, requested_id in (
            ("arc-a", "same-id"),
            ("arc-b", "same-id"),
            ("arc-a", special_id),
        ):
            status, listed = _request(
                base + f"/{archive_id}/entities?include_deleted=true&limit=200",
                token=reader,
            )
            assert status == 200
            payloads = listed["entities"]
            assert payloads == listed["items"]
            item = next(entry for entry in payloads if entry["id"] == requested_id)
            canonical = _assert_canonical_payload(
                item,
                archive_id=archive_id,
                entity_id=requested_id,
            )
            if requested_id == special_id:
                assert "%2F" in canonical
                assert "%20" in canonical
                assert "%25" in canonical
                assert "%3F" in canonical
                assert "%23" in canonical
                decoded = ObjectRef.from_uri(canonical)
                assert decoded.archive_id == archive_id
                assert decoded.kind == ENTITY_KIND
                assert decoded.object_id == special_id
        # Cross-archive same raw id yields distinct canonical URIs.
        assert _expected_ref("arc-a", ENTITY_KIND, "same-id") != _expected_ref(
            "arc-b",
            ENTITY_KIND,
            "same-id",
        )
        assert "hellen://archive/arc-a/" in _expected_ref(
            "arc-a",
            ENTITY_KIND,
            special_id,
        )
        assert "hellen://archive/arc-b/" in _expected_ref(
            "arc-b",
            ENTITY_KIND,
            "same-id",
        )

        # Restore payload (percent-encoded path id) carries canonical refs.
        restore_path = quote(encoded_restore_id, safe="")
        status, restored = _request(
            base + f"/arc-a/entities/{restore_path}/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        expected_restore = _assert_canonical_payload(
            restored,
            archive_id="arc-a",
            entity_id=encoded_restore_id,
            deleted=False,
        )
        assert "%2F" in expected_restore
        assert "%25" in expected_restore
        assert set(restored["entity"]) == set(restored) - {"entity"}
        _assert_canonical_payload(
            restored["entity"],
            archive_id="arc-a",
            entity_id=encoded_restore_id,
            deleted=False,
        )

        # Delete payload (percent-encoded path id) carries canonical refs.
        delete_path = quote(encoded_delete_id, safe="")
        status, deleted = _request(
            base + f"/arc-a/entities/{delete_path}",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        expected_delete = _assert_canonical_payload(
            deleted,
            archive_id="arc-a",
            entity_id=encoded_delete_id,
            deleted=True,
        )
        assert "%2F" in expected_delete
        assert deleted["status"] == "deleted"
        assert set(deleted["entity"]) == set(deleted) - {"entity", "status"}
        _assert_canonical_payload(
            deleted["entity"],
            archive_id="arc-a",
            entity_id=encoded_delete_id,
            deleted=True,
        )

        # Cross-archive same id delete/restore stays scoped and canonical.
        status, deleted_a = _request(
            base + "/arc-a/entities/same-id",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        _assert_canonical_payload(
            deleted_a,
            archive_id="arc-a",
            entity_id="same-id",
            deleted=True,
        )
        status, listed_b = _request(
            base + "/arc-b/entities?limit=200",
            token=reader,
        )
        assert status == 200
        item_b = next(item for item in listed_b["entities"] if item["id"] == "same-id")
        _assert_canonical_payload(
            item_b,
            archive_id="arc-b",
            entity_id="same-id",
            deleted=False,
        )
        status, restored_a = _request(
            base + "/arc-a/entities/same-id/restore",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 200
        _assert_canonical_payload(
            restored_a,
            archive_id="arc-a",
            entity_id="same-id",
            deleted=False,
        )
        assert _expected_ref("arc-a", ENTITY_KIND, "same-id") != _expected_ref(
            "arc-b",
            ENTITY_KIND,
            "same-id",
        )

        # Read-only /api/v1/entities list/detail also expose canonical refs.
        status, session_list = _request(
            info.api_url + "/api/v1/entities?kind=session&limit=20",
            token=reader,
        )
        assert status == 200
        session_cards = session_list["entities"]
        assert session_cards
        for card in session_cards:
            assert card["ref"] == card["object_ref"]
            assert card["ref"] == _expected_ref(
                runtime.archive_id,
                str(card["kind"]),
                str(card["id"]),
            )
            assert ObjectRef.from_uri(card["ref"]).archive_id == runtime.archive_id
            # Existing read-only card fields preserved.
            assert "address" in card
            assert "rev" in card
            assert "facets" in card
            assert "provenance" in card
        session_card = session_cards[0]
        status, session_detail = _request(
            info.api_url + f"/api/v1/entities/{quote(str(session_card['id']), safe='')}",
            token=reader,
        )
        assert status == 200
        assert session_detail["object_ref"] == _expected_ref(
            runtime.archive_id,
            str(session_detail["kind"]),
            str(session_detail["id"]),
        )
        assert session_detail["ref"] == session_detail["object_ref"]
    finally:
        runtime.stop()
