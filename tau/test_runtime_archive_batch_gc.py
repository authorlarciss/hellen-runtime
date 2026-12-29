"""tau: runtime batch tombstone GC endpoint (`POST /api/v1/archive/gc`)."""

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
    ReferenceValue,
    TextValue,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_WRITE,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
SESSION_KIND = Kind("hellen.session.session")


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


async def _seed(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    parents: tuple[str, ...] = (),
    deleted: bool = False,
) -> None:
    facets: dict[str, tuple[Any, ...]] = {
        "hellen.session.session_cwd": (TextValue(value=f"/batch/{entity_id}"),)
    }
    if parents:
        facets["core.parent"] = tuple(ReferenceValue(target=EntityId(parent)) for parent in parents)
    entity = Entity(
        id=EntityId(entity_id),
        kind=SESSION_KIND,
        provenance=Provenance(actor=Actor.USER, source="batch-gc-test", at=NOW),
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


async def _tombstone(runtime: Runtime, archive_id: str, entity_id: str) -> None:
    storage: Any = runtime.archive_storage
    assert storage is not None
    stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
    assert stored is not None
    errors = await storage.upsert(replace(stored, deleted_at=NOW))
    assert not errors, errors


async def _exists(runtime: Runtime, archive_id: str, entity_id: str) -> bool:
    storage: Any = runtime.archive_storage
    assert storage is not None
    entities = await storage.list_entities(include_deleted=True, archive_id=archive_id)
    return any(str(item.id) == entity_id for item in entities)


def _by_archive(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["archive_id"]: entry for entry in report["archives"]}


async def test_batch_tombstone_gc_dry_run_delete_multiple_allowlist_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "batch-gc-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    settings = "settings"
    settings_b = "settings-b"
    archive_writer = "archive-writer"
    archive_reader = "archive-reader"
    sessions_reader = "sessions-reader"
    client_tokens = {
        settings: ClientToken(
            "s",
            "user:s",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        settings_b: ClientToken(
            "sb",
            "user:sb",
            frozenset({SCOPE_SETTINGS_WRITE}),
            archive_ids=frozenset({"arc-b"}),
        ),
        archive_writer: ClientToken(
            "aw",
            "user:aw",
            frozenset({SCOPE_ARCHIVE_WRITE}),
        ),
        archive_reader: ClientToken(
            "ar",
            "user:ar",
            frozenset({SCOPE_ARCHIVE_READ}),
        ),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        base = info.api_url
        gc_url = base + "/api/v1/archive/gc"
        # Cards for omitted-archives mode.
        for archive_id in ("arc-a", "arc-b", "arc-empty"):
            status, _ = _request(
                base + "/api/v1/archives",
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
            assert status == 201

        # arc-a: unreferenced tombstone + referenced tombstone + live entity.
        await _seed(runtime, archive_id="arc-a", entity_id="a-gone", deleted=True)
        await _seed(runtime, archive_id="arc-a", entity_id="a-ref")
        await _seed(
            runtime,
            archive_id="arc-a",
            entity_id="a-child",
            parents=("a-ref",),
        )
        await _tombstone(runtime, "arc-a", "a-ref")
        await _seed(runtime, archive_id="arc-a", entity_id="a-live")
        # arc-b: unreferenced + active-reference + deleted-reference tombstones.
        await _seed(runtime, archive_id="arc-b", entity_id="b-gone", deleted=True)
        await _seed(runtime, archive_id="arc-b", entity_id="b-ref")
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="b-child",
            parents=("b-ref",),
        )
        await _tombstone(runtime, "arc-b", "b-ref")
        await _seed(runtime, archive_id="arc-b", entity_id="b-del-ref")
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="b-del-child",
            parents=("b-del-ref",),
        )
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="b-del-guard",
            parents=("b-del-child",),
        )
        await _tombstone(runtime, "arc-b", "b-del-child")
        await _tombstone(runtime, "arc-b", "b-del-ref")
        await _seed(runtime, archive_id="arc-b", entity_id="b-live")

        # Scope: settings.write required; methods non-POST -> 405.
        for token in (archive_writer, archive_reader, sessions_reader):
            status, forbidden = _request(
                gc_url,
                method="POST",
                token=token,
                payload={"archives": ["arc-a"]},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        for method in ("GET", "PUT", "PATCH", "DELETE"):
            for token in (settings, info.token):
                status, problem = _request(
                    gc_url,
                    method=method,
                    token=token,
                    payload={},
                )
                assert status == 405, (method, token, problem)
                assert problem["code"] == "method_not_allowed"

        # Default dry_run=true: no deletion, per-archive counts + totals.
        status, dry = _request(
            gc_url,
            method="POST",
            token=settings,
            payload={"archives": ["arc-a", "arc-b"]},
        )
        assert status == 200
        assert dry["dry_run"] is True
        assert dry["results"] == dry["archives"]
        by_archive = _by_archive(dry)
        assert set(by_archive) == {"arc-a", "arc-b"}
        arc_a = by_archive["arc-a"]
        assert arc_a["scanned"] == arc_a["tombstones"] == 2
        assert arc_a["purged"] == 0
        assert arc_a["skipped"] == 1
        assert arc_a["failed"] == 0
        assert arc_a["would_purge"] == 1
        assert arc_a["purged_ids"] == []
        assert arc_a["would_purge_ids"] == ["a-gone"]
        assert arc_a["skipped_items"] == [{"entity_id": "a-ref", "reason": "reference_in_use"}]
        arc_b = by_archive["arc-b"]
        assert arc_b["scanned"] == arc_b["tombstones"] == 4
        assert arc_b["purged"] == 0
        assert arc_b["skipped"] == 3
        assert arc_b["failed"] == 0
        assert arc_b["would_purge"] == 1
        assert arc_b["would_purge_ids"] == ["b-gone"]
        assert arc_b["skipped_items"] == [
            {"entity_id": "b-del-child", "reason": "reference_in_use"},
            {"entity_id": "b-del-ref", "reason": "reference_in_use"},
            {"entity_id": "b-ref", "reason": "reference_in_use"},
        ]
        assert dry["purged"] == dry["total_purged"] == 0
        assert dry["skipped"] == dry["total_skipped"] == 4
        assert dry["failed"] == dry["total_failed"] == 0
        assert dry["would_purge"] == 2
        assert dry["totals"] == {
            "purged": 0,
            "skipped": 4,
            "failed": 0,
            "would_purge": 2,
        }
        serialized = json.dumps(dry)
        assert secret not in serialized
        assert "provenance" not in serialized
        assert "artifacts" not in serialized
        for archive_id, entity_id in (
            ("arc-a", "a-gone"),
            ("arc-a", "a-ref"),
            ("arc-b", "b-gone"),
            ("arc-b", "b-ref"),
            ("arc-b", "b-del-ref"),
        ):
            assert await _exists(runtime, archive_id, entity_id)

        # Omitted archives => all catalog cards allowed to token.
        status, all_dry = _request(
            gc_url,
            method="POST",
            token=settings,
            payload={},
        )
        assert status == 200
        assert set(_by_archive(all_dry)) == {"arc-a", "arc-b", "arc-empty"}
        assert _by_archive(all_dry)["arc-empty"]["scanned"] == 0
        status, allow_b_dry = _request(
            gc_url,
            method="POST",
            token=settings_b,
            payload={},
        )
        assert status == 200
        assert set(_by_archive(allow_b_dry)) == {"arc-b"}
        assert all_dry["dry_run"] is True

        # Allowlist/validation errors happen before any purge.
        for token, case_payload, expected_status, expected_code in (
            (settings_b, {"archives": ["arc-a"]}, 403, "forbidden"),
            (
                settings_b,
                {"archives": ["arc-a", "arc-b"]},
                403,
                "forbidden",
            ),
            (settings, {"archives": ["hellen.catalog"]}, 404, "archive_not_found"),
            (
                settings,
                {"archives": ["arc-a", "hellen.catalog"]},
                404,
                "archive_not_found",
            ),
            (
                settings,
                {"archives": ["arc-a", "no-such"]},
                404,
                "archive_not_found",
            ),
        ):
            status, problem = _request(
                gc_url,
                method="POST",
                token=token,
                payload=case_payload,
            )
            assert status == expected_status, case_payload
            assert problem["code"] == expected_code
            assert await _exists(runtime, "arc-a", "a-gone")
        bad_payloads: tuple[dict[str, object], ...] = (
            {"archives": []},
            {"archives": "arc-a"},
            {"archives": ["arc-a", ""]},
            {"archives": [123]},
            {"archives": ["bad/id"]},
            {"archives": ["arc-a"], "dry_run": "false"},
            {"archives": ["arc-a"], "unknown": 1},
        )
        for bad_payload in bad_payloads:
            status, problem = _request(
                gc_url,
                method="POST",
                token=settings,
                payload=bad_payload,
            )
            assert status == 400, bad_payload
            assert problem["code"] == "bad_request"
        for query_string, body in (
            ("?dry_run=maybe", {"archives": ["arc-a"]}),
            ("?dry_run=false", {"archives": ["arc-a"], "dry_run": True}),
        ):
            status, problem = _request(
                gc_url + query_string,
                method="POST",
                token=settings,
                payload=body,
            )
            assert status == 400, query_string
            assert problem["code"] == "bad_request"

        # Explicit dry_run=false purges unreferenced tombstones; refs skipped.
        status, purged = _request(
            gc_url,
            method="POST",
            token=settings,
            payload={"archives": ["arc-a", "arc-b"], "dry_run": False},
        )
        assert status == 200
        assert purged["dry_run"] is False
        by_archive = _by_archive(purged)
        arc_a = by_archive["arc-a"]
        assert arc_a["purged"] == 1
        assert arc_a["purged_ids"] == ["a-gone"]
        assert arc_a["skipped"] == 1
        assert arc_a["failed"] == 0
        arc_b = by_archive["arc-b"]
        assert arc_b["purged"] == 1
        assert arc_b["purged_ids"] == ["b-gone"]
        assert arc_b["skipped"] == 3
        assert arc_b["failed"] == 0
        assert purged["purged"] == purged["total_purged"] == 2
        assert purged["skipped"] == purged["total_skipped"] == 4
        assert purged["failed"] == purged["total_failed"] == 0
        assert not await _exists(runtime, "arc-a", "a-gone")
        assert await _exists(runtime, "arc-a", "a-ref")
        assert await _exists(runtime, "arc-a", "a-child")
        assert await _exists(runtime, "arc-a", "a-live")
        assert not await _exists(runtime, "arc-b", "b-gone")
        assert await _exists(runtime, "arc-b", "b-ref")
        assert await _exists(runtime, "arc-b", "b-del-child")
        assert await _exists(runtime, "arc-b", "b-del-ref")
        assert await _exists(runtime, "arc-b", "b-del-guard")
        assert await _exists(runtime, "arc-b", "b-live")

        # Query dry_run=false variant purges an unreferenced tombstone.
        await _seed(runtime, archive_id="arc-a", entity_id="a-query-gone", deleted=True)
        status, query_purged = _request(
            gc_url + "?dry_run=false",
            method="POST",
            token=settings,
            payload={"archives": ["arc-a"]},
        )
        assert status == 200
        assert query_purged["dry_run"] is False
        assert _by_archive(query_purged)["arc-a"]["purged_ids"] == ["a-query-gone"]
        assert not await _exists(runtime, "arc-a", "a-query-gone")

        # Reopen: purged gone, referenced remain, new tombstone can be purged.
        await _seed(runtime, archive_id="arc-a", entity_id="reopen-gone", deleted=True)
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        gc_url = reopened_info.api_url + "/api/v1/archive/gc"
        assert not await _exists(reopened, "arc-a", "a-gone")
        assert await _exists(reopened, "arc-a", "a-ref")
        assert await _exists(reopened, "arc-b", "b-ref")
        assert await _exists(reopened, "arc-a", "reopen-gone")
        status, reopen_purged = _request(
            gc_url,
            method="POST",
            token=settings,
            payload={"archives": ["arc-a"], "dry_run": False},
        )
        assert status == 200
        assert _by_archive(reopen_purged)["arc-a"]["purged_ids"] == ["reopen-gone"]
        assert not await _exists(reopened, "arc-a", "reopen-gone")
        assert await _exists(reopened, "arc-a", "a-ref")
    finally:
        reopened.stop()
