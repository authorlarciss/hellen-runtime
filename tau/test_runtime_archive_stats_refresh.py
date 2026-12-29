"""tau: archive derived stats refresh endpoint."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Entity,
    EntityId,
    TextValue,
    make_artifact,
)

from hellen_runtime.events import RuntimeEvent, Subscription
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


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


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


async def _artifact_ref(runtime: Runtime, data: bytes) -> ArtifactRef:
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_artifact(data, "application/octet-stream")
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    return ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
    )


async def _missing_artifact_ref(runtime: Runtime, data: bytes) -> ArtifactRef:
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_artifact(data, "application/octet-stream")
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
    )
    errors = await storage.adopt_artifact(reference)
    assert not errors, errors
    return reference


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    artifacts: dict[str, ArtifactRef] | None = None,
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/stats/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts=artifacts or {},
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


def _refresh_url(info: Any, archive_id: str) -> str:
    return str(info.api_url) + f"/api/v1/archives/{archive_id}/stats/refresh"


async def test_stats_refresh_counts_dedup_missing_artifact_empty_cas_permission_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "stats-refresh-secret-token"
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
        # Create archive card with zero stats.
        status, card_created = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "arc-stats",
                "title": "Stats Archive",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
                "object_count": 0,
                "storage_bytes": 0,
            },
        )
        assert status == 201
        assert card_created["object_count"] == 0
        assert card_created["storage_bytes"] == 0
        rev0 = int(card_created["rev"])

        # Artifacts: A(5) shared by e1/e2, B(7), C(11), missing(99), D(13) deleted entity.
        ref_a = await _artifact_ref(runtime, b"A" * 5)
        ref_b = await _artifact_ref(runtime, b"B" * 7)
        ref_c = await _artifact_ref(runtime, b"C" * 11)
        ref_d = await _artifact_ref(runtime, b"D" * 13)
        missing = await _missing_artifact_ref(runtime, b"M" * 99)
        await _seed_entity(
            runtime,
            archive_id="arc-stats",
            entity_id="e1",
            artifacts={"a": ref_a, "b": ref_b},
        )
        await _seed_entity(
            runtime,
            archive_id="arc-stats",
            entity_id="e2",
            artifacts={"a-copy": ref_a, "c": ref_c, "missing": missing},
        )
        await _seed_entity(
            runtime,
            archive_id="arc-stats",
            entity_id="e-deleted",
            artifacts={"d": ref_d},
            deleted=True,
        )

        subscription = await _subscribe(runtime)
        try:
            # Permission/scope: archive.write required.
            for token in (reader, sessions_reader):
                status, forbidden = _request(
                    _refresh_url(info, "arc-stats"),
                    method="POST",
                    token=token,
                    payload={},
                )
                assert status == 403
                assert forbidden["code"] == "forbidden"

            # Main refresh: active entities=2, bytes A+B+C=23 (dedup A, skip missing/D).
            status, refreshed = _request(
                _refresh_url(info, "arc-stats"),
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 200
            assert refreshed["archive_id"] == "arc-stats"
            assert refreshed["object_count"] == 2
            assert refreshed["storage_bytes"] == 23
            assert refreshed["rev"] == rev0 + 1
            assert refreshed["status"] == "active"
            assert refreshed["card"]["object_count"] == 2
            assert refreshed["card"]["storage_bytes"] == 23
            assert refreshed["card"]["rev"] == refreshed["rev"]
            serialized = json.dumps(refreshed)
            for forbidden_text in (
                ref_a.content_hash,
                ref_b.content_hash,
                ref_c.content_hash,
                "AAAAA",
                "BBBBBBB",
                secret,
            ):
                assert forbidden_text not in serialized
            event = await _next_event(runtime, subscription)
            assert event.type == "archive.card.stats_updated"
            assert event.data["archive_id"] == "arc-stats"
            assert event.data["object_count"] == 2
            assert event.data["storage_bytes"] == 23
            assert event.data["rev"] == refreshed["rev"]
            assert secret not in json.dumps(event.data)

            # CAS: matching expected_rev succeeds; stale conflicts without changes.
            rev1 = int(refreshed["rev"])
            status, matching = _request(
                _refresh_url(info, "arc-stats"),
                method="POST",
                token=writer,
                payload={"expected_rev": rev1},
            )
            assert status == 200
            assert matching["rev"] == rev1 + 1
            assert matching["object_count"] == 2
            assert matching["storage_bytes"] == 23
            rev2 = int(matching["rev"])
            status, stale = _request(
                _refresh_url(info, "arc-stats"),
                method="POST",
                token=writer,
                payload={"expected_rev": rev1},
            )
            assert status == 409
            assert stale["code"] == "archive_conflict"
            assert "rev conflict" in stale["message"]
            status, current = _request(base + "/arc-stats", token=reader)
            assert status == 200
            assert current["rev"] == rev2
            assert current["object_count"] == 2
            assert current["storage_bytes"] == 23

            # Query expected_rev works; invalid payload/CAS/method -> 400/405.
            status, query_cas = _request(
                _refresh_url(info, "arc-stats") + f"?expected_rev={rev2}",
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 200
            assert query_cas["rev"] == rev2 + 1
            for payload in (
                {"expected_rev": -1},
                {"expected_rev": True},
                {"expected_rev": "1"},
                {"unknown": 1},
            ):
                status, problem = _request(
                    _refresh_url(info, "arc-stats"),
                    method="POST",
                    token=writer,
                    payload=payload,
                )
                assert status == 400, payload
                assert problem["code"] == "bad_request"
            status, method_problem = _request(
                _refresh_url(info, "arc-stats"),
                method="GET",
                token=info.token,
            )
            assert status == 405
            assert method_problem["code"] == "method_not_allowed"

            # Empty archive with card -> 409; missing card/archive -> 404.
            status, empty_card = _request(
                base,
                method="POST",
                token=writer,
                payload={
                    "archive_id": "empty-card",
                    "title": "Empty",
                    "primary_type_id": "hellen.session",
                    "created_at": "2026-01-01T10:00:00Z",
                    "updated_at": "2026-01-01T10:00:00Z",
                },
            )
            assert status == 201
            status, empty_problem = _request(
                _refresh_url(info, "empty-card"),
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 409
            assert empty_problem["code"] == "archive_empty"
            status, missing_problem = _request(
                _refresh_url(info, "no-such-archive"),
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 404
            assert missing_problem["code"] == "archive_not_found"
            # Entities without catalog card -> update_stats NotFound -> 404.
            await _seed_entity(
                runtime,
                archive_id="no-card",
                entity_id="orphan",
                artifacts={"a": ref_a},
            )
            status, no_card_problem = _request(
                _refresh_url(info, "no-card"),
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 404
            assert no_card_problem["code"] == "archive_not_found"

            # Reserved hellen.catalog -> 404, no card leak.
            status, card = _request(
                base,
                method="POST",
                token=writer,
                payload={
                    "archive_id": "card-only",
                    "title": "Card Only",
                    "primary_type_id": "hellen.session",
                    "created_at": "2026-01-01T10:00:00Z",
                    "updated_at": "2026-01-01T10:00:00Z",
                },
            )
            assert status == 201
            status, reserved = _request(
                _refresh_url(info, "hellen.catalog"),
                method="POST",
                token=writer,
                payload={},
            )
            assert status == 404
            assert reserved["code"] == "archive_not_found"
            assert "card-only" not in json.dumps(reserved)
        finally:
            await _unsubscribe(runtime, subscription)
    finally:
        runtime.stop()

    # Reopen: refreshed stats persist; refresh after adding a new entity updates again.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, card = _request(base + "/arc-stats", token=reopened_info.token)
        assert status == 200
        assert card["object_count"] == 2
        assert card["storage_bytes"] == 23
        rev_persisted = int(card["rev"])
        ref_e = await _artifact_ref(reopened, b"E" * 4)
        await _seed_entity(
            reopened,
            archive_id="arc-stats",
            entity_id="e-new",
            artifacts={"e": ref_e},
        )
        status, refreshed = _request(
            _refresh_url(reopened_info, "arc-stats"),
            method="POST",
            token=reopened_info.token,
            payload={"expected_rev": rev_persisted},
        )
        assert status == 200
        assert refreshed["object_count"] == 3
        assert refreshed["storage_bytes"] == 27
        assert refreshed["rev"] == rev_persisted + 1
        status, card = _request(base + "/arc-stats", token=reopened_info.token)
        assert status == 200
        assert card["object_count"] == 3
        assert card["storage_bytes"] == 27
        assert card["rev"] == refreshed["rev"]
    finally:
        reopened.stop()
