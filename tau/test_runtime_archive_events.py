"""tau: runtime archive.card.* events on successful catalog mutations."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.events import RuntimeEvent, Subscription
from hellen_runtime.runtime import Runtime

EVENT_FIELDS = {
    "archive_id",
    "title",
    "type_id",
    "status",
    "owner",
    "favorite",
    "rev",
    "object_count",
    "storage_bytes",
}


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
    object_count: int = 0,
    storage_bytes: int = 0,
    description: str = "secret-description-value",
    tags: tuple[str, ...] = ("tag-one", "tag-two"),
) -> dict[str, Any]:
    return {
        "archive_id": archive_id,
        "title": title or f"Archive {archive_id}",
        "description": description,
        "primary_type_id": primary_type_id,
        "type_version": "1.2.3",
        "config_rev": 4,
        "owner": owner,
        "tags": list(tags),
        "favorite": favorite,
        "icon": "folder-icon-secret",
        "color": "#336699",
        "status": status,
        "created_at": "2026-01-01T10:00:00Z",
        "updated_at": "2026-01-01T10:00:00Z",
        "object_count": object_count,
        "storage_bytes": storage_bytes,
    }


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
        raise AssertionError("event subscription closed")
    return event


def _assert_event(
    event: RuntimeEvent,
    *,
    event_type: str,
    response: dict[str, Any],
) -> None:
    assert event.type == event_type
    assert set(event.data) == EVENT_FIELDS
    assert event.data == {
        "archive_id": response["archive_id"],
        "title": response["title"],
        "type_id": response["primary_type_id"],
        "status": response["status"],
        "owner": response["owner"],
        "favorite": response["favorite"],
        "rev": response["rev"],
        "object_count": response["object_count"],
        "storage_bytes": response["storage_bytes"],
    }
    serialized = json.dumps(event.data)
    for forbidden in (
        "facets",
        "provenance",
        "secret-description-value",
        "tag-one",
        "tag-two",
        "folder-icon-secret",
        "archive-secret-env-token",
    ):
        assert forbidden not in serialized


async def test_archive_card_events_success_payloads_and_failed_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", "archive-secret-env-token")
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        subscription = await _subscribe(runtime)
        try:
            status, created = _request(
                base,
                method="POST",
                token=info.token,
                payload=_card_payload(
                    "event-card",
                    title="Event Card",
                    owner="alice",
                    favorite=True,
                    object_count=2,
                    storage_bytes=128,
                ),
            )
            assert status == 201
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.created",
                response=created,
            )

            rev1 = int(created["rev"])
            status, updated = _request(
                base + "/event-card",
                method="PATCH",
                token=info.token,
                payload={
                    "expected_rev": rev1,
                    "title": "Event Card Updated",
                    "owner": "bob",
                    "favorite": False,
                    "type_id": "acme.notes",
                    "status": "archived",
                },
            )
            assert status == 200
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.updated",
                response=updated,
            )
            assert event.data["type_id"] == "acme.notes"
            assert event.data["status"] == "archived"
            assert event.data["owner"] == "bob"
            rev2 = int(updated["rev"])

            status, stats = _request(
                base + "/event-card/stats",
                method="PATCH",
                token=info.token,
                payload={
                    "object_count": 7,
                    "storage_bytes": 4096,
                    "expected_rev": rev2,
                },
            )
            assert status == 200
            event = await _next_event(runtime, subscription)
            assert event.type == "archive.card.stats_updated"
            _assert_event(
                event,
                event_type="archive.card.stats_updated",
                response=stats,
            )
            assert event.data["object_count"] == 7
            assert event.data["storage_bytes"] == 4096
            rev3 = int(stats["rev"])

            # Stats-only PATCH on card also emits stats_updated (not updated).
            status, stats2 = _request(
                base + "/event-card",
                method="PATCH",
                token=info.token,
                payload={"storage_bytes": 8192, "expected_rev": rev3},
            )
            assert status == 200
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.stats_updated",
                response=stats2,
            )
            rev4 = int(stats2["rev"])

            status, deleted = _request(
                base + "/event-card",
                method="DELETE",
                token=info.token,
                payload={"expected_rev": rev4},
            )
            assert status == 200
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.deleted",
                response=deleted,
            )
            assert event.data["status"] == "deleted"
            rev5 = int(deleted["rev"])

            status, restored = _request(
                base + "/event-card/restore",
                method="POST",
                token=info.token,
                payload={"expected_rev": rev5},
            )
            assert status == 200
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.restored",
                response=restored,
            )
            assert event.data["status"] == "active"
            rev6 = int(restored["rev"])

            # A series of failed 4xx operations must not publish events.
            failed_cases: list[tuple[str, str, dict[str, Any] | None, int]] = [
                ("POST", "", _card_payload("event-card"), 409),
                ("POST", "", _card_payload("hellen.catalog"), 409),
                ("POST", "", {"title": "missing id"}, 400),
                ("GET", "/missing-card", None, 404),
                ("PATCH", "/missing-card", {"expected_rev": 1, "title": "x"}, 404),
                ("PATCH", "/event-card", {"title": "no rev"}, 400),
                (
                    "PATCH",
                    "/event-card",
                    {"expected_rev": rev6 - 1, "title": "stale"},
                    409,
                ),
                (
                    "PATCH",
                    "/event-card",
                    {"expected_rev": rev6, "unknown": True},
                    400,
                ),
                (
                    "PATCH",
                    "/event-card/stats",
                    {"object_count": -1, "expected_rev": rev6},
                    400,
                ),
                (
                    "DELETE",
                    "/missing-card",
                    {"expected_rev": 1},
                    404,
                ),
                (
                    "POST",
                    "/hellen.catalog/restore",
                    None,
                    409,
                ),
            ]
            for method, suffix, payload, expected in failed_cases:
                status, _ = _request(
                    base + suffix,
                    method=method,
                    token=info.token,
                    payload=payload,
                )
                assert status == expected, (method, suffix, payload)

            # Next event belongs to this successful create: no failed events queued.
            status, sentinel = _request(
                base,
                method="POST",
                token=info.token,
                payload=_card_payload("event-sentinel", title="Sentinel"),
            )
            assert status == 201
            event = await _next_event(runtime, subscription)
            _assert_event(
                event,
                event_type="archive.card.created",
                response=sentinel,
            )
            assert event.data["archive_id"] == "event-sentinel"
        finally:
            await _unsubscribe(runtime, subscription)
    finally:
        runtime.stop()

    # Reopen: old events are not replayed; new mutations publish fresh events.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, fetched = _request(base + "/event-card", token=reopened_info.token)
        assert status == 200
        rev_reopen = int(fetched["rev"])
        subscription = await _subscribe(reopened)
        try:
            status, failed = _request(
                base,
                method="POST",
                token=reopened_info.token,
                payload=_card_payload("event-sentinel"),
            )
            assert status == 409
            assert failed["code"] == "archive_exists"
            status, updated = _request(
                base + "/event-card",
                method="PATCH",
                token=reopened_info.token,
                payload={
                    "expected_rev": rev_reopen,
                    "title": "After Reopen",
                    "owner": "carol",
                    "favorite": True,
                },
            )
            assert status == 200
            event = await _next_event(reopened, subscription)
            _assert_event(
                event,
                event_type="archive.card.updated",
                response=updated,
            )
            assert event.data["title"] == "After Reopen"
            assert event.data["owner"] == "carol"
            assert event.data["rev"] == rev_reopen + 1
            status, created = _request(
                base,
                method="POST",
                token=reopened_info.token,
                payload=_card_payload("reopen-new", title="Reopen New"),
            )
            assert status == 201
            event = await _next_event(reopened, subscription)
            _assert_event(
                event,
                event_type="archive.card.created",
                response=created,
            )
            assert event.data["archive_id"] == "reopen-new"
        finally:
            await _unsubscribe(reopened, subscription)
    finally:
        reopened.stop()
