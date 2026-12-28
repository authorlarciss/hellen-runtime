"""tau: runtime private memory notes HTTP API, owners, events and reopen."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.events import RuntimeEvent, Subscription
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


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


async def _create_session(tmp_path: Path, info: Any) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _add_participant(
    info: Any,
    sid: str,
    participant_id: str,
    *,
    kind: str = "agent",
) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": participant_id,
            "kind": kind,
            "display_name": participant_id.title(),
        },
    )
    assert status == 201


async def _disable_participant(info: Any, sid: str, participant_id: str) -> None:
    status, patched = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants/{participant_id}",
        method="PATCH",
        token=info.token,
        payload={"status": "disabled"},
    )
    assert status == 200
    assert patched["status"] == "disabled"


async def _subscribe(runtime: Runtime) -> Subscription:
    async def subscribe() -> Subscription:
        return await runtime._events.subscribe()

    return await runtime._call_on_loop(subscribe())


async def _unsubscribe(runtime: Runtime, subscription: Subscription) -> None:
    async def unsubscribe() -> None:
        await runtime._events.unsubscribe(subscription)

    await runtime._call_on_loop(unsubscribe())


async def _next_event(
    runtime: Runtime,
    subscription: Subscription,
    *,
    event_type: str | None = None,
) -> RuntimeEvent:
    for _ in range(20):

        async def get() -> RuntimeEvent | None:
            return await subscription.get()

        event = await asyncio.wait_for(runtime._call_on_loop(get()), timeout=2.0)
        if event is None:
            raise AssertionError("event subscription closed")
        if event_type is None or event.type == event_type:
            return event
    raise AssertionError(f"event {event_type!r} not received")


def _note_payload_checks(payload: dict[str, Any], *, text: str, owner: str) -> None:
    assert isinstance(payload["id"], str) and payload["id"]
    assert payload["note_id"] == payload["id"]
    assert payload["text"] == text
    assert payload["owner"] == owner
    assert payload["author"] in {"user", "agent"}
    assert payload["participant_id"] == (
        owner.removeprefix("participant:") if owner.startswith("participant:") else None
    )
    assert payload["visibility"] == ("shared" if owner == "shared" else "participant")
    assert "supersedes" in payload
    assert payload["created_at"]
    assert payload["updated_at"]
    assert payload["session_id"]


async def test_notes_create_list_get_owner_visibility_and_capabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "notes-secret-api-key"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert "sessions.notes" in info.capabilities
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert "sessions.notes" in caps["capabilities"]
        sid = await _create_session(tmp_path, info)
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        await _add_participant(info, sid, "human", kind="user")
        await _add_participant(info, sid, "dormant")
        await _disable_participant(info, sid, "dormant")
        base = info.api_url + f"/api/v1/sessions/{sid}/notes"

        status, created_shared = _request(
            base,
            method="POST",
            token=info.token,
            payload={"text": "shared note", "author": "user", "owner": "shared"},
        )
        assert status == 201
        shared = created_shared["note"]
        assert created_shared["item"] == shared
        assert created_shared["id"] == shared["id"]
        _note_payload_checks(shared, text="shared note", owner="shared")
        assert shared["author"] == "user"
        assert shared["supersedes"] is None
        shared_id = shared["id"]

        status, created_alice = _request(
            base,
            method="POST",
            token=info.token,
            payload={
                "text": "alice private",
                "author": "agent",
                "owner": "participant:alice",
            },
        )
        assert status == 201
        alice = created_alice["note"]
        _note_payload_checks(alice, text="alice private", owner="participant:alice")
        assert alice["author"] == "agent"
        alice_id = alice["id"]

        status, created_bob = _request(
            base,
            method="POST",
            token=info.token,
            payload={
                "text": "bob private",
                "author": "agent",
                "owner": "participant:bob",
            },
        )
        assert status == 201
        bob = created_bob["note"]
        bob_id = bob["id"]

        # Legacy/default owner omits private notes: shared only.
        status, listed = _request(base, token=info.token)
        assert status == 200
        assert [item["id"] for item in listed["notes"]] == [shared_id]
        assert listed["items"] == listed["notes"]
        assert listed["count"] == 1
        assert listed["active_only"] is True
        assert "owner" not in listed

        # Owner sees shared + own private only; foreign private hidden.
        status, alice_list = _request(base + "?owner=participant:alice", token=info.token)
        assert status == 200
        assert [item["id"] for item in alice_list["notes"]] == [shared_id, alice_id]
        assert alice_list["owner"] == "participant:alice"
        status, bob_list = _request(base + "?owner=participant:bob", token=info.token)
        assert status == 200
        assert [item["id"] for item in bob_list["notes"]] == [shared_id, bob_id]
        status, shared_list = _request(base + "?owner=shared", token=info.token)
        assert status == 200
        assert [item["id"] for item in shared_list["notes"]] == [shared_id]

        # Top-level get honors owner visibility and hides foreign/missing notes.
        notes_api = info.api_url + "/api/v1/notes"
        status, shared_get = _request(
            notes_api + f"/{shared_id}?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert shared_get["note"] == shared
        assert shared_get["id"] == shared_id
        status, alice_get = _request(
            notes_api + f"/{alice_id}?owner=participant:alice",
            token=info.token,
        )
        assert status == 200
        assert alice_get["note"]["text"] == "alice private"
        status, foreign = _request(
            notes_api + f"/{alice_id}?owner=participant:bob",
            token=info.token,
        )
        assert status == 404
        assert foreign["code"] == "note_not_found"
        status, legacy_private = _request(notes_api + f"/{alice_id}", token=info.token)
        assert status == 404
        assert legacy_private["code"] == "note_not_found"
        status, shared_no_owner = _request(notes_api + f"/{shared_id}", token=info.token)
        assert status == 200
        assert shared_no_owner["id"] == shared_id
        status, missing = _request(notes_api + "/note-missing", token=info.token)
        assert status == 404
        assert missing["code"] == "note_not_found"

        # Owner participant validation matches summaries/compactions:
        # unknown 404, non-agent 400, disabled 400 for create/list/get.
        for owner_value, expected_status, expected_code in (
            ("participant:nobody", 404, "participant_not_found"),
            ("participant:human", 400, "participant_not_agent"),
            ("participant:dormant", 400, "participant_disabled"),
        ):
            status, problem = _request(
                base,
                method="POST",
                token=info.token,
                payload={"text": "bad owner note", "owner": owner_value},
            )
            assert status == expected_status, owner_value
            assert problem["code"] == expected_code
            status, problem = _request(
                base + f"?owner={owner_value}",
                token=info.token,
            )
            assert status == expected_status, owner_value
            assert problem["code"] == expected_code
            status, problem = _request(
                notes_api + f"/{shared_id}?owner={owner_value}",
                token=info.token,
            )
            assert status == expected_status, owner_value
            assert problem["code"] == expected_code
        status, unchanged = _request(base, token=info.token)
        assert status == 200
        assert [item["id"] for item in unchanged["notes"]] == [shared_id]
        status, shared_still = _request(
            notes_api + f"/{shared_id}?owner=shared",
            token=info.token,
        )
        assert status == 200
        assert shared_still["id"] == shared_id

        # Legacy defaults: omitted author/owner -> user/shared, visible to legacy.
        status, legacy_created = _request(
            base,
            method="POST",
            token=info.token,
            payload={"text": "legacy default note"},
        )
        assert status == 201
        legacy = legacy_created["note"]
        assert legacy["owner"] == "shared"
        assert legacy["author"] == "user"
        assert legacy["supersedes"] is None
        assert legacy["participant_id"] is None

        # Sensitive env secret never appears in note responses/ready/capabilities.
        for surface in (
            json.dumps(created_shared),
            json.dumps(listed),
            json.dumps(shared_get),
            json.dumps(ready_payload(info)),
            json.dumps(caps),
        ):
            assert secret not in surface
    finally:
        runtime.stop()


async def test_notes_patch_revise_events_active_only_validation_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    sid = ""
    shared_id = ""
    alice_id = ""
    revised_id = ""
    try:
        sid = await _create_session(tmp_path, info)
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        await _add_participant(info, sid, "human", kind="user")
        await _add_participant(info, sid, "dormant")
        await _disable_participant(info, sid, "dormant")
        base = info.api_url + f"/api/v1/sessions/{sid}/notes"
        notes_api = info.api_url + "/api/v1/notes"
        subscription = await _subscribe(runtime)
        try:
            status, created = _request(
                base,
                method="POST",
                token=info.token,
                payload={
                    "text": "shared event note",
                    "author": "user",
                    "owner": "shared",
                    "note_id": "note-shared-1",
                },
            )
            assert status == 201
            shared = created["note"]
            shared_id = shared["id"]
            assert shared_id == "note-shared-1"
            event = await _next_event(
                runtime,
                subscription,
                event_type="session.note.created",
            )
            assert event.data["id"] == shared_id
            assert event.data["session_id"] == sid
            assert event.data["owner"] == "shared"
            assert event.data["text"] == "shared event note"
            assert event.data["supersedes"] is None
            assert "facets" not in json.dumps(event.data)

            status, created_alice = _request(
                base,
                method="POST",
                token=info.token,
                payload={
                    "id": "note-alice-1",
                    "text": "alice event note",
                    "author": "agent",
                    "owner": "participant:alice",
                },
            )
            assert status == 201
            alice = created_alice["note"]
            alice_id = alice["id"]
            assert alice_id == "note-alice-1"
            created_event = await _next_event(
                runtime,
                subscription,
                event_type="session.note.created",
            )
            assert created_event.data["id"] == alice_id
            assert created_event.data["owner"] == "participant:alice"

            # Duplicate id -> 409; missing supersedes -> 404; cross-owner -> 409.
            status, exists = _request(
                base,
                method="POST",
                token=info.token,
                payload={"text": "dup", "note_id": "note-shared-1"},
            )
            assert status == 409
            assert exists["code"] == "note_exists"
            status, missing_target = _request(
                base,
                method="POST",
                token=info.token,
                payload={"text": "bad", "supersedes": "missing-note"},
            )
            assert status == 404
            assert missing_target["code"] == "note_not_found"
            status, cross_owner = _request(
                base,
                method="POST",
                token=info.token,
                payload={
                    "text": "cross",
                    "owner": "participant:alice",
                    "supersedes": shared_id,
                },
            )
            assert status == 409
            assert cross_owner["code"] == "note_conflict"
            status, foreign_target = _request(
                base,
                method="POST",
                token=info.token,
                payload={
                    "text": "foreign target",
                    "owner": "participant:bob",
                    "supersedes": alice_id,
                },
            )
            assert status == 404
            assert foreign_target["code"] == "note_not_found"

            # Invalid payloads -> 400.
            invalid_payloads: list[dict[str, Any]] = [
                {},
                {"text": ""},
                {"text": "x", "author": "tool"},
                {"text": "x", "owner": "bogus"},
                {"text": "x", "owner": ""},
                {"text": "x", "unknown": True},
                {"text": "x", "id": "a", "note_id": "b"},
            ]
            for payload in invalid_payloads:
                status, problem = _request(
                    base,
                    method="POST",
                    token=info.token,
                    payload=payload,
                )
                assert status == 400, payload
                assert problem["code"] == "bad_request"
            status, bad_owner_list = _request(base + "?owner=bogus", token=info.token)
            assert status == 400
            status, bad_active = _request(base + "?active_only=maybe", token=info.token)
            assert status == 400
            status, missing_session_list = _request(
                info.api_url + "/api/v1/sessions/missing/notes",
                token=info.token,
            )
            assert status == 404
            assert missing_session_list["code"] == "session_not_found"
            status, missing_session_create = _request(
                info.api_url + "/api/v1/sessions/missing/notes",
                method="POST",
                token=info.token,
                payload={"text": "x"},
            )
            assert status == 404
            assert missing_session_create["code"] == "session_not_found"

            # PATCH updates in place, owner-scoped; emits updated event.
            status, patched = _request(
                notes_api + f"/{alice_id}",
                method="PATCH",
                token=info.token,
                payload={"text": "alice updated", "owner": "participant:alice"},
            )
            assert status == 200
            assert patched["id"] == alice_id
            assert patched["note"]["text"] == "alice updated"
            assert patched["note"]["owner"] == "participant:alice"
            updated_event = await _next_event(
                runtime,
                subscription,
                event_type="session.note.updated",
            )
            assert updated_event.data["id"] == alice_id
            assert updated_event.data["text"] == "alice updated"
            assert updated_event.data["author"] == "agent"

            # Foreign/missing PATCH hidden; shared note with foreign owner conflicts.
            status, foreign_patch = _request(
                notes_api + f"/{alice_id}",
                method="PATCH",
                token=info.token,
                payload={"text": "hijack", "owner": "participant:bob"},
            )
            assert status == 404
            assert foreign_patch["code"] == "note_not_found"
            status, missing_patch = _request(
                notes_api + "/missing-note",
                method="PATCH",
                token=info.token,
                payload={"text": "x"},
            )
            assert status == 404
            assert missing_patch["code"] == "note_not_found"
            status, shared_conflict = _request(
                notes_api + f"/{shared_id}",
                method="PATCH",
                token=info.token,
                payload={"text": "shared by alice", "owner": "participant:alice"},
            )
            assert status == 409
            assert shared_conflict["code"] == "note_conflict"
            for payload in (
                {},
                {"text": ""},
                {"text": "x", "author": "user"},
                {"text": "x", "unknown": 1},
            ):
                status, problem = _request(
                    notes_api + f"/{shared_id}",
                    method="PATCH",
                    token=info.token,
                    payload=payload,
                )
                assert status == 400, payload
                assert problem["code"] == "bad_request"
            status, mismatch = _request(
                notes_api + f"/{alice_id}?owner=participant:alice",
                method="PATCH",
                token=info.token,
                payload={"text": "x", "owner": "shared"},
            )
            assert status == 400

            # Revise appends replacement, supersedes old, emits revised event.
            status, revised = _request(
                notes_api + f"/{alice_id}/revise",
                method="POST",
                token=info.token,
                payload={
                    "text": "alice revised",
                    "owner": "participant:alice",
                    "new_id": "note-alice-2",
                },
            )
            assert status == 201
            revised_id = revised["id"]
            assert revised_id == "note-alice-2"
            assert revised["supersedes"] == alice_id
            assert revised["owner"] == "participant:alice"
            assert revised["author"] == "agent"
            revised_event = await _next_event(
                runtime,
                subscription,
                event_type="session.note.revised",
            )
            assert revised_event.data["id"] == revised_id
            assert revised_event.data["supersedes"] == alice_id
            assert revised_event.data["text"] == "alice revised"

            status, active_alice = _request(
                base + "?owner=participant:alice",
                token=info.token,
            )
            assert status == 200
            assert [item["id"] for item in active_alice["notes"]] == [
                shared_id,
                revised_id,
            ]
            status, all_alice = _request(
                base + "?owner=participant:alice&active_only=false",
                token=info.token,
            )
            assert status == 200
            assert [item["id"] for item in all_alice["notes"]] == [
                shared_id,
                alice_id,
                revised_id,
            ]
            status, old_get = _request(
                notes_api + f"/{alice_id}?owner=participant:alice",
                token=info.token,
            )
            assert status == 200
            assert old_get["supersedes"] is None

            # Owner validation on PATCH/revise queries and bodies.
            for owner_value, expected_status, expected_code in (
                ("participant:nobody", 404, "participant_not_found"),
                ("participant:human", 400, "participant_not_agent"),
                ("participant:dormant", 400, "participant_disabled"),
            ):
                status, problem = _request(
                    notes_api + f"/{revised_id}?owner={owner_value}",
                    method="PATCH",
                    token=info.token,
                    payload={"text": "bad owner patch"},
                )
                assert status == expected_status, owner_value
                assert problem["code"] == expected_code
                status, problem = _request(
                    notes_api + f"/{revised_id}/revise",
                    method="POST",
                    token=info.token,
                    payload={"text": "bad owner revise", "owner": owner_value},
                )
                assert status == expected_status, owner_value
                assert problem["code"] == expected_code
                status, problem = _request(
                    notes_api + f"/{revised_id}/revise?owner={owner_value}",
                    method="POST",
                    token=info.token,
                    payload={"text": "bad owner revise"},
                )
                assert status == expected_status, owner_value
                assert problem["code"] == expected_code
                status, problem = _request(
                    base + f"/{revised_id}?owner={owner_value}",
                    method="PATCH",
                    token=info.token,
                    payload={"text": "bad owner session patch"},
                )
                assert status == expected_status, owner_value
                assert problem["code"] == expected_code

            # Foreign revise hidden; shared revise with foreign owner conflicts.
            status, foreign_revise = _request(
                notes_api + f"/{revised_id}/revise",
                method="POST",
                token=info.token,
                payload={"text": "hijack", "owner": "participant:bob"},
            )
            assert status == 404
            assert foreign_revise["code"] == "note_not_found"
            status, shared_revise_conflict = _request(
                notes_api + f"/{shared_id}/revise",
                method="POST",
                token=info.token,
                payload={"text": "alice revise shared", "owner": "participant:alice"},
            )
            assert status == 409
            assert shared_revise_conflict["code"] == "note_conflict"
            status, missing_revise = _request(
                notes_api + "/missing-note/revise",
                method="POST",
                token=info.token,
                payload={"text": "x"},
            )
            assert status == 404
            assert missing_revise["code"] == "note_not_found"
            status, dup_revise = _request(
                notes_api + f"/{revised_id}/revise",
                method="POST",
                token=info.token,
                payload={
                    "text": "dup new id",
                    "owner": "participant:alice",
                    "new_id": shared_id,
                },
            )
            assert status == 409
            assert dup_revise["code"] == "note_exists"
            for payload in (
                {},
                {"text": ""},
                {"text": "x", "author": "tool"},
                {"text": "x", "unknown": 1},
            ):
                status, problem = _request(
                    notes_api + f"/{revised_id}/revise",
                    method="POST",
                    token=info.token,
                    payload=payload,
                )
                assert status == 400, payload
                assert problem["code"] == "bad_request"
        finally:
            await _unsubscribe(runtime, subscription)
    finally:
        runtime.stop()

    # Reopen preserves notes/owners and new events continue on the event bus.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        assert "sessions.notes" in reopened_info.capabilities
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}/notes"
        notes_api = reopened_info.api_url + "/api/v1/notes"
        status, listed = _request(
            base + "?owner=participant:alice&active_only=false",
            token=reopened_info.token,
        )
        assert status == 200
        ids = [item["id"] for item in listed["notes"]]
        assert ids == [shared_id, alice_id, revised_id]
        status, bob_list = _request(base + "?owner=participant:bob", token=reopened_info.token)
        assert status == 200
        assert [item["id"] for item in bob_list["notes"]] == [shared_id]
        status, old_alice = _request(
            notes_api + f"/{alice_id}?owner=participant:alice",
            token=reopened_info.token,
        )
        assert status == 200
        assert old_alice["text"] == "alice updated"
        assert old_alice["updated_at"] != old_alice["created_at"]
        subscription = await _subscribe(reopened)
        try:
            status, revised_shared = _request(
                notes_api + f"/{shared_id}/revise",
                method="POST",
                token=reopened_info.token,
                payload={
                    "text": "shared revised",
                    "author": "user",
                    "owner": "shared",
                    "new_id": "note-shared-2",
                },
            )
            assert status == 201
            assert revised_shared["supersedes"] == shared_id
            event = await _next_event(
                reopened,
                subscription,
                event_type="session.note.revised",
            )
            assert event.data["id"] == "note-shared-2"
            assert event.data["supersedes"] == shared_id
            status, active_shared = _request(
                base + "?owner=shared",
                token=reopened_info.token,
            )
            assert status == 200
            assert [item["id"] for item in active_shared["notes"]] == ["note-shared-2"]
            status, all_shared = _request(
                base + "?owner=shared&active_only=0",
                token=reopened_info.token,
            )
            assert status == 200
            assert [item["id"] for item in all_shared["notes"]] == [
                shared_id,
                "note-shared-2",
            ]
        finally:
            await _unsubscribe(reopened, subscription)
    finally:
        reopened.stop()
