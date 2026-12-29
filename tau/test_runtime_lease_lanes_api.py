"""tau: participant lease lanes through Runtime methods and HTTP lease API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.lease import LeaseLostError, SessionBusyError
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    ClientToken,
)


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


async def test_lease_lanes_http_parallel_status_heartbeat_release_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "sessions-reader"
    writer = "sessions-writer"
    both = "sessions-both"
    restricted_other = "sessions-other"
    restricted_legacy = "sessions-legacy"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken("sr", "user:sr", frozenset({SCOPE_SESSIONS_READ})),
            writer: ClientToken("sw", "user:sw", frozenset({SCOPE_SESSIONS_WRITE})),
            both: ClientToken(
                "sb",
                "user:sb",
                frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
            ),
            restricted_other: ClientToken(
                "so",
                "user:so",
                frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
                archive_ids=frozenset({"arc-other"}),
            ),
            restricted_legacy: ClientToken(
                "sl",
                "user:sl",
                frozenset({SCOPE_SESSIONS_READ, SCOPE_SESSIONS_WRITE}),
                archive_ids=frozenset({"legacy"}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url
        status, created = _request(
            base + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        sid = str(created["id"])
        lease_url = base + f"/api/v1/sessions/{sid}/lease"
        heartbeat_url = lease_url + "/heartbeat"

        # Default session-level lane behavior unchanged, response includes participant_id.
        status, acquired_default = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={"owner_id": "client-default", "owner": "client"},
        )
        assert status == 201
        assert acquired_default["participant_id"] is None
        default_lease = acquired_default["lease"]
        assert default_lease["participant_id"] is None
        default_lease_id = default_lease["lease_id"]
        # Default conflicts with participant lane.
        status, busy_lane = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={
                "owner_id": "client-a",
                "participant_id": "alice",
            },
        )
        assert status == 409
        assert busy_lane["code"] == "session_busy"
        status, busy_same = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={"owner_id": "client-d2"},
        )
        assert status == 409
        assert busy_same["code"] == "session_busy"
        status, status_default = _request(
            lease_url,
            token=reader,
        )
        assert status == 200
        assert status_default["participant_id"] is None
        assert status_default["lease"]["participant_id"] is None
        assert status_default["lease"]["lease_id"] == default_lease_id
        status, status_alice = _request(
            lease_url + "?participant_id=alice",
            token=reader,
        )
        assert status == 200
        assert status_alice["participant_id"] == "alice"
        assert status_alice["lease"] is None
        # Wrong lane cannot heartbeat/release default lease.
        status, lost = _request(
            heartbeat_url,
            method="POST",
            token=writer,
            payload={
                "lease_id": default_lease_id,
                "participant_id": "alice",
            },
        )
        assert status == 409
        assert lost["code"] == "lease_lost"
        status, lost_release = _request(
            lease_url + f"?lease_id={default_lease_id}&participant_id=alice",
            method="DELETE",
            token=writer,
        )
        assert status == 409
        assert lost_release["code"] == "lease_lost"
        status, hb_default = _request(
            heartbeat_url,
            method="POST",
            token=writer,
            payload={"lease_id": default_lease_id},
        )
        assert status == 200
        assert hb_default["participant_id"] is None
        assert hb_default["lease"]["participant_id"] is None
        status, released_default = _request(
            lease_url + f"?lease_id={default_lease_id}",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert released_default["released"] is True
        assert released_default["participant_id"] is None
        assert released_default["lease_id"] == default_lease_id

        # Parallel lanes coexist via HTTP; body and query participant_id both work.
        status, acquired_alice = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={
                "owner_id": "client-a",
                "participant_id": "alice",
            },
        )
        assert status == 201
        alice_lease = acquired_alice["lease"]
        assert acquired_alice["participant_id"] == "alice"
        assert alice_lease["participant_id"] == "alice"
        alice_id = alice_lease["lease_id"]
        status, acquired_bob = _request(
            lease_url + "?participant_id=bob",
            method="POST",
            token=writer,
            payload={"owner_id": "client-b"},
        )
        assert status == 201
        bob_lease = acquired_bob["lease"]
        assert acquired_bob["participant_id"] == "bob"
        assert bob_lease["participant_id"] == "bob"
        bob_id = bob_lease["lease_id"]
        status, acquired_charlie = _request(
            lease_url + "?participant_id=charlie",
            method="POST",
            token=writer,
            payload={"owner_id": "client-c", "participant_id": "charlie"},
        )
        assert status == 201
        charlie_id = acquired_charlie["lease"]["lease_id"]
        assert acquired_charlie["participant_id"] == "charlie"
        assert bob_id != alice_id != charlie_id != bob_id
        # Default conflicts with active lanes; same lane busy; other lanes coexist.
        status, default_busy = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={"owner_id": "client-default"},
        )
        assert status == 409
        assert default_busy["code"] == "session_busy"
        status, alice_busy = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={"owner_id": "client-a2", "participant_id": "alice"},
        )
        assert status == 409
        assert alice_busy["code"] == "session_busy"

        # Status default vs each participant lane; session detail can target lane too.
        status, default_status = _request(lease_url, token=reader)
        assert status == 200
        assert default_status["lease"] is None
        assert default_status["participant_id"] is None
        for participant, lease_id in (
            ("alice", alice_id),
            ("bob", bob_id),
            ("charlie", charlie_id),
        ):
            status, lane_status = _request(
                lease_url + f"?participant_id={participant}",
                token=reader,
            )
            assert status == 200
            assert lane_status["participant_id"] == participant
            assert lane_status["lease"]["lease_id"] == lease_id
            assert lane_status["lease"]["participant_id"] == participant
            status, detail = _request(
                base + f"/api/v1/sessions/{sid}?participant_id={participant}",
                token=reader,
            )
            assert status == 200
            assert detail["lease"]["lease_id"] == lease_id
            assert detail["lease"]["participant_id"] == participant
        status, unknown_status = _request(
            lease_url + "?participant_id=nobody",
            token=reader,
        )
        assert status == 200
        assert unknown_status["lease"] is None
        assert unknown_status["participant_id"] == "nobody"

        # Heartbeat/release isolation per lane.
        status, wrong_hb = _request(
            heartbeat_url,
            method="POST",
            token=writer,
            payload={"lease_id": alice_id, "participant_id": "bob"},
        )
        assert status == 409
        assert wrong_hb["code"] == "lease_lost"
        status, hb_alice = _request(
            heartbeat_url,
            method="POST",
            token=writer,
            payload={"lease_id": alice_id, "participant_id": "alice"},
        )
        assert status == 200
        assert hb_alice["participant_id"] == "alice"
        assert hb_alice["lease"]["participant_id"] == "alice"
        status, hb_bob_query = _request(
            heartbeat_url + "?participant_id=bob",
            method="POST",
            token=writer,
            payload={"lease_id": bob_id},
        )
        assert status == 200
        assert hb_bob_query["participant_id"] == "bob"
        status, wrong_release = _request(
            lease_url + f"?lease_id={alice_id}&participant_id=bob",
            method="DELETE",
            token=writer,
        )
        assert status == 409
        assert wrong_release["code"] == "lease_lost"
        status, alice_still = _request(
            lease_url + "?participant_id=alice",
            token=reader,
        )
        assert status == 200
        assert alice_still["lease"]["lease_id"] == alice_id
        status, released_bob = _request(
            lease_url + f"?lease_id={bob_id}&participant_id=bob",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert released_bob["released"] is True
        assert released_bob["participant_id"] == "bob"
        status, status_bob = _request(
            lease_url + "?participant_id=bob",
            token=reader,
        )
        assert status == 200
        assert status_bob["lease"] is None
        status, released_alice = _request(
            lease_url + f"?lease_id={alice_id}&participant_id=alice",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert released_alice["participant_id"] == "alice"
        status, released_charlie = _request(
            lease_url + f"?lease_id={charlie_id}&participant_id=charlie",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert released_charlie["participant_id"] == "charlie"

        # Invalid participant_id values / conflicts -> 400.
        for payload in (
            {"owner_id": "c", "participant_id": ""},
            {"owner_id": "c", "participant_id": " alice"},
            {"owner_id": "c", "participant_id": "al ice"},
            {"owner_id": "c", "participant_id": 123},
        ):
            status, problem = _request(
                lease_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        for query_string, payload in (
            ("?participant_id=", {"owner_id": "c"}),
            ("?participant_id=%20alice", {"owner_id": "c"}),
            ("?participant_id=bob", {"owner_id": "c", "participant_id": "alice"}),
        ):
            status, problem = _request(
                lease_url + query_string,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, query_string
            assert problem["code"] == "bad_request"
        for url in (
            lease_url + "?participant_id=%20alice",
            lease_url + "?participant_id=alice&participant_id=bob",
        ):
            status, problem = _request(url, token=reader)
            assert status == 400
            assert problem["code"] == "bad_request"
        status, invalid_hb = _request(
            heartbeat_url,
            method="POST",
            token=writer,
            payload={"lease_id": "missing", "participant_id": "bad id"},
        )
        assert status == 400
        assert invalid_hb["code"] == "bad_request"
        status, invalid_release = _request(
            lease_url + "?lease_id=missing&participant_id=%20alice",
            method="DELETE",
            token=writer,
        )
        assert status == 400
        assert invalid_release["code"] == "bad_request"
        # Missing lease_id and invalid owner/ttl preserve old 400 behavior.
        status, no_lease_id = _request(lease_url, method="DELETE", token=writer)
        assert status == 400
        assert no_lease_id["code"] == "bad_request"
        status, missing_owner = _request(
            lease_url,
            method="POST",
            token=writer,
            payload={"participant_id": "alice"},
        )
        assert status == 400
        assert missing_owner["code"] == "bad_request"

        # Scope preserved: read vs write; allowlist preserved.
        status, forbidden_get = _request(lease_url, token=writer)
        assert status == 403
        assert forbidden_get["code"] == "forbidden"
        scope_cases: tuple[tuple[str, dict[str, Any] | None], ...] = (
            ("POST", {"owner_id": "x"}),
            ("DELETE", None),
        )
        for method, case_payload in scope_cases:
            status, forbidden_write = _request(
                lease_url + ("?lease_id=x" if method == "DELETE" else ""),
                method=method,
                token=reader,
                payload=case_payload,
            )
            assert status == 403
            assert forbidden_write["code"] == "forbidden"
        allowlist_cases: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
            ("GET", lease_url, None),
            ("POST", lease_url, {"owner_id": "x", "participant_id": "a"}),
            ("POST", heartbeat_url, {"lease_id": "x"}),
            ("DELETE", lease_url + "?lease_id=x", None),
        )
        for method, url, case_payload in allowlist_cases:
            status, forbidden_acl = _request(
                url,
                method=method,
                token=restricted_other,
                payload=case_payload,
            )
            assert status == 403, (method, url)
            assert forbidden_acl["code"] == "forbidden"
        status, allowed_legacy = _request(
            lease_url,
            method="POST",
            token=restricted_legacy,
            payload={"owner_id": "legacy-owner", "participant_id": "legacy-lane"},
        )
        assert status == 201
        assert allowed_legacy["participant_id"] == "legacy-lane"
        status, legacy_release = _request(
            lease_url
            + f"?lease_id={allowed_legacy['lease']['lease_id']}"
            + "&participant_id=legacy-lane",
            method="DELETE",
            token=restricted_legacy,
        )
        assert status == 200
        assert legacy_release["released"] is True

        # Direct Runtime lease methods accept participant_id lanes.
        direct_a = await runtime.acquire_session_lease(
            "s-direct",
            "a",
            owner="client",
            participant_id="p1",
        )
        direct_b = await runtime.acquire_session_lease(
            "s-direct",
            "b",
            owner="client",
            participant_id="p2",
        )
        assert direct_a.participant_id == "p1"
        assert direct_b.participant_id == "p2"
        assert await runtime.session_lease("s-direct") is None
        assert await runtime.session_lease("s-direct", participant_id="p1") == direct_a
        assert await runtime.session_lease("s-direct", participant_id="p2") == direct_b
        with pytest.raises(LeaseLostError):
            await runtime.heartbeat_session_lease(
                "s-direct",
                direct_a.lease_id,
                participant_id="p2",
            )
        with pytest.raises(LeaseLostError):
            await runtime.release_session_lease(
                "s-direct",
                direct_a.lease_id,
                participant_id="p2",
            )
        assert await runtime.heartbeat_session_lease(
            "s-direct",
            direct_a.lease_id,
            participant_id="p1",
        )
        assert await runtime.release_session_lease(
            "s-direct",
            direct_b.lease_id,
            participant_id="p2",
        )
        assert await runtime.session_lease("s-direct", participant_id="p1") is not None
        assert await runtime.session_lease("s-direct", participant_id="p2") is None
        assert await runtime.release_session_lease(
            "s-direct",
            direct_a.lease_id,
            participant_id="p1",
        )
        # Default direct behavior unchanged.
        default_direct = await runtime.acquire_session_lease("s-default", "d")
        assert default_direct.participant_id is None
        with pytest.raises(SessionBusyError):
            await runtime.acquire_session_lease(
                "s-default",
                "lane",
                participant_id="p1",
            )
        assert await runtime.release_session_lease(
            "s-default",
            default_direct.lease_id,
        )
    finally:
        runtime.stop()
