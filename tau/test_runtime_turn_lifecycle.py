"""tau: ADR-0011 Turn lifecycle fields in runtime API/ChatResult/SSE."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ChatResult,
    FinishReason,
    SessionId,
    StreamEvent,
    StreamKind,
    Turn,
    TurnAuthor,
    TurnId,
    TurnStatus,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.sessions import _chat_result_payload, stream_event_payload


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG"):
        monkeypatch.delenv(name, raising=False)


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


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


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


def _assert_turn_lifecycle(
    turn: dict[str, Any],
    *,
    status: str,
    finish_reason: str | None,
    error_code: str | None,
) -> None:
    assert turn["status"] == status
    assert turn["finish_reason"] == finish_reason
    assert turn["error_code"] == error_code
    json.dumps(turn)


async def test_turn_lifecycle_fields_history_line_chatresult_sse_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    sid = ""
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        # Live legacy turns default to complete/None/None everywhere.
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello lifecycle"},
        )
        assert status == 200
        _assert_turn_lifecycle(
            _dict(sent["user_turn"]),
            status="complete",
            finish_reason=None,
            error_code=None,
        )
        _assert_turn_lifecycle(
            _dict(sent["agent_turn"]),
            status="complete",
            finish_reason=None,
            error_code=None,
        )
        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        assert len(history["turns"]) == 2
        for turn in history["turns"]:
            _assert_turn_lifecycle(
                _dict(turn),
                status="complete",
                finish_reason=None,
                error_code=None,
            )
        status, line = _request(base + "/line", token=info.token)
        assert status == 200
        assert len(line["turns"]) == 2
        for turn in line["turns"]:
            _assert_turn_lifecycle(
                _dict(turn),
                status="complete",
                finish_reason=None,
                error_code=None,
            )

        now = datetime.now(UTC)
        legacy_user = Turn(
            id=TurnId("t-legacy-user"),
            session_id=SessionId(sid),
            author=TurnAuthor.USER,
            text="legacy",
            created_at=now,
        )
        partial = Turn(
            id=TurnId("t-partial"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="partial reply",
            created_at=now,
            parent_id=legacy_user.id,
            frame_id="frame-partial",
            status=TurnStatus.PARTIAL,
            finish_reason=FinishReason.MAX_OUTPUT,
            error_code=None,
        )
        interrupted = Turn(
            id=TurnId("t-interrupted"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="interrupted reply",
            created_at=now,
            parent_id=partial.id,
            frame_id="frame-interrupted",
            status=TurnStatus.INTERRUPTED,
            finish_reason=FinishReason.INTERRUPTED,
            error_code="interrupted",
        )
        failed = Turn(
            id=TurnId("t-failed"),
            session_id=SessionId(sid),
            author=TurnAuthor.AGENT,
            text="failed reply",
            created_at=now,
            parent_id=interrupted.id,
            frame_id="frame-failed",
            status=TurnStatus.FAILED,
            finish_reason=FinishReason.ERROR,
            error_code="provider_error",
        )
        turns = [legacy_user, partial, interrupted, failed]
        assert runtime._archive_engine is not None
        store = ArchiveSessionStore(runtime._archive_engine)
        for turn in turns:
            await runtime._call_on_loop(store.append_turn(turn))

        expected = {
            "t-legacy-user": ("complete", None, None),
            "t-partial": ("partial", "max_output", None),
            "t-interrupted": ("interrupted", "interrupted", "interrupted"),
            "t-failed": ("failed", "error", "provider_error"),
        }
        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        by_id = {turn["id"]: _dict(turn) for turn in history["turns"]}
        for turn_id, (turn_status, finish, error_code) in expected.items():
            assert turn_id in by_id
            _assert_turn_lifecycle(
                by_id[turn_id],
                status=turn_status,
                finish_reason=finish,
                error_code=error_code,
            )

        status, tip = _request(
            base + "/line",
            method="POST",
            token=info.token,
            payload={"tip": "t-failed"},
        )
        assert status == 200
        assert tip["tip"] == "t-failed"
        status, line = _request(base + "/line", token=info.token)
        assert status == 200
        line_by_id = {turn["id"]: _dict(turn) for turn in line["turns"]}
        for turn_id, (turn_status, finish, error_code) in expected.items():
            assert turn_id in line_by_id
            _assert_turn_lifecycle(
                line_by_id[turn_id],
                status=turn_status,
                finish_reason=finish,
                error_code=error_code,
            )

        # ChatResult serializer carries lifecycle fields for both turns.
        result_payload = _dict(
            _chat_result_payload(
                ChatResult(
                    user_turn=failed,
                    agent_turn=interrupted,
                    frame_id="frame-lifecycle",
                )
            )
        )
        _assert_turn_lifecycle(
            _dict(result_payload["user_turn"]),
            status="failed",
            finish_reason="error",
            error_code="provider_error",
        )
        _assert_turn_lifecycle(
            _dict(result_payload["agent_turn"]),
            status="interrupted",
            finish_reason="interrupted",
            error_code="interrupted",
        )

        # SSE message.start/message.done carry the same lifecycle fields.
        start_payload = _dict(
            stream_event_payload(
                sid,
                StreamEvent(kind=StreamKind.USER, turn=legacy_user),
            )
        )
        assert start_payload["type"] == "message.start"
        _assert_turn_lifecycle(
            _dict(start_payload["turn"]),
            status="complete",
            finish_reason=None,
            error_code=None,
        )
        for turn, turn_status, finish, error_code in (
            (partial, "partial", "max_output", None),
            (interrupted, "interrupted", "interrupted", "interrupted"),
            (failed, "failed", "error", "provider_error"),
        ):
            done_payload = _dict(
                stream_event_payload(
                    sid,
                    StreamEvent(
                        kind=StreamKind.DONE,
                        turn=turn,
                        frame_id=f"frame-{turn.id}",
                        stop_reason="complete",
                    ),
                )
            )
            assert done_payload["type"] == "message.done"
            _assert_turn_lifecycle(
                _dict(done_payload["turn"]),
                status=turn_status,
                finish_reason=finish,
                error_code=error_code,
            )
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + f"/api/v1/sessions/{sid}"
        status, history = _request(base + "/history", token=reopened_info.token)
        assert status == 200
        persisted = {turn["id"]: _dict(turn) for turn in history["turns"]}
        for turn_id, (turn_status, finish, error_code) in expected.items():
            _assert_turn_lifecycle(
                persisted[turn_id],
                status=turn_status,
                finish_reason=finish,
                error_code=error_code,
            )
        status, line = _request(base + "/line", token=reopened_info.token)
        assert status == 200
        line_persisted = {turn["id"]: _dict(turn) for turn in line["turns"]}
        for turn_id, (turn_status, finish, error_code) in expected.items():
            _assert_turn_lifecycle(
                line_persisted[turn_id],
                status=turn_status,
                finish_reason=finish,
                error_code=error_code,
            )
    finally:
        reopened.stop()
