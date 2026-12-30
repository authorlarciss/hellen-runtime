"""tau: parallel participant-lane invocation scheduler."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ParticipantInvocation,
    ResponderReply,
    SessionId,
    StreamChunk,
)

from hellen_runtime.invocations import InvocationStatus
from hellen_runtime.runtime import Runtime


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG"):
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
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


class BarrierProvider:
    manifest = ModelManifest(
        provider_id="invocation-barrier",
        model="invocation-barrier-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.barrier: asyncio.Barrier | None = None
        self.started_events: dict[str, asyncio.Event] = {
            "seq-1": asyncio.Event(),
            "seq-2": asyncio.Event(),
            "stop-block": asyncio.Event(),
        }
        self.release = asyncio.Event()
        self.cancelled = False
        self.seq_events: list[str] = []
        self.seq_active = 0
        self.seq_max_active = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        text = request.user_turn.text
        if text in {"barrier-a", "barrier-b"}:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.barrier is None:
                self.barrier = asyncio.Barrier(2)
            try:
                await asyncio.wait_for(self.barrier.wait(), timeout=3.0)
            finally:
                self.active -= 1
            return ResponderReply(text=f"echo: {text}")
        if text in {"seq-1", "seq-2"}:
            self.seq_events.append(text)
            self.seq_active += 1
            self.seq_max_active = max(self.seq_max_active, self.seq_active)
            self.started_events[text].set()
            try:
                await asyncio.sleep(0.12)
            finally:
                self.seq_active -= 1
            return ResponderReply(text=f"echo: {text}")
        if text == "stop-block":
            self.started_events[text].set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return ResponderReply(text="echo: stop-block")
        return ResponderReply(text=f"echo: {text}")

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text)

    def count_tokens(self, text: str) -> int | None:
        return None


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _add_participant(info: Any, sid: str, participant_id: str) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": participant_id,
            "kind": "agent",
            "display_name": participant_id.title(),
        },
    )
    assert status == 201


async def _queue(runtime: Runtime, sid: str, target: str, message: str) -> str:
    result = await runtime._call_on_loop(
        runtime.participant_invoker.invoke(
            ParticipantInvocation(
                target_participant_id=target,
                message=message,
                session_id=SessionId(sid),
            )
        )
    )
    assert result["ok"] is True, result
    return str(result["invocation_id"])


async def _wait_status(
    runtime: Runtime,
    invocation_id: str,
    status: InvocationStatus,
    *,
    timeout_s: float = 5.0,
) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        record = runtime.invocation_store.get(invocation_id)
        if record is not None and record.status is status:
            return record
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"invocation {invocation_id} did not reach {status}: "
        f"{runtime.invocation_store.get(invocation_id)}"
    )


async def test_two_participant_lanes_run_concurrently_via_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = BarrierProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        inv_a = await _queue(runtime, sid, "alice", "barrier-a")
        inv_b = await _queue(runtime, sid, "bob", "barrier-b")

        record_a = await _wait_status(runtime, inv_a, InvocationStatus.COMPLETED)
        record_b = await _wait_status(runtime, inv_b, InvocationStatus.COMPLETED)
        assert provider.max_active == 2
        assert record_a.attempts == 1
        assert record_b.attempts == 1
        assert record_a.response_text == "echo: barrier-a"
        assert record_b.response_text == "echo: barrier-b"
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
        assert runtime._inbox_tracker.active_for(sid, "bob") is None
        assert runtime._inbox_tracker.active(sid) is None
        # No duplicate scheduling/mark_running: exactly two records, attempts 1.
        records = runtime.invocation_store.list(session_id=sid)
        assert len(records) == 2
        assert all(item.status is InvocationStatus.COMPLETED for item in records)
        assert all(item.attempts == 1 for item in records)
        status, listed = _request(
            info.api_url + f"/api/v1/sessions/{sid}/invocations",
            token=info.token,
        )
        assert status == 200
        assert len(listed["invocations"]) == 2
        assert all(item["status"] == "completed" for item in listed["invocations"])
    finally:
        runtime.stop()


async def test_same_participant_runs_are_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = BarrierProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(info, sid, "alice")
        # Hold default lane while enqueuing both same-lane invocations so the
        # queue contains both before the scheduler starts either one.
        gate_run = runtime._inbox_tracker.begin(sid)
        inv_1 = await _queue(runtime, sid, "alice", "seq-1")
        inv_2 = await _queue(runtime, sid, "alice", "seq-2")
        runtime._inbox_tracker.end(sid, gate_run)

        record_1 = await _wait_status(runtime, inv_1, InvocationStatus.COMPLETED)
        record_2 = await _wait_status(runtime, inv_2, InvocationStatus.COMPLETED)
        assert provider.seq_max_active == 1
        assert provider.seq_events == ["seq-1", "seq-2"]
        assert record_1.attempts == 1
        assert record_2.attempts == 1
        assert float(record_2.started_at.timestamp()) >= float(record_1.completed_at.timestamp())
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
    finally:
        runtime.stop()


async def test_default_lane_blocks_participant_invocations_until_released(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = BarrierProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(info, sid, "alice")
        await _add_participant(info, sid, "bob")
        default_run = runtime._inbox_tracker.begin(sid)
        assert runtime._inbox_tracker.active_for(sid, None) == default_run
        inv_a = await _queue(runtime, sid, "alice", "barrier-a")
        inv_b = await _queue(runtime, sid, "bob", "barrier-b")
        await asyncio.sleep(0.25)
        # Default lane conflicts with all participant lanes: nothing starts.
        assert runtime.invocation_store.get(inv_a).status is InvocationStatus.QUEUED  # type: ignore[union-attr]
        assert runtime.invocation_store.get(inv_b).status is InvocationStatus.QUEUED  # type: ignore[union-attr]
        assert provider.max_active == 0

        runtime._inbox_tracker.end(sid, default_run)
        record_a = await _wait_status(runtime, inv_a, InvocationStatus.COMPLETED)
        record_b = await _wait_status(runtime, inv_b, InvocationStatus.COMPLETED)
        assert record_a.attempts == 1
        assert record_b.attempts == 1
        assert provider.max_active == 2
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
        assert runtime._inbox_tracker.active_for(sid, "bob") is None
    finally:
        runtime.stop()


async def test_stop_cancels_and_awaits_active_invocation_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = BarrierProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    sid = ""
    invocation_id = ""
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(info, sid, "alice")
        invocation_id = await _queue(runtime, sid, "alice", "stop-block")
        await asyncio.wait_for(
            runtime._call_on_loop(provider.started_events["stop-block"].wait()),
            timeout=3.0,
        )
        assert runtime._inbox_tracker.active_for(sid, "alice") is not None
        record = runtime.invocation_store.get(invocation_id)
        assert record is not None and record.status is InvocationStatus.RUNNING

        started = time.monotonic()
        await asyncio.to_thread(runtime.stop)
        elapsed = time.monotonic() - started
        assert elapsed < 5.0
        assert provider.cancelled is True
        cancelled_record = runtime.invocation_store.get(invocation_id)
        assert cancelled_record is not None
        assert cancelled_record.status is InvocationStatus.FAILED
        assert cancelled_record.error_code == "invocation_cancelled"
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
        assert runtime._inbox_tracker.active(sid) is None
        assert len(runtime._participant_invoker._tasks) == 0
    finally:
        if sid and runtime._worker is not None:
            runtime.stop()
