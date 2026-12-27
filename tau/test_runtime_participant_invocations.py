"""tau: ADR-0011 runtime ParticipantInvoker, durable queue and scheduler."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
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
    RoleSpec,
    SessionId,
    StreamChunk,
    ToolCall,
)

from hellen_runtime.invocations import InvocationRecord, InvocationStatus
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


class RecordingProvider:
    manifest = ModelManifest(
        provider_id="invocation-recording",
        model="invocation-recording-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> Any:
        self.requests.append(request)
        yield StreamChunk(text=f"echo: {request.user_turn.text}")

    def count_tokens(self, text: str) -> int | None:
        return None


class ScriptedInvokeProvider(RecordingProvider):
    manifest = ModelManifest(
        provider_id="invocation-scripted",
        model="invocation-scripted-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if request.tool_results:
            return ResponderReply(text=f"done: {request.user_turn.text}")
        if request.user_turn.text == "delegate":
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-delegate",
                        name="agent.invoke",
                        arguments={"participant_id": "bob", "message": "work"},
                    ),
                ),
            )
        if request.user_turn.text == "work":
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-loop",
                        name="agent.invoke",
                        arguments={"participant_id": "alice", "message": "back"},
                    ),
                ),
            )
        return ResponderReply(text=f"done: {request.user_turn.text}")


class ScriptedChainProvider(RecordingProvider):
    manifest = ModelManifest(
        provider_id="invocation-chain",
        model="invocation-chain-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if request.tool_results:
            return ResponderReply(text=f"done: {request.user_turn.text}")
        if request.user_turn.text == "step-one":
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-bob",
                        name="agent.invoke",
                        arguments={"participant_id": "bob", "message": "step-two"},
                    ),
                ),
            )
        if request.user_turn.text == "step-two":
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-carol",
                        name="agent.invoke",
                        arguments={"participant_id": "carol", "message": "step-three"},
                    ),
                ),
            )
        return ResponderReply(text=f"done: {request.user_turn.text}")


async def _create_session(
    info: Any,
    tmp_path: Path,
    *,
    role: str = "role-assistant",
) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": role, "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def _ensure_invoker_role(runtime: Runtime) -> None:
    assert runtime._agent is not None
    await runtime._agent.put_role(
        RoleSpec(
            id="role-invoker",
            model="echo",
            tools=("agent.invoke",),
            max_depth=0,
            persona="invoker",
            cwd="",
            role_version="1",
        )
    )


async def _add_participant(
    info: Any,
    sid: str,
    payload: dict[str, Any],
) -> None:
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload=payload,
    )
    assert status == 201


async def _wait_invocation(
    info: Any,
    sid: str,
    invocation_id: str,
    *,
    status: str = "completed",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    base = info.api_url + f"/api/v1/sessions/{sid}"
    deadline = asyncio.get_running_loop().time() + timeout_s
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        status_code, last = _request(
            base + "/invocations/" + invocation_id,
            token=info.token,
        )
        assert status_code in {200, 404}
        if status_code == 200 and last.get("status") == status:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"invocation did not reach {status}: {last}")


async def test_direct_invoker_validation_queue_scheduler_events_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=RecordingProvider())
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    sid = ""
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        await _add_participant(
            info, sid, {"participant_id": "bob", "kind": "agent", "display_name": "Bob"}
        )
        await _add_participant(
            info, sid, {"participant_id": "human", "kind": "user", "display_name": "Human"}
        )

        invocation = ParticipantInvocation(
            target_participant_id="bob",
            message="hello bob",
            from_participant_id="alice",
            session_id=SessionId(sid),
            call_id="call-1",
            metadata={"origin": "test", "nested": {"n": 1}},
        )
        queued = await runtime._call_on_loop(runtime.participant_invoker.invoke(invocation))
        assert queued["ok"] is True
        assert queued["queued"] is True
        assert queued["status"] == "queued"
        invocation_id = str(queued["invocation_id"])
        assert invocation_id.startswith("inv-")
        assert queued["from_participant_id"] == "alice"
        assert queued["target_participant_id"] == "bob"
        assert queued["hop"] == 1
        assert queued["chain"] == ["alice", "bob"]
        assert queued["metadata"] == {"origin": "test", "nested": {"n": 1}}

        completed = await _wait_invocation(info, sid, invocation_id)
        assert completed["status"] == "completed"
        assert completed["from_participant_id"] == "alice"
        assert completed["target_participant_id"] == "bob"
        assert completed["hop"] == 1
        assert completed["response_text"] == "echo: hello bob"
        assert completed["user_turn_id"]
        assert completed["agent_turn_id"]
        assert completed["exchange_id"]
        assert completed["metadata"] == {"origin": "test", "nested": {"n": 1}}

        status, listed = _request(base + "/invocations", token=info.token)
        assert status == 200
        assert [item["invocation_id"] for item in listed["invocations"]] == [invocation_id]
        status, alias = _request(base + "/participants/invocations", token=info.token)
        assert status == 200
        assert [item["invocation_id"] for item in alias["invocations"]] == [invocation_id]
        status, global_list = _request(
            info.api_url + f"/api/v1/invocations?session_id={sid}",
            token=info.token,
        )
        assert status == 200
        assert [item["invocation_id"] for item in global_list["invocations"]] == [invocation_id]

        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        turns = history["turns"]
        assert [turn["text"] for turn in turns] == ["hello bob", "echo: hello bob"]
        assert turns[0]["author"] == "user"
        assert turns[0]["target_participant_id"] == "bob"
        assert turns[0]["owner"] == "shared"
        assert turns[1]["author"] == "agent"
        assert turns[1]["sender_participant_id"] == "bob"
        assert turns[1]["owner"] == "shared"
        assert turns[1]["target_participant_id"] == "user"

        event_types: list[str] = []
        event_payloads: dict[str, dict[str, Any]] = {}
        for _ in range(16):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is None:
                continue
            event_types.append(event.type)
            event_payloads[event.type] = dict(event.data)
            if event.type == "session.participant.invocation.completed":
                break
        assert "session.participant.invocation.queued" in event_types
        assert "session.participant.invocation.started" in event_types
        assert "session.participant.invocation.completed" in event_types
        completed_event = event_payloads["session.participant.invocation.completed"]
        assert completed_event["invocation_id"] == invocation_id
        assert completed_event["from_participant_id"] == "alice"
        assert completed_event["target_participant_id"] == "bob"
        assert completed_event["hop"] == 1

        # Validation errors return rejected mappings and do not enqueue.
        cases: list[tuple[ParticipantInvocation, str]] = [
            (
                ParticipantInvocation(
                    target_participant_id="missing",
                    message="x",
                    session_id=SessionId(sid),
                ),
                "participant_not_found",
            ),
            (
                ParticipantInvocation(
                    target_participant_id="human",
                    message="x",
                    session_id=SessionId(sid),
                ),
                "participant_not_agent",
            ),
            (
                ParticipantInvocation(
                    target_participant_id="alice",
                    message="x",
                    from_participant_id="alice",
                    session_id=SessionId(sid),
                ),
                "invocation_loop",
            ),
            (
                ParticipantInvocation(
                    target_participant_id="alice",
                    message="x",
                    from_participant_id="missing-from",
                    session_id=SessionId(sid),
                ),
                "from_participant_not_found",
            ),
            (
                ParticipantInvocation(
                    target_participant_id="alice",
                    message="x",
                    from_participant_id="human",
                    session_id=SessionId(sid),
                ),
                "from_participant_not_agent",
            ),
            (
                ParticipantInvocation(
                    target_participant_id="alice",
                    message="x",
                    session_id=SessionId("no-such-session"),
                ),
                "session_not_found",
            ),
        ]
        for invalid, expected_code in cases:
            result = await runtime._call_on_loop(runtime.participant_invoker.invoke(invalid))
            assert result["ok"] is False
            assert result["queued"] is False
            assert result["status"] == "rejected"
            assert result["error_code"] == expected_code

        status, _ = _request(
            base + "/participants/bob",
            method="PATCH",
            token=info.token,
            payload={"status": "disabled"},
        )
        assert status == 200
        rejected_disabled = await runtime._call_on_loop(
            runtime.participant_invoker.invoke(
                ParticipantInvocation(
                    target_participant_id="bob",
                    message="x",
                    from_participant_id="alice",
                    session_id=SessionId(sid),
                )
            )
        )
        assert rejected_disabled["error_code"] == "participant_disabled"
        status, _ = _request(
            base + "/participants/bob",
            method="PATCH",
            token=info.token,
            payload={"status": "active"},
        )
        assert status == 200
    finally:
        await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
        runtime.stop()

    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        status, listed = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/invocations",
            token=reopened_info.token,
        )
        assert status == 200
        assert len(listed["invocations"]) == 1
        restored = listed["invocations"][0]
        assert restored["invocation_id"] == invocation_id
        assert restored["status"] == "completed"
        assert restored["from_participant_id"] == "alice"
        assert restored["target_participant_id"] == "bob"
        assert restored["hop"] == 1
        assert restored["metadata"] == {"origin": "test", "nested": {"n": 1}}
        assert restored["response_text"] == "echo: hello bob"
    finally:
        reopened.stop()


async def test_crash_recovery_requeues_running_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=RecordingProvider())
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        await _add_participant(
            info, sid, {"participant_id": "bob", "kind": "agent", "display_name": "Bob"}
        )
        assert runtime._agent is not None
        await runtime._agent.put_role(
            RoleSpec(
                id="role-invoker",
                model="echo",
                tools=("agent.invoke",),
                max_depth=0,
                persona="invoker",
                cwd="",
                role_version="1",
            )
        )
        # Enqueue completed invocation, then simulate a crash with a running item.
        queued = await runtime._call_on_loop(
            runtime.participant_invoker.invoke(
                ParticipantInvocation(
                    target_participant_id="bob",
                    message="persist me",
                    from_participant_id="alice",
                    session_id=SessionId(sid),
                )
            )
        )
        completed = await _wait_invocation(info, sid, str(queued["invocation_id"]))
        assert completed["status"] == "completed"
    finally:
        runtime.stop()

    now = datetime.now(UTC)
    crash_id = "inv-crash-running"
    runtime.invocation_store.enqueue(
        InvocationRecord(
            invocation_id=crash_id,
            session_id=sid,
            target_participant_id="bob",
            from_participant_id="alice",
            message="recover after crash",
            hop=1,
            chain=("alice", "bob"),
            root_invocation_id=crash_id,
            metadata={"crash": True},
            created_at=now,
            updated_at=now,
        )
    )
    running = runtime.invocation_store.mark_running(crash_id)
    assert running is not None and running.status is InvocationStatus.RUNNING

    reopened = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_info = await reopened.start()
    try:
        recovered = await _wait_invocation(reopened_info, sid, crash_id)
        assert recovered["status"] == "completed"
        assert recovered["message"] == "recover after crash"
        assert recovered["metadata"] == {"crash": True}
        assert recovered["from_participant_id"] == "alice"
        assert recovered["target_participant_id"] == "bob"
        assert recovered["hop"] == 1
    finally:
        reopened.stop()


async def test_real_tool_invoke_no_deadlock_and_loop_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = ScriptedInvokeProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    try:
        await _ensure_invoker_role(runtime)
        sid = await _create_session(info, tmp_path, role="role-invoker")
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info,
            sid,
            {
                "participant_id": "alice",
                "kind": "agent",
                "display_name": "Alice",
                "role_id": "role-invoker",
            },
        )
        await _add_participant(
            info,
            sid,
            {"participant_id": "bob", "kind": "agent", "display_name": "Bob"},
        )
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "delegate", "participant_id": "alice"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "done: delegate"
        assert sent["agent_turn"]["sender_participant_id"] == "alice"

        deadline = asyncio.get_running_loop().time() + 5
        listed: list[dict[str, Any]] = []
        while asyncio.get_running_loop().time() < deadline:
            status, payload = _request(base + "/invocations", token=info.token)
            assert status == 200
            listed = list(payload["invocations"])
            if listed and all(item["status"] == "completed" for item in listed):
                break
            await asyncio.sleep(0.05)
        assert len(listed) == 1
        assert listed[0]["status"] == "completed"
        assert listed[0]["from_participant_id"] == "alice"
        assert listed[0]["target_participant_id"] == "bob"
        assert listed[0]["hop"] == 1
        assert listed[0]["parent_invocation_id"] is None

        # Current run finished before target run started; loop invocation rejected.
        texts = [(req.user_turn.text, bool(req.tool_results)) for req in provider.requests]
        assert texts == [
            ("delegate", False),
            ("delegate", True),
            ("work", False),
            ("work", True),
        ]
        loop_request = provider.requests[-1]
        tool_results = loop_request.tool_results
        assert tool_results
        assert any(
            getattr(result, "error_code", None) == "invocation_loop" for result in tool_results
        )
        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        assert [turn["text"] for turn in history["turns"]] == [
            "delegate",
            "done: delegate",
            "work",
            "done: work",
        ]
        assert history["turns"][-1]["sender_participant_id"] == "bob"
        assert history["turns"][-1]["owner"] == "shared"
        event_types: list[str] = []
        for _ in range(16):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is None:
                continue
            event_types.append(event.type)
            if event.type == "session.participant.invocation.completed":
                break
        assert "session.participant.invocation.queued" in event_types
        assert "session.participant.invocation.started" in event_types
        assert "session.participant.invocation.completed" in event_types
    finally:
        await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
        runtime.stop()


async def test_max_hops_chain_rejection_and_legacy_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = ScriptedChainProvider()
    runtime = Runtime(
        tmp_path / "data",
        model_provider=provider,
        max_agent_depth=1,
    )
    info = await runtime.start()
    try:
        await _ensure_invoker_role(runtime)
        sid = await _create_session(info, tmp_path, role="role-invoker")
        base = info.api_url + f"/api/v1/sessions/{sid}"
        for pid in ("alice", "bob", "carol"):
            await _add_participant(
                info,
                sid,
                {
                    "participant_id": pid,
                    "kind": "agent",
                    "display_name": pid.title(),
                    "role_id": "role-invoker",
                },
            )
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "step-one", "participant_id": "alice"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "done: step-one"
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            status, payload = _request(base + "/invocations", token=info.token)
            assert status == 200
            if payload["invocations"] and payload["invocations"][0]["status"] == "completed":
                break
            await asyncio.sleep(0.05)
        assert len(payload["invocations"]) == 1
        assert payload["invocations"][0]["target_participant_id"] == "bob"
        bob_result_requests = [
            req
            for req in provider.requests
            if req.user_turn.text == "step-two" and req.tool_results
        ]
        assert bob_result_requests
        assert any(
            getattr(result, "error_code", None) == "invocation_max_hops"
            for result in bob_result_requests[-1].tool_results
        )
        assert not any(req.user_turn.text == "step-three" for req in provider.requests)

        # Legacy default send path remains unchanged with invoker configured.
        status, legacy_sid = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        legacy_base = info.api_url + f"/api/v1/sessions/{legacy_sid['id']}"
        status, legacy_sent = _request(
            legacy_base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "legacy"},
        )
        assert status == 200
        assert legacy_sent["agent_turn"]["sender_participant_id"] == "agent"
        assert legacy_sent["agent_turn"]["exchange_id"] is None
        assert legacy_sent["agent_turn"]["owner"] == "shared"
        status, empty = _request(legacy_base + "/invocations", token=info.token)
        assert status == 200
        assert empty["invocations"] == []
    finally:
        runtime.stop()


async def test_crash_after_send_recover_no_duplicate_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=RecordingProvider())
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        await _add_participant(
            info, sid, {"participant_id": "bob", "kind": "agent", "display_name": "Bob"}
        )
        assert runtime._agent is not None
        preexisting = await runtime._call_on_loop(
            runtime._agent.send(
                SessionId(sid),
                "already sent",
                participant_id="bob",
                exchange_id="inv-crash-after-send",
            )
        )
        pre_user_id = str(preexisting.user_turn.id)
        pre_agent_id = str(preexisting.agent_turn.id)
        pre_text = preexisting.agent_turn.text
        assert preexisting.agent_turn.exchange_id == "inv-crash-after-send"
    finally:
        runtime.stop()

    now = datetime.now(UTC)
    crash_id = "inv-crash-after-send"
    runtime.invocation_store.enqueue(
        InvocationRecord(
            invocation_id=crash_id,
            session_id=sid,
            target_participant_id="bob",
            from_participant_id="alice",
            message="already sent",
            exchange_id=crash_id,
            hop=1,
            chain=("alice", "bob"),
            root_invocation_id=crash_id,
            metadata={"phase": "after-send"},
            created_at=now,
            updated_at=now,
        )
    )
    running = runtime.invocation_store.mark_running(crash_id)
    assert running is not None and running.status is InvocationStatus.RUNNING
    assert running.exchange_id == crash_id

    recovered = Runtime(data_dir, model_provider=RecordingProvider())
    recovered_info = await recovered.start()
    try:
        completed = await _wait_invocation(recovered_info, sid, crash_id)
        assert completed["status"] == "completed"
        assert completed["user_turn_id"] == pre_user_id
        assert completed["agent_turn_id"] == pre_agent_id
        assert completed["response_text"] == pre_text
        assert completed["exchange_id"] == crash_id
        status, history = _request(
            recovered_info.api_url + f"/api/v1/sessions/{sid}/history",
            token=recovered_info.token,
        )
        assert status == 200
        assert len(history["turns"]) == 2
        assert [turn["id"] for turn in history["turns"]] == [pre_user_id, pre_agent_id]
    finally:
        recovered.stop()

    # Crash after mark_running but before target send: retried exactly once.
    retry_id = "inv-retry-before-send"
    now = datetime.now(UTC)
    recovered.invocation_store.enqueue(
        InvocationRecord(
            invocation_id=retry_id,
            session_id=sid,
            target_participant_id="bob",
            from_participant_id="alice",
            message="retry once",
            exchange_id=retry_id,
            hop=1,
            chain=("alice", "bob"),
            root_invocation_id=retry_id,
            created_at=now,
            updated_at=now,
        )
    )
    retry_running = recovered.invocation_store.mark_running(retry_id)
    assert retry_running is not None

    retried = Runtime(data_dir, model_provider=RecordingProvider())
    retried_info = await retried.start()
    try:
        retry_completed = await _wait_invocation(retried_info, sid, retry_id)
        assert retry_completed["status"] == "completed"
        assert retry_completed["response_text"] == "echo: retry once"
        assert retry_completed["exchange_id"] == retry_id
        status, history = _request(
            retried_info.api_url + f"/api/v1/sessions/{sid}/history",
            token=retried_info.token,
        )
        assert status == 200
        assert len(history["turns"]) == 4
        exchange_turns = [turn for turn in history["turns"] if turn.get("exchange_id") == retry_id]
        assert len(exchange_turns) == 2
    finally:
        retried.stop()

    # Reopen completed execution again: no duplicate turns and no rerun.
    reopened_again = Runtime(data_dir, model_provider=RecordingProvider())
    reopened_again_info = await reopened_again.start()
    try:
        await asyncio.sleep(0.2)
        status, history = _request(
            reopened_again_info.api_url + f"/api/v1/sessions/{sid}/history",
            token=reopened_again.token,
        )
        assert status == 200
        assert len(history["turns"]) == 4
        status, listed = _request(
            reopened_again_info.api_url + f"/api/v1/sessions/{sid}/invocations",
            token=reopened_again.token,
        )
        assert status == 200
        by_id = {item["invocation_id"]: item for item in listed["invocations"]}
        assert by_id[crash_id]["status"] == "completed"
        assert by_id[retry_id]["status"] == "completed"
    finally:
        reopened_again.stop()


async def test_invocation_metadata_redaction_and_safe_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data", model_provider=RecordingProvider())
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        await _add_participant(
            info, sid, {"participant_id": "alice", "kind": "agent", "display_name": "Alice"}
        )
        await _add_participant(
            info, sid, {"participant_id": "bob", "kind": "agent", "display_name": "Bob"}
        )
        result = await runtime._call_on_loop(
            runtime.participant_invoker.invoke(
                ParticipantInvocation(
                    target_participant_id="bob",
                    message="redact metadata",
                    from_participant_id="alice",
                    session_id=SessionId(sid),
                    metadata={
                        "safe": "visible",
                        "api_key": "raw-secret-key",
                        "nested": {
                            "password": "raw-secret-password",
                            "auth_token": "raw-secret-token",
                            "items": [{"private_key": "raw-secret-private", "ok": True}],
                        },
                    },
                )
            )
        )
        expected = {
            "safe": "visible",
            "api_key": "<redacted>",
            "nested": {
                "password": "<redacted>",
                "auth_token": "<redacted>",
                "items": [{"private_key": "<redacted>", "ok": True}],
            },
        }
        assert result["metadata"] == expected
        raw_file = runtime.invocation_store.path.read_text(encoding="utf-8")
        for secret in (
            "raw-secret-key",
            "raw-secret-password",
            "raw-secret-token",
            "raw-secret-private",
        ):
            assert secret not in raw_file
            assert secret not in json.dumps(result)
        invocation_id = str(result["invocation_id"])
        await _wait_invocation(info, sid, invocation_id)
        status, listed = _request(base + "/invocations", token=info.token)
        assert status == 200
        assert listed["invocations"][0]["metadata"] == expected
        queued_event: dict[str, Any] | None = None
        for _ in range(16):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is not None and event.type == "session.participant.invocation.queued":
                queued_event = dict(event.data)
                break
        assert queued_event is not None
        assert queued_event["metadata"] == expected
        assert "raw-secret" not in json.dumps(queued_event)
    finally:
        await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
        runtime.stop()


async def test_separate_max_invocation_hops_setting_overrides_agent_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = ScriptedChainProvider()
    runtime = Runtime(
        tmp_path / "data",
        model_provider=provider,
        max_agent_depth=4,
        max_invocation_hops=1,
    )
    info = await runtime.start()
    try:
        assert runtime.max_invocation_hops == 1
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert caps["config"]["max_invocation_hops"] == 1
        assert caps["max_invocation_hops"] == 1
        await _ensure_invoker_role(runtime)
        sid = await _create_session(info, tmp_path, role="role-invoker")
        base = info.api_url + f"/api/v1/sessions/{sid}"
        for pid in ("alice", "bob", "carol"):
            await _add_participant(
                info,
                sid,
                {
                    "participant_id": pid,
                    "kind": "agent",
                    "display_name": pid.title(),
                    "role_id": "role-invoker",
                },
            )
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "step-one", "participant_id": "alice"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "done: step-one"
        deadline = asyncio.get_running_loop().time() + 5
        payload: dict[str, Any] = {}
        while asyncio.get_running_loop().time() < deadline:
            status, payload = _request(base + "/invocations", token=info.token)
            assert status == 200
            if payload["invocations"] and payload["invocations"][0]["status"] == "completed":
                break
            await asyncio.sleep(0.05)
        assert len(payload["invocations"]) == 1
        bob_result_requests = [
            req
            for req in provider.requests
            if req.user_turn.text == "step-two" and req.tool_results
        ]
        assert bob_result_requests
        assert any(
            getattr(result, "error_code", None) == "invocation_max_hops"
            for result in bob_result_requests[-1].tool_results
        )
        assert not any(req.user_turn.text == "step-three" for req in provider.requests)
    finally:
        runtime.stop()
