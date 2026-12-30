"""tau: task-scoped current_run_context for scheduler, invoke, and inbox delivery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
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

from hellen_runtime.inbox import (
    InboxInputSource,
    InboxRunContext,
    InboxRunTracker,
    InboxStatus,
    InboxStore,
    bind_current_run_context,
    current_run_context,
    get_current_run_context,
    reset_current_run_context,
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


def test_current_run_context_bind_reset_get_and_tracker_session_id() -> None:
    assert current_run_context.get() is None
    assert current_run_context() is None
    assert get_current_run_context() is None

    tracker = InboxRunTracker()
    alice_run = tracker.begin("sess-1", "alice")
    bob_run = tracker.try_begin("sess-1", "bob")
    assert bob_run is not None
    alice_tracker_ctx = tracker.active_context("sess-1", "alice")
    bob_tracker_ctx = tracker.active_context("sess-1", "bob")
    assert alice_tracker_ctx is not None
    assert alice_tracker_ctx.session_id == "sess-1"
    assert bob_tracker_ctx is not None
    assert bob_tracker_ctx.session_id == "sess-1"
    assert alice_run != bob_run

    context = InboxRunContext(
        run_id="run-1",
        session_id="sess-1",
        participant_id="bob",
        invocation_id="inv-1",
        hop=1,
        chain=("bob",),
        parent_invocation_id="parent",
        root_invocation_id="root",
    )
    token = current_run_context.bind(context)
    assert current_run_context.get() == context
    assert current_run_context() == context
    assert get_current_run_context() == context

    nested = InboxRunContext(
        run_id="run-2",
        session_id="sess-2",
        participant_id="carol",
    )
    nested_token = bind_current_run_context(nested)
    assert get_current_run_context() == nested
    reset_current_run_context(nested_token)
    assert get_current_run_context() == context
    current_run_context.reset(token)
    assert current_run_context.get() is None


async def test_current_run_context_is_task_scoped() -> None:
    ctx_a = InboxRunContext(
        run_id="run-a",
        session_id="sess",
        participant_id="alice",
        chain=("alice",),
    )
    ctx_b = InboxRunContext(
        run_id="run-b",
        session_id="sess",
        participant_id="bob",
        chain=("bob",),
    )

    async def worker(ctx: InboxRunContext, delay: float) -> str | None:
        token = current_run_context.bind(ctx)
        try:
            await asyncio.sleep(delay)
            current = current_run_context.get()
            return current.run_id if current is not None else None
        finally:
            current_run_context.reset(token)

    results: list[str | None] = list(await asyncio.gather(worker(ctx_a, 0.02), worker(ctx_b, 0.01)))
    assert results == ["run-a", "run-b"]
    assert current_run_context.get() is None


async def test_targeted_inbox_uses_current_context_and_default_fallback(tmp_path: Path) -> None:
    store = InboxStore(tmp_path / "inbox-context")
    tracker = InboxRunTracker()
    tracker.begin("sess", "alice")
    tracker.begin("sess", "bob")
    store.enqueue(
        "sess",
        message_id="m-bob",
        text="for bob",
        target_participant_id="bob",
    )
    source = InboxInputSource(store, tracker=tracker)
    request = SimpleNamespace(session=SimpleNamespace(id="sess"))

    alice_context = tracker.active_context("sess", "alice")
    bob_context = tracker.active_context("sess", "bob")
    assert alice_context is not None
    assert bob_context is not None

    # Alice lane current context must not claim/see bob-targeted item.
    token = current_run_context.bind(alice_context)
    try:
        alice_steps = await source.pending_inputs(request)
        assert alice_steps == ()
        assert store.get("sess", "m-bob").status is InboxStatus.QUEUED
    finally:
        current_run_context.reset(token)

    # Bob lane current context claims bob-targeted item.
    token = current_run_context.bind(bob_context)
    try:
        bob_steps = await source.pending_inputs(request)
        assert [step.message_id for step in bob_steps] == ["m-bob"]
        bob_text = bob_steps[0].text
        assert bob_text is not None
        assert "for bob" in bob_text
        assert store.get("sess", "m-bob").status is InboxStatus.PENDING
    finally:
        current_run_context.reset(token)

    # Mismatched session current context falls back to tracker active lane.
    fallback_dir = tmp_path / "inbox-fallback"
    fallback_store = InboxStore(fallback_dir)
    fallback_tracker = InboxRunTracker()
    fallback_run = fallback_tracker.begin("sess")
    fallback_store.enqueue(
        "sess",
        message_id="m-legacy",
        text="legacy",
        run_id=fallback_run,
    )
    fallback_source = InboxInputSource(fallback_store, tracker=fallback_tracker)
    other = InboxRunContext(
        run_id="other-run",
        session_id="other-session",
        participant_id="alice",
    )
    token = current_run_context.bind(other)
    try:
        fallback_steps = await fallback_source.pending_inputs(request)
        assert [step.message_id for step in fallback_steps] == ["m-legacy"]
        assert fallback_store.get("sess", "m-legacy").status is InboxStatus.PENDING
    finally:
        current_run_context.reset(token)


class NestedInvokeProvider:
    manifest = ModelManifest(
        provider_id="run-context-nested",
        model="run-context-nested-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.alice_started = asyncio.Event()
        self.alice_release = asyncio.Event()
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        text = request.user_turn.text
        if text == "alice-hold":
            self.alice_started.set()
            await self.alice_release.wait()
            return ResponderReply(text="done: alice-hold")
        if text == "bob-nested":
            if request.tool_results:
                return ResponderReply(text="done: bob-nested")
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-carol",
                        name="agent.invoke",
                        arguments={"participant_id": "carol", "message": "from-bob"},
                    ),
                ),
            )
        if text == "from-bob":
            return ResponderReply(text="done: from-bob")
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
        payload={"role": "role-invoker", "cwd": str(tmp_path)},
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
            "role_id": "role-invoker",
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


async def test_parallel_bob_nested_invoke_uses_bob_context_not_alice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = NestedInvokeProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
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
        sid = await _create_session(info, tmp_path)
        for participant in ("alice", "bob", "carol"):
            await _add_participant(info, sid, participant)

        alice_id = await _queue(runtime, sid, "alice", "alice-hold")
        await asyncio.wait_for(
            runtime._call_on_loop(provider.alice_started.wait()),
            timeout=3.0,
        )
        assert runtime._inbox_tracker.active_for(sid, "alice") is not None
        bob_id = await _queue(runtime, sid, "bob", "bob-nested")
        # Alice remains active/blocked while bob runs and invokes carol.
        assert runtime._inbox_tracker.active_for(sid, "alice") is not None
        bob_record = await _wait_status(runtime, bob_id, InvocationStatus.COMPLETED)
        carol_record = await _wait_status(
            runtime,
            next(
                record.invocation_id
                for record in runtime.invocation_store.list(session_id=sid)
                if record.target_participant_id == "carol"
            ),
            InvocationStatus.COMPLETED,
        )
        assert bob_record.from_participant_id is None
        assert bob_record.chain == ("bob",)
        assert carol_record.from_participant_id == "bob"
        assert carol_record.chain == ("bob", "carol")
        assert "alice" not in carol_record.chain
        assert carol_record.hop == 2
        assert carol_record.parent_invocation_id == bob_id
        assert carol_record.root_invocation_id == bob_id
        assert carol_record.response_text == "done: from-bob"
        assert provider.alice_started.is_set()

        async def release_alice() -> None:
            provider.alice_release.set()

        await runtime._call_on_loop(release_alice())
        alice_record = await _wait_status(runtime, alice_id, InvocationStatus.COMPLETED)
        assert alice_record.response_text == "done: alice-hold"
        assert runtime._inbox_tracker.active_for(sid, "alice") is None
        assert runtime._inbox_tracker.active_for(sid, "bob") is None
        assert runtime._inbox_tracker.active_for(sid, "carol") is None
    finally:
        runtime.stop()
