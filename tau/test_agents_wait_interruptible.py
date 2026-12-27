"""tau: interruptible agents wait with parent inbox wake and legacy compatibility."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentResult,
    AgentStatus,
    ChatRequest,
    ResponderReply,
    SessionId,
    StreamChunk,
)

from hellen_runtime.agents import AgentRecord, AgentService, wait_metadata
from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime, RuntimeInfo


class GateResponder:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def respond(self, request: ChatRequest) -> ResponderReply:
        if request.user_turn.text == "child-task":
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return ResponderReply(text="child-done")
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request_headers = dict(headers or {})
    if data is not None:
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(url, data=data, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=8) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _result_text(response: dict[str, Any]) -> str:
    result = response["result"]
    assert isinstance(result, dict)
    text = result["text"]
    assert isinstance(text, str)
    return text


def _headers(info: RuntimeInfo) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {info.token}",
        "X-Hellen-Api": "1",
    }


async def _wait_async(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
) -> tuple[int, dict[str, Any]]:
    return await asyncio.to_thread(
        _request,
        url,
        method="POST",
        headers=headers,
        payload=payload,
    )


async def _wait_started(runtime: Runtime, responder: GateResponder) -> None:
    async def wait() -> None:
        await responder.started.wait()

    await asyncio.wait_for(runtime._call_on_loop(wait()), timeout=2.0)


async def _release(runtime: Runtime, responder: GateResponder) -> None:
    async def release() -> None:
        responder.release.set()

    await runtime._call_on_loop(release())


async def _create_parent_and_agent(
    runtime: Runtime,
    info: RuntimeInfo,
    tmp_path: Path,
    responder: GateResponder,
) -> tuple[str, str]:
    assert runtime._agent is not None
    parent = await runtime._agent.create_session("role-assistant", cwd=str(tmp_path))
    status, created = _request(
        info.api_url + "/api/v1/agents",
        method="POST",
        headers=_headers(info),
        payload={
            "mode": "long_lived",
            "role": "role-assistant",
            "task": "child-task",
            "parent_session_id": str(parent.id),
        },
    )
    assert status == 201
    agent_id = str(created["agent_id"])
    await _wait_started(runtime, responder)
    return str(parent.id), agent_id


async def _wait_for_subscribers(runtime: Runtime, minimum: int) -> None:
    for _ in range(100):
        if runtime._events.subscriber_count >= minimum:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("wait did not subscribe to runtime events")


async def test_agents_wait_wake_on_parent_inbox_interrupt_and_repeat_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELLEN_SHELL_SANDBOX", raising=False)
    responder = GateResponder()
    runtime = Runtime(tmp_path, responder=responder)
    info = await runtime.start()
    try:
        headers = _headers(info)
        parent_id, agent_id = await _create_parent_and_agent(
            runtime,
            info,
            tmp_path,
            responder,
        )
        status, capabilities = _request(
            info.api_url + "/api/v1/capabilities",
            headers=headers,
        )
        assert status == 200
        wait_meta = capabilities["agents_wait"]
        assert wait_meta["interruptible"] is True
        assert wait_meta["wake_on_input"] is True
        assert wait_meta["legacy_compatible"] is True
        assert wait_meta["outcomes"] == ["completed", "timeout", "interrupted"]
        agents_meta = capabilities["agents"]
        assert isinstance(agents_meta, dict)
        assert agents_meta["wait"] == wait_meta
        assert capabilities["config"]["agents_wait"] == wait_meta
        capability_list = capabilities["capabilities"]
        assert isinstance(capability_list, list)
        assert "agents.wait" in capability_list
        assert "agents.wait_interruptible" in capability_list
        ready = ready_payload(info)
        assert ready["agents_wait"] == wait_meta
        ready_agents = ready["agents"]
        assert isinstance(ready_agents, dict)
        assert ready_agents["wait"] == wait_meta

        async def subscribe() -> Any:
            return await runtime._events.subscribe()

        subscription = await runtime._call_on_loop(subscribe())
        wait_task = asyncio.create_task(
            _wait_async(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                {"wake_on_input": True, "timeout_ms": 5000},
                headers,
            )
        )
        try:
            await _wait_for_subscribers(runtime, 2)
            status, queued = _request(
                info.api_url + f"/api/v1/sessions/{parent_id}/inbox",
                method="POST",
                headers=headers,
                payload={"message_id": "parent-input-1", "text": "parent input"},
            )
            assert status == 201
            assert queued["status"] == "queued"
            wait_status, interrupted = await asyncio.wait_for(wait_task, timeout=3.0)
            assert wait_status == 202
            assert interrupted["outcome"] == "interrupted"
            assert interrupted["status"] == "running"
            assert interrupted["pending"] is True
            assert interrupted["result"] is None
            assert interrupted["wake_on_input"] is True
            assert interrupted["wake_source"] == "parent_session_inbox"
            assert responder.cancelled is False
            assert not responder.release.is_set()

            # Wake event was emitted on SSE event bus.
            found_wait_event: dict[str, Any] | None = None
            for _ in range(20):

                async def get_event() -> Any:
                    return await subscription.get()

                try:
                    event = await asyncio.wait_for(
                        runtime._call_on_loop(get_event()),
                        timeout=0.5,
                    )
                except TimeoutError:
                    break
                if event is None:
                    break
                if event.type == "agent.wait":
                    found_wait_event = event.data
                    break
            assert found_wait_event is not None
            assert found_wait_event["outcome"] == "interrupted"
            assert found_wait_event["agent_id"] == agent_id

            status, detail = _request(
                info.api_url + f"/api/v1/agents/{agent_id}",
                headers=headers,
            )
            assert status == 200
            assert detail["status"] == "running"

            # Repeated wait with the same queued input in parent inbox gets the result.
            await _release(runtime, responder)
            status, completed = await _wait_async(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                {"wake_on_input": True, "timeout_ms": 5000},
                headers,
            )
            assert status == 200
            assert completed["outcome"] == "completed"
            assert completed["status"] == "done"
            assert completed["pending"] is False
            assert completed["result"]["text"] == "child-done"

            status, repeated = await _wait_async(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                {"interruptible": True, "timeout_ms": 100},
                headers,
            )
            assert status == 200
            assert repeated["outcome"] == "completed"
            assert repeated["result"]["text"] == "child-done"

            # Legacy wait without flags keeps old shape and AgentResult payload.
            status, legacy = _request(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                method="POST",
                headers=headers,
                payload={"timeout_ms": 100},
            )
            assert status == 200
            assert "outcome" not in legacy
            assert legacy["pending"] is False
            assert legacy["result"]["text"] == "child-done"
            status, queued_list = _request(
                info.api_url + f"/api/v1/sessions/{parent_id}/inbox?status=queued",
                headers=headers,
            )
            assert status == 200
            assert any(item["message_id"] == "parent-input-1" for item in queued_list["items"])
        finally:
            if not wait_task.done():
                wait_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_task
            await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
    finally:
        runtime.stop()


async def test_agents_wait_interruptible_timeout_stop_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELLEN_SHELL_SANDBOX", raising=False)
    responder = GateResponder()
    runtime = Runtime(tmp_path / "timeout", responder=responder)
    info = await runtime.start()
    try:
        headers = _headers(info)
        _parent_id, agent_id = await _create_parent_and_agent(
            runtime,
            info,
            tmp_path,
            responder,
        )
        status, legacy_timeout = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 20},
        )
        assert status == 202
        assert "outcome" not in legacy_timeout
        assert legacy_timeout["pending"] is True
        assert legacy_timeout["status"] == "running"

        status, timed_out = _request(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"interruptible": True, "timeout_ms": 20},
        )
        assert status == 202
        assert timed_out["outcome"] == "timeout"
        assert timed_out["status"] == "running"
        assert timed_out["pending"] is True
        assert timed_out["result"] is None
        assert responder.cancelled is False
        assert not responder.release.is_set()

        invalid_payloads: list[dict[str, object]] = [
            {"wake_on_input": "yes"},
            {"interruptible": 1},
            {"timeout_ms": 0},
            {"timeout_ms": -1},
            {"timeout_ms": True},
            {"timeout_ms": "10"},
            {"timeout_sec": 0},
            {"timeout_sec": True},
            {"timeout_s": -1},
            {"timeout_sec": 1, "timeout_s": 2},
        ]
        for payload in invalid_payloads:
            status, error = _request(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                method="POST",
                headers=headers,
                payload=payload,
            )
            assert status == 400
            assert error["code"] == "bad_request"

        await _release(runtime, responder)
        status, completed = await _wait_async(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            {"interruptible": True, "timeout_ms": 5000},
            headers,
        )
        assert status == 200
        assert completed["outcome"] == "completed"
        assert completed["result"]["text"] == "child-done"
    finally:
        runtime.stop()

    stop_responder = GateResponder()
    stop_runtime = Runtime(tmp_path / "stop", responder=stop_responder)
    stop_info = await stop_runtime.start()
    try:
        headers = _headers(stop_info)
        _parent_id, agent_id = await _create_parent_and_agent(
            stop_runtime,
            stop_info,
            tmp_path,
            stop_responder,
        )
        wait_task = asyncio.create_task(
            _wait_async(
                stop_info.api_url + f"/api/v1/agents/{agent_id}/wait",
                {"interruptible": True, "timeout_ms": 5000},
                headers,
            )
        )
        await _wait_for_subscribers(stop_runtime, 1)
        status, stopped = _request(
            stop_info.api_url + f"/api/v1/agents/{agent_id}/stop",
            method="POST",
            headers=headers,
        )
        assert status == 200
        assert stopped["status"] == "stopped"
        wait_status, outcome = await asyncio.wait_for(wait_task, timeout=3.0)
        assert wait_status == 200
        assert outcome["outcome"] == "completed"
        assert outcome["status"] == "stopped"
        assert outcome["pending"] is False
        assert outcome["result"]["status"] == "stopped"
        assert stop_responder.cancelled is True

        status, again = await _wait_async(
            stop_info.api_url + f"/api/v1/agents/{agent_id}/wait",
            {"interruptible": True, "timeout_ms": 100},
            headers,
        )
        assert status == 200
        assert again["outcome"] == "completed"
        assert again["status"] == "stopped"
        status, legacy = _request(
            stop_info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 100},
        )
        assert status == 200
        assert "outcome" not in legacy
        assert legacy["pending"] is False
        assert legacy["result"]["status"] == "stopped"
    finally:
        stop_runtime.stop()


async def test_agents_wait_direct_inbox_wake_and_reopen_persisted_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELLEN_SHELL_SANDBOX", raising=False)
    responder = GateResponder()
    runtime = Runtime(tmp_path, responder=responder)
    info = await runtime.start()
    agent_id: str | None = None
    try:
        headers = _headers(info)
        parent_id, agent_id = await _create_parent_and_agent(
            runtime,
            info,
            tmp_path,
            responder,
        )
        wait_task = asyncio.create_task(
            _wait_async(
                info.api_url + f"/api/v1/agents/{agent_id}/wait",
                {"wake_on_input": True, "timeout_ms": 5000},
                headers,
            )
        )
        await _wait_for_subscribers(runtime, 1)
        # Direct store enqueue (no HTTP event) must wake via inbox polling.
        runtime._inbox_store.enqueue(
            parent_id,
            message_id="direct-input-1",
            text="direct input",
        )
        wait_status, interrupted = await asyncio.wait_for(wait_task, timeout=3.0)
        assert wait_status == 202
        assert interrupted["outcome"] == "interrupted"
        assert interrupted["status"] == "running"
        await _release(runtime, responder)
        status, completed = await _wait_async(
            info.api_url + f"/api/v1/agents/{agent_id}/wait",
            {"wake_on_input": True, "timeout_ms": 5000},
            headers,
        )
        assert status == 200
        assert completed["outcome"] == "completed"
        assert completed["result"]["text"] == "child-done"
    finally:
        runtime.stop()

    assert agent_id is not None
    reopened = Runtime(tmp_path)
    reopened_info = await reopened.start()
    try:
        headers = _headers(reopened_info)
        status, completed = await _wait_async(
            reopened_info.api_url + f"/api/v1/agents/{agent_id}/wait",
            {"interruptible": True, "timeout_ms": 100},
            headers,
        )
        assert status == 200
        assert completed["outcome"] == "completed"
        assert completed["status"] == "done"
        assert completed["pending"] is False
        assert completed["result"]["text"] == "child-done"
        status, legacy = _request(
            reopened_info.api_url + f"/api/v1/agents/{agent_id}/wait",
            method="POST",
            headers=headers,
            payload={"timeout_ms": 100},
        )
        assert status == 200
        assert "outcome" not in legacy
        assert legacy["pending"] is False
        assert legacy["result"]["text"] == "child-done"
        status, capabilities = _request(
            reopened_info.api_url + "/api/v1/capabilities",
            headers=headers,
        )
        assert status == 200
        assert capabilities["agents_wait"]["outcomes"] == [
            "completed",
            "timeout",
            "interrupted",
        ]
    finally:
        reopened.stop()


class FakeWaitRuntime:
    def __init__(self) -> None:
        self.status = AgentStatus.RUNNING
        self.release = asyncio.Event()
        self.wait_calls = 0

    def agent_status(self, agent_id: str) -> AgentStatus:
        del agent_id
        return self.status

    async def wait_agent(self, agent_id: str, timeout_s: float = 30.0) -> AgentResult | None:
        del agent_id
        self.wait_calls += 1
        if self.status is AgentStatus.DONE:
            return AgentResult(
                agent_id="fake-agent",
                session_id=SessionId("fake-child"),
                status=AgentStatus.DONE,
                text="fake-done",
            )
        try:
            await asyncio.wait_for(self.release.wait(), timeout=timeout_s)
        except TimeoutError:
            return None
        self.status = AgentStatus.DONE
        return AgentResult(
            agent_id="fake-agent",
            session_id=SessionId("fake-child"),
            status=AgentStatus.DONE,
            text="fake-done",
        )


async def test_agents_wait_fake_runtime_fallback_and_legacy_result() -> None:
    fake = FakeWaitRuntime()
    bus = RuntimeEventBus()
    service = AgentService(fake, bus)  # type: ignore[arg-type]
    service._records["fake-agent"] = AgentRecord(
        agent_id="fake-agent",
        session_id=SessionId("fake-child"),
        parent_session_id=SessionId("fake-parent"),
        role_id="role-assistant",
        kind=AgentKind.LONG_LIVED,
        profile=None,
        project=None,
        cwd="/work",
        status=AgentStatus.RUNNING,
    )
    subscription = await bus.subscribe()
    try:
        wait_task = asyncio.create_task(
            service.wait(
                "fake-agent",
                {"wake_on_input": True, "timeout_ms": 2000},
            )
        )
        for _ in range(50):
            if bus.subscriber_count >= 2:
                break
            await asyncio.sleep(0.01)
        await bus.publish(
            "session.user_input.queued",
            {"session_id": "fake-parent", "message_id": "m1"},
        )
        status, interrupted = await asyncio.wait_for(wait_task, timeout=2)
        assert status == 202
        assert interrupted["outcome"] == "interrupted"
        assert interrupted["status"] == "running"
        assert interrupted["result"] is None

        # Fake runtime lacks interruptible method: timeout falls back safely.
        status, timed_out = await service.wait(
            "fake-agent",
            {"interruptible": True, "timeout_ms": 10},
        )
        assert status == 202
        assert timed_out["outcome"] == "timeout"
        assert timed_out["status"] == "running"

        fake.release.set()
        status, completed = await service.wait(
            "fake-agent",
            {"interruptible": True, "timeout_ms": 1000},
        )
        assert status == 200
        assert completed["outcome"] == "completed"
        assert _result_text(completed) == "fake-done"

        # Legacy wait without flags returns old response shape (AgentResult payload).
        status, legacy = await service.wait("fake-agent", {"timeout_ms": 100})
        assert status == 200
        assert "outcome" not in legacy
        assert legacy["pending"] is False
        assert _result_text(legacy) == "fake-done"
        # Legacy runtime method itself returns AgentResult | None.
        direct = await fake.wait_agent("fake-agent", timeout_s=0.01)
        assert isinstance(direct, AgentResult)
        assert direct.text == "fake-done"
    finally:
        await bus.unsubscribe(subscription)
        await bus.close()
    assert wait_metadata()["outcomes"] == ["completed", "timeout", "interrupted"]
