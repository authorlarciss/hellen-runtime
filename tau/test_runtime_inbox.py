"""tau: durable inbox queue, cancel/reopen and safe-point delivery."""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

from hellen_runtime.inbox import (
    InboxConflictError,
    InboxError,
    InboxNotFoundError,
    InboxStatus,
    InboxStore,
)
from hellen_runtime.runtime import Runtime

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_MODEL_API_KEY",
        "HELLEN_BROWSER_ALLOWED_DOMAINS",
        "HELLEN_MCP_SERVERS",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
        monkeypatch.delenv(name, raising=False)


class RecordingProvider:
    manifest = ModelManifest(
        provider_id="inbox",
        model="inbox-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, *, tool_name: str = "echo", tool_calls: int = 1) -> None:
        self.requests: list[ChatRequest] = []
        self.tool_name = tool_name
        self.tool_calls = tool_calls

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if request.tool_results:
            return ResponderReply(text="done")
        calls = tuple(
            ToolCall(
                id=f"call-{index}",
                name=self.tool_name,
                arguments={"text": f"hi-{index}"},
            )
            for index in range(self.tool_calls)
        )
        return ResponderReply(text="", tool_calls=calls)

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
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


def _kinds(steps: list[dict[str, Any]]) -> list[str]:
    return [str(step["kind"]) for step in steps]


def test_inbox_store_durability_validation_ownership_and_concurrency(tmp_path: Path) -> None:
    store = InboxStore(tmp_path, clock=lambda: NOW)
    path = tmp_path / "inbox.json"
    assert path.exists()
    assert os.stat(path).st_mode & 0o777 == 0o600

    text = store.enqueue(
        "s1",
        message_id="m-text",
        inbox_id="i-text",
        text="hello",
        exchange_id="ex-1",
    )
    json_item = store.enqueue(
        "s1",
        message_id="m-json",
        input={"n": 1, "ok": True},
    )
    other = store.enqueue("s2", message_id="m-other", text="other")
    assert text.status is InboxStatus.QUEUED
    assert text.actor == "user"
    assert text.created_at == NOW and text.updated_at == NOW
    assert json_item.input == {"n": 1, "ok": True}
    assert other.session_id == "s2"
    assert [item.message_id for item in store.list("s1")] == ["m-text", "m-json"]
    assert [item.message_id for item in store.list("s1", status="queued")] == [
        "m-text",
        "m-json",
    ]
    assert store.list("s1", status="delivered") == ()

    with pytest.raises(InboxConflictError):
        store.enqueue("s1", message_id="m-text", text="duplicate")
    with pytest.raises(InboxConflictError):
        store.enqueue("s1", message_id="m-other-id", inbox_id="i-text", text="dup inbox")
    with pytest.raises(InboxError):
        store.enqueue("s1", message_id="bad", text="x", input={"x": 1})
    with pytest.raises(InboxError):
        store.enqueue("s1", message_id="bad", text="x", actor="agent")
    with pytest.raises(InboxError):
        store.enqueue("", message_id="bad", text="x")
    with pytest.raises(InboxNotFoundError):
        store.get("s2", "m-text")

    claimed = store.claim_queued("s1")
    assert [item.message_id for item in claimed] == ["m-text", "m-json"]
    assert all(item.status is InboxStatus.DELIVERED for item in claimed)
    assert all(item.delivered_at == NOW for item in claimed)
    assert store.claim_queued("s1") == ()
    assert store.list("s2")[0].status is InboxStatus.QUEUED

    reopened = InboxStore(tmp_path, clock=lambda: NOW)
    assert [(item.message_id, item.status) for item in reopened.list("s1")] == [
        ("m-text", InboxStatus.DELIVERED),
        ("m-json", InboxStatus.DELIVERED),
    ]
    assert reopened.get("s1", "m-text").inbox_id == "i-text"
    assert reopened.get("s1", "m-json").input == {"n": 1, "ok": True}
    with pytest.raises(InboxConflictError):
        reopened.cancel("s1", "m-text")
    with pytest.raises(InboxNotFoundError):
        reopened.cancel("s2", "m-missing")

    cancelled = reopened.enqueue("s1", message_id="m-cancel", text="drop me")
    cancelled = reopened.cancel("s1", cancelled.message_id)
    assert cancelled.status is InboxStatus.CANCELLED
    assert cancelled.cancelled_at == NOW
    assert reopened.cancel("s1", "m-cancel").status is InboxStatus.CANCELLED
    assert reopened.claim_queued("s1") == ()
    with pytest.raises(InboxConflictError):
        reopened.enqueue("s1", message_id="m-cancel", text="again")

    # Concurrent enqueue/claim writes remain valid JSON and never duplicate.
    def enqueue_many(prefix: str) -> None:
        for index in range(8):
            reopened.enqueue("s3", message_id=f"{prefix}-{index}", text="x")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(enqueue_many, ("a", "b", "c", "d")))
    items = reopened.list("s3")
    assert len(items) == 32
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["items"]) >= 32
    claimed_s3 = reopened.claim_queued("s3")
    assert len(claimed_s3) == 32
    assert reopened.claim_queued("s3") == ()
    reopened_again = InboxStore(tmp_path)
    assert len(reopened_again.list("s3")) == 32
    assert all(item.status is InboxStatus.DELIVERED for item in reopened_again.list("s3"))


async def test_runtime_inbox_api_validation_cancel_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, queued = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m1",
                "inbox_id": "inbox-1",
                "text": "hello",
                "exchange_id": "ex-1",
            },
        )
        assert status == 201
        assert queued["message_id"] == "m1"
        assert queued["status"] == "queued"
        assert queued["actor"] == "user"
        assert queued["text"] == "hello"
        assert queued["inbox_id"] == "inbox-1"
        assert queued["created_at"] and queued["received_at"] and queued["updated_at"]
        assert queued["delivered_at"] is None
        assert queued["cancelled_at"] is None
        assert queued["item"]["message_id"] == "m1"

        status, json_queued = _request(
            base + "/messages/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m2", "input": {"x": 1}},
        )
        assert status == 201
        assert json_queued["input"] == {"x": 1}
        assert json_queued["text"] is None

        status, listed = _request(base + "/inbox", token=info.token)
        assert status == 200
        assert [item["message_id"] for item in listed["items"]] == ["m1", "m2"]
        assert listed["inbox"] == listed["items"]
        status, queued_only = _request(base + "/inbox?status=queued", token=info.token)
        assert status == 200
        assert len(queued_only["items"]) == 2
        status, delivered_only = _request(base + "/inbox?status=delivered", token=info.token)
        assert status == 200
        assert delivered_only["items"] == []

        status, item = _request(base + "/inbox/m1", token=info.token)
        assert status == 200
        assert item["message_id"] == "m1"

        status, cancelled = _request(
            base + "/inbox/m2",
            method="DELETE",
            token=info.token,
        )
        assert status == 200
        assert cancelled["status"] == "cancelled"
        assert cancelled["cancelled_at"] is not None
        status, cancelled_again = _request(
            base + "/inbox/m2",
            method="DELETE",
            token=info.token,
        )
        assert status == 200
        assert cancelled_again["status"] == "cancelled"
        status, missing_cancel = _request(
            base + "/inbox/no-such",
            method="DELETE",
            token=info.token,
        )
        assert status == 404

        status, duplicate = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m1", "text": "dup"},
        )
        assert status == 409
        assert duplicate["code"] == "inbox_duplicate"

        invalid: list[dict[str, object]] = [
            {},
            {"message_id": "bad1"},
            {"message_id": "bad2", "text": "x", "input": {"a": 1}},
            {"message_id": "bad3", "text": "x", "actor": "agent"},
            {"message_id": "bad4", "text": "x", "unknown": 1},
            {"message_id": "bad5", "text": "x", "attachments": [{"bad": 1}]},
        ]
        for payload in invalid:
            status, problem = _request(
                base + "/inbox",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, unknown = _request(
            info.api_url + "/api/v1/sessions/no-such/inbox",
            token=info.token,
        )
        assert status == 404
        status, bad_status = _request(base + "/inbox?status=bad", token=info.token)
        assert status == 400
        status, delete_missing_body = _request(
            base + "/inbox",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 400
    finally:
        runtime.stop()

    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        status, listed = _request(
            reopened_info.api_url + f"/api/v1/sessions/{sid}/inbox",
            token=reopened_info.token,
        )
        assert status == 200
        assert [(item["message_id"], item["status"]) for item in listed["items"]] == [
            ("m1", "queued"),
            ("m2", "cancelled"),
        ]
        assert (data_dir / "inbox.json").exists()
    finally:
        reopened.stop()


async def test_safe_point_delivery_cancel_and_run_complete_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    provider = RecordingProvider()
    runtime = Runtime(data_dir, model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m1", "inbox_id": "i1", "text": "inject me"},
        )
        assert status == 201
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run"},
        )
        assert status == 200
        steps = sent["steps"]
        assert _kinds(steps) == ["user_input", "tool_call"]
        user_step = steps[0]
        assert user_step["message_id"] == "m1"
        assert user_step["inbox_id"] == "i1"
        assert user_step["text"] == "inject me"
        assert user_step["status"] == "delivered"
        assert user_step["actor"] == "user"
        assert "tool_call" not in user_step
        assert provider.requests[0].user_messages[0].message_id == "m1"
        assert "inject me" in provider.requests[0].prompt
        status, inbox = _request(base + "/inbox", token=info.token)
        assert status == 200
        assert inbox["items"][0]["status"] == "delivered"
        assert inbox["items"][0]["delivered_at"] is not None
        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        # Inbox delivery is a Step inside the active agent Turn, not a new Turn.
        assert [turn["author"] for turn in history["turns"]] == ["user", "agent"]
        assert _kinds(history["turns"][1]["steps"]) == ["user_input", "tool_call"]

        # Delivered item is never duplicated in a later run.
        status, sent2 = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run again"},
        )
        assert status == 200
        assert _kinds(sent2["steps"]) == ["tool_call"]
        assert "inject me" not in provider.requests[2].prompt

        # Cancelled item is never delivered.
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-cancel", "text": "do not inject"},
        )
        assert status == 201
        status, cancelled = _request(base + "/inbox/m-cancel", method="DELETE", token=info.token)
        assert status == 200 and cancelled["status"] == "cancelled"
        status, sent3 = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run after cancel"},
        )
        assert status == 200
        assert _kinds(sent3["steps"]) == ["tool_call"]
        assert "do not inject" not in provider.requests[4].prompt
        status, inbox = _request(base + "/inbox/m-cancel", token=info.token)
        assert status == 200 and inbox["status"] == "cancelled"

        # Run complete behavior: queue after completion remains queued; next run
        # delivers it at its first safe point in the new agent Turn.
        status, history_before = _request(base + "/history", token=info.token)
        turns_before = len(history_before["turns"])
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-next", "text": "next run input"},
        )
        assert status == 201
        status, queued = _request(base + "/inbox/m-next", token=info.token)
        assert queued["status"] == "queued"
        status, history_after_queue = _request(base + "/history", token=info.token)
        assert len(history_after_queue["turns"]) == turns_before
        status, sent4 = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "next run"},
        )
        assert status == 200
        assert _kinds(sent4["steps"]) == ["user_input", "tool_call"]
        assert sent4["steps"][0]["message_id"] == "m-next"
        assert "next run input" in provider.requests[-2].prompt
        status, history_after = _request(base + "/history", token=info.token)
        assert len(history_after["turns"]) == turns_before + 2
        assert [turn["author"] for turn in history_after["turns"][-2:]] == ["user", "agent"]
        status, delivered = _request(base + "/inbox/m-next", token=info.token)
        assert delivered["status"] == "delivered"
    finally:
        runtime.stop()


async def test_no_tool_batch_split_queued_mid_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    holder: dict[str, Any] = {}

    class QueueTool:
        manifest = ToolSpec(
            name="queue_input",
            description="Queue inbox input during tool execution",
            risk=ToolRisk.READ,
            input_schema={"type": "object"},
        )

        async def call(
            self,
            arguments: dict[str, Any],
            context: ToolContext,
        ) -> ToolResult:
            del arguments
            runtime: Runtime = holder["runtime"]
            session_id = str(context.session_id)
            runtime.inbox_store.enqueue(
                session_id,
                message_id="mid-batch",
                inbox_id="inbox-mid",
                text="mid batch input",
            )
            return ToolResult(ok=True, output="queued")

    class OtherTool:
        manifest = ToolSpec(
            name="other_tool",
            description="Second tool in the same model batch",
            risk=ToolRisk.READ,
            input_schema={"type": "object"},
        )

        async def call(
            self,
            arguments: dict[str, Any],
            context: ToolContext,
        ) -> ToolResult:
            del arguments, context
            return ToolResult(ok=True, output="other")

    class BatchProvider:
        manifest = ModelManifest(
            provider_id="batch",
            model="batch-1",
            capabilities=("chat", "stream", "tools"),
            context_window=8192,
            max_output=1024,
            tools=True,
        )

        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        async def complete(self, request: ChatRequest) -> ResponderReply:
            self.requests.append(request)
            if request.tool_results:
                return ResponderReply(text="done")
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(id="c1", name="queue_input", arguments={}),
                    ToolCall(id="c2", name="other_tool", arguments={}),
                ),
            )

        async def stream(self, request: ChatRequest) -> Any:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

        def count_tokens(self, text: str) -> int | None:
            return None

    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[QueueTool(), OtherTool()]),
    )
    provider = BatchProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider, tool_dispatcher=dispatcher)
    holder["runtime"] = runtime
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{sid}/messages",
            method="POST",
            token=info.token,
            payload={"text": "run batch"},
        )
        assert status == 200
        # Both tool calls complete in the same batch; input is injected only at
        # the next safe point, never between tools.
        assert _kinds(sent["steps"]) == ["tool_call", "tool_call", "user_input"]
        assert sent["steps"][0]["tool_call"]["id"] == "c1"
        assert sent["steps"][1]["tool_call"]["id"] == "c2"
        assert sent["steps"][2]["message_id"] == "mid-batch"
        assert len(provider.requests) == 2
        second = provider.requests[1]
        assert len(second.tool_results) == 2
        assert [item.message_id for item in second.user_messages] == ["mid-batch"]
        assert "mid batch input" in second.prompt
        status, item = _request(
            info.api_url + f"/api/v1/sessions/{sid}/inbox/mid-batch",
            token=info.token,
        )
        assert status == 200
        assert item["status"] == "delivered"
    finally:
        runtime.stop()


async def test_inbox_events_and_stream_user_input_sse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = RecordingProvider()
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-event", "text": "event input"},
        )
        assert status == 201
        queued_event = None
        for _ in range(8):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is not None and event.type == "session.user_input.queued":
                queued_event = event
                break
        assert queued_event is not None
        assert queued_event.data["status"] == "queued"
        assert queued_event.data["message_id"] == "m-event"

        # Chat SSE emits message.user_input when delivered at a safe point.
        parsed = urlsplit(info.api_url)
        assert parsed.hostname is not None and parsed.port is not None
        reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
        body = json.dumps({"text": "stream run"}).encode("utf-8")
        headers = [
            f"POST /api/v1/sessions/{sid}/messages/stream HTTP/1.1",
            f"Host: {parsed.netloc}",
            "Content-Type: application/json",
            f"Content-Length: {len(body)}",
            f"Authorization: Bearer {info.token}",
            "X-Hellen-Api: 1",
        ]
        writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
        await writer.drain()
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
            assert b"200 OK" in head
            events: list[tuple[str, dict[str, Any]]] = []
            while True:
                frame = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=5)
                lines = frame.decode("utf-8").strip().split("\n")
                event_type = next(
                    line.removeprefix("event: ") for line in lines if line.startswith("event: ")
                )
                data = json.loads(
                    next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
                )
                events.append((event_type, data))
                if event_type in {"message.done", "message.error"}:
                    break
        finally:
            writer.close()
            await writer.wait_closed()

        types = [event_type for event_type, _ in events]
        assert "message.user_input" in types
        user_event = next(data for kind, data in events if kind == "message.user_input")
        assert user_event["kind"] == "user_input"
        assert user_event["status"] == "delivered"
        assert user_event["message_id"] == "m-event"
        assert user_event["text"] == "event input"
        assert user_event["step"]["message_id"] == "m-event"

        delivered_event = None
        for _ in range(8):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is not None and event.type == "session.user_input.delivered":
                delivered_event = event
                break
        assert delivered_event is not None
        assert delivered_event.data["status"] == "delivered"
        assert delivered_event.data["message_ids"] == ["m-event"]
    finally:
        await runtime._call_on_loop(runtime._events.unsubscribe(subscription))
        runtime.stop()


async def test_inbox_store_file_is_not_world_readable(tmp_path: Path) -> None:
    store = InboxStore(tmp_path / "nested")
    store.enqueue("s", message_id="m", text="hi")
    assert os.stat(tmp_path / "nested" / "inbox.json").st_mode & 0o777 == 0o600
