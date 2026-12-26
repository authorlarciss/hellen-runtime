"""tau: durable inbox queue, cancel/reopen and safe-point delivery."""

from __future__ import annotations

import asyncio
import base64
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
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
    TurnId,
    UserInputStatus,
    UserInputStep,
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


class InboxTool:
    manifest = ToolSpec(
        name="inbox_tool",
        description="Queue/cancel inbox input during an active run",
        risk=ToolRisk.READ,
        input_schema={
            "type": "object",
            "properties": {
                "message_id": {"type": "string"},
                "text": {"type": "string"},
                "inbox_id": {"type": "string"},
                "cancel": {"type": "boolean"},
            },
            "required": ["message_id", "text"],
        },
    )

    def __init__(self, holder: dict[str, Any]) -> None:
        self._holder = holder

    async def call(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        runtime: Runtime = self._holder["runtime"]
        session_id = str(context.session_id)
        message_id = str(arguments["message_id"])
        run_id = runtime._inbox_tracker.active(session_id)
        runtime.inbox_store.enqueue(
            session_id,
            message_id=message_id,
            inbox_id=str(arguments["inbox_id"]) if arguments.get("inbox_id") else None,
            text=str(arguments["text"]),
            run_id=run_id,
        )
        if arguments.get("cancel"):
            runtime.inbox_store.cancel(session_id, message_id)
        return ToolResult(ok=True, output="inbox-tool-ok")


class ActionProvider:
    manifest = ModelManifest(
        provider_id="action",
        model="action-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, arguments: dict[str, object]) -> None:
        self.arguments = dict(arguments)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if request.tool_results:
            return ResponderReply(text="done")
        return ResponderReply(
            text="",
            tool_calls=(ToolCall(id="call-1", name="inbox_tool", arguments=self.arguments),),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


class WaitTool:
    manifest = ToolSpec(
        name="wait_tool",
        description="Sleep so a queued input can arrive during the active run",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        await asyncio.sleep(0.35)
        return ToolResult(ok=True, output="waited")


class WaitProvider:
    manifest = ModelManifest(
        provider_id="wait",
        model="wait-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        if request.tool_results:
            return ResponderReply(text="done")
        return ResponderReply(
            text="",
            tool_calls=(ToolCall(id="wait-1", name="wait_tool", arguments={}),),
        )

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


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
    assert all(item.status is InboxStatus.PENDING for item in claimed)
    assert all(item.delivered_at is None for item in claimed)
    acked = store.ack_delivered("s1", [item.message_id for item in claimed])
    assert [item.message_id for item in acked] == ["m-text", "m-json"]
    assert all(item.status is InboxStatus.DELIVERED for item in acked)
    assert all(item.delivered_at == NOW for item in acked)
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
    reopened.enqueue("s1", message_id="m-pending", text="pending", run_id="run-x")
    pending_claims = reopened.claim_pending("s1", run_id="run-x")
    assert [item.message_id for item in pending_claims] == ["m-pending"]
    with pytest.raises(InboxConflictError):
        reopened.cancel("s1", "m-pending")
    released = reopened.release_pending("s1", run_id="run-x", retryable=True)
    assert [item.message_id for item in released] == ["m-pending"]
    assert reopened.get("s1", "m-pending").status is InboxStatus.QUEUED
    acked_reconcile, released_reconcile = reopened.reconcile_pending("s1", [])
    assert acked_reconcile == ()
    retried = reopened.claim_pending("s1", run_id="run-new")
    assert [item.message_id for item in retried] == ["m-pending"]
    assert reopened.claim_pending("s1", run_id="run-new") == ()
    acked_reconcile, _ = reopened.reconcile_pending("s1", ["m-pending"])
    assert [item.message_id for item in acked_reconcile] == ["m-pending"]
    assert reopened.get("s1", "m-pending").status is InboxStatus.DELIVERED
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
    assert all(item.status is InboxStatus.PENDING for item in claimed_s3)
    acked_s3 = reopened.ack_delivered("s3", [item.message_id for item in claimed_s3])
    assert len(acked_s3) == 32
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


async def test_active_run_injection_cancel_and_run_complete_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    holder: dict[str, Any] = {}
    provider = ActionProvider({"message_id": "m1", "inbox_id": "i1", "text": "inject me"})
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[InboxTool(holder)]))
    runtime = Runtime(tmp_path / "data", model_provider=provider, tool_dispatcher=dispatcher)
    holder["runtime"] = runtime
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"

        # Active run: item queued by a tool during the run is delivered at the
        # next safe point (after the tool batch), inside the same agent Turn.
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run"},
        )
        assert status == 200
        steps = sent["steps"]
        assert _kinds(steps) == ["tool_call", "user_input"]
        user_step = steps[1]
        assert user_step["message_id"] == "m1"
        assert user_step["inbox_id"] == "i1"
        assert user_step["text"] == "inject me"
        assert user_step["status"] == "delivered"
        assert "tool_call" not in user_step
        assert provider.requests[1].user_messages[0].message_id == "m1"
        assert "inject me" in provider.requests[1].prompt
        status, inbox = _request(base + "/inbox/m1", token=info.token)
        assert status == 200
        assert inbox["status"] == "delivered"
        assert inbox["delivered_at"] is not None
        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        assert [turn["author"] for turn in history["turns"]] == ["user", "agent"]
        assert _kinds(history["turns"][1]["steps"]) == ["tool_call", "user_input"]

        # Cancelled during the active run: never injected.
        provider.arguments = {
            "message_id": "m-cancel",
            "text": "do not inject",
            "cancel": True,
        }
        status, cancelled_send = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run cancelled"},
        )
        assert status == 200
        assert _kinds(cancelled_send["steps"]) == ["tool_call"]
        assert "do not inject" not in provider.requests[-1].prompt
        status, cancelled = _request(base + "/inbox/m-cancel", token=info.token)
        assert status == 200 and cancelled["status"] == "cancelled"

        # Run-complete behavior: queued after completion stays queued and is
        # NOT silently injected into the next agent Turn; it remains available
        # for an explicit next top-level user Turn / new Exchange.
        status, history_before = _request(base + "/history", token=info.token)
        turns_before = len(history_before["turns"])
        status, _ = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-next", "text": "next top-level input"},
        )
        assert status == 201
        status, queued = _request(base + "/inbox/m-next", token=info.token)
        assert queued["status"] == "queued"
        status, history_after_queue = _request(base + "/history", token=info.token)
        assert len(history_after_queue["turns"]) == turns_before

        provider.arguments = {"message_id": "m-unrelated", "text": "unrelated"}
        status, sent_next = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "next run"},
        )
        assert status == 200
        assert _kinds(sent_next["steps"]) == ["tool_call", "user_input"]
        assert sent_next["steps"][1]["message_id"] == "m-unrelated"
        assert "next top-level input" not in provider.requests[-1].prompt
        status, still_queued = _request(base + "/inbox/m-next", token=info.token)
        assert still_queued["status"] == "queued"
        status, history_after = _request(base + "/history", token=info.token)
        assert len(history_after["turns"]) == turns_before + 2
        assert all(
            step.get("message_id") != "m-next"
            for turn in history_after["turns"]
            for step in turn.get("steps", [])
            if isinstance(step, dict)
        )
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
                run_id=runtime._inbox_tracker.active(session_id),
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
    provider = WaitProvider()
    runtime = Runtime(
        tmp_path / "data",
        model_provider=provider,
        tool_dispatcher=ToolDispatcher(ToolRegistry(builtins=[WaitTool()])),
    )
    info = await runtime.start()
    subscription = await runtime._call_on_loop(runtime._events.subscribe())
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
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
        events: list[tuple[str, dict[str, Any]]] = []
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
            assert b"200 OK" in head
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
                if event_type == "message.tool_call":
                    await asyncio.to_thread(
                        _request,
                        base + "/inbox",
                        method="POST",
                        token=info.token,
                        payload={"message_id": "m-event", "text": "event input"},
                    )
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

        queued_event = None
        delivered_event = None
        for _ in range(16):
            event = await asyncio.wait_for(
                runtime._call_on_loop(subscription.get()),
                timeout=3,
            )
            if event is None:
                continue
            if event.type == "session.user_input.queued":
                queued_event = event
            if event.type == "session.user_input.delivered":
                delivered_event = event
            if queued_event is not None and delivered_event is not None:
                break
        assert queued_event is not None
        assert queued_event.data["status"] == "queued"
        assert queued_event.data["message_id"] == "m-event"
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


class CrashProvider:
    manifest = ModelManifest(
        provider_id="crash",
        model="crash-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.fail_after_injection = True
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if self.fail_after_injection:
            if request.tool_results:
                raise RuntimeError("crash after safe-point injection")
            return ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c-crash",
                        name="inbox_tool",
                        arguments={"message_id": "m-crash", "text": "crash input"},
                    ),
                ),
            )
        return ResponderReply(text="recovered")

    async def stream(self, request: ChatRequest) -> Any:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


async def test_crash_releases_pending_and_retry_delivers_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    holder: dict[str, Any] = {}
    provider = CrashProvider()
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[InboxTool(holder)]))
    runtime = Runtime(
        tmp_path / "data",
        model_provider=provider,
        tool_dispatcher=dispatcher,
    )
    holder["runtime"] = runtime
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, _problem = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "run that crashes"},
        )
        assert status != 200
        status, item = _request(base + "/inbox/m-crash", token=info.token)
        assert status == 200
        assert item["status"] == "queued"
        assert item["delivered_at"] is None
        status, inputs = _request(base + "/user-inputs", token=info.token)
        assert status == 200
        assert inputs["user_inputs"] == []

        provider.fail_after_injection = False
        status, retried = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "retry run"},
        )
        assert status == 200
        assert _kinds(retried["steps"]) == ["user_input"]
        assert retried["steps"][0]["message_id"] == "m-crash"
        assert provider.requests[-1].user_messages[0].message_id == "m-crash"
        assert "crash input" in provider.requests[-1].prompt
        status, item = _request(base + "/inbox/m-crash", token=info.token)
        assert status == 200 and item["status"] == "delivered"
        status, inputs = _request(base + "/user-inputs", token=info.token)
        assert status == 200
        assert [step["message_id"] for step in inputs["user_inputs"]] == ["m-crash"]

        # No duplicate on a later run; duplicate enqueue rejected.
        status, later = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "later run"},
        )
        assert status == 200
        assert _kinds(later["steps"]) == []
        status, inputs = _request(base + "/user-inputs", token=info.token)
        assert status == 200
        assert len(inputs["user_inputs"]) == 1
        status, duplicate = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={"message_id": "m-crash", "text": "duplicate"},
        )
        assert status == 409
    finally:
        runtime.stop()


async def test_reconcile_pending_with_archive_or_release_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    provider = CrashProvider()
    provider.fail_after_injection = False
    runtime = Runtime(tmp_path / "data", model_provider=provider)
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        status, sent = _request(
            base + "/messages",
            method="POST",
            token=info.token,
            payload={"text": "seed turn"},
        )
        assert status == 200
        turn_id = str(sent["agent_turn"]["id"])

        # Simulate crash after archive append but before inbox ack.
        runtime.inbox_store.enqueue(
            sid,
            message_id="m-reconciled",
            text="already archived",
            run_id="run-old",
        )
        claimed = runtime.inbox_store.claim_pending(sid, run_id="run-old")
        assert [item.message_id for item in claimed] == ["m-reconciled"]
        assert runtime.inbox_store.get(sid, "m-reconciled").status is InboxStatus.PENDING
        archived = UserInputStep(
            message_id="m-reconciled",
            text="already archived",
            status=UserInputStatus.DELIVERED,
            session_id=SessionId(sid),
            turn_id=TurnId(turn_id),
            actor=Actor.USER,
        )
        await runtime.append_user_input(sid, turn_id, archived)
        status, item = _request(base + "/inbox/m-reconciled", token=info.token)
        assert status == 200
        assert item["status"] == "delivered"

        # Simulate crash before archive: pending item is released for retry.
        runtime.inbox_store.enqueue(
            sid,
            message_id="m-orphan",
            text="not archived",
            run_id="run-orphan",
        )
        runtime.inbox_store.claim_pending(sid, run_id="run-orphan")
        assert runtime.inbox_store.get(sid, "m-orphan").status is InboxStatus.PENDING
        status, orphan = _request(base + "/inbox/m-orphan", token=info.token)
        assert status == 200
        assert orphan["status"] == "queued"
        assert runtime.inbox_store.get(sid, "m-orphan").retryable is True
        status, inputs = _request(base + "/user-inputs", token=info.token)
        assert status == 200
        assert [step["message_id"] for step in inputs["user_inputs"]] == ["m-reconciled"]
    finally:
        runtime.stop()


async def test_inbox_queue_attachment_requires_existing_blob(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        sid = await _create_session(info, tmp_path)
        base = info.api_url + f"/api/v1/sessions/{sid}"
        uploaded = base64.b64encode(b"hello").decode("ascii")
        status, blob = _request(
            info.api_url + "/api/v1/blobs",
            method="POST",
            token=info.token,
            payload={"media_type": "text/plain", "data_base64": uploaded},
        )
        assert status == 201
        attachment = {
            "sha256": blob["sha256"],
            "media_type": blob["media_type"],
            "size": blob["size"],
        }
        status, queued = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-attach",
                "attachments": [attachment],
            },
        )
        assert status == 201
        assert queued["attachments"][0]["sha256"] == blob["sha256"]

        status, missing = _request(
            base + "/inbox",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-missing",
                "attachments": [
                    {
                        "sha256": "f" * 64,
                        "media_type": "text/plain",
                        "size": 5,
                    }
                ],
            },
        )
        assert status == 400
        assert missing["code"] == "bad_request"
    finally:
        runtime.stop()


def test_inbox_store_cross_instance_lock_reloads_before_mutating(tmp_path: Path) -> None:
    first = InboxStore(tmp_path)
    second = InboxStore(tmp_path)

    def enqueue(store: InboxStore, prefix: str) -> None:
        for index in range(10):
            store.enqueue("s", message_id=f"{prefix}-{index}", text=prefix)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(enqueue, first, "first"),
            pool.submit(enqueue, second, "second"),
        ]
        for future in futures:
            future.result()
    items = first.list("s")
    assert len(items) == 20
    assert {item.message_id for item in items} == {
        *(f"first-{index}" for index in range(10)),
        *(f"second-{index}" for index in range(10)),
    }
    assert second.path.parent.joinpath("inbox.json.lock").exists()
