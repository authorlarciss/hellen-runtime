"""tau: mixed ToolStep/UserInputStep runtime serialization and append endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ChatResult,
    ModelManifest,
    ResponderReply,
    SessionId,
    StreamChunk,
    StreamEvent,
    StreamKind,
    ToolCall,
    ToolResult,
    ToolResultStatus,
    ToolStep,
    TurnAuthor,
    TurnId,
    UserInputStep,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.sessions import _chat_result_payload, stream_event_payload


class ToolProvider:
    manifest = ModelManifest(
        provider_id="mixed",
        model="mixed-1",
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
            tool_calls=(ToolCall(id="call-1", name="echo", arguments={"text": "hi"}),),
        )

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


def _steps_by_kind(steps: list[dict[str, Any]]) -> list[str]:
    return [str(step["kind"]) for step in steps]


async def _create_session(info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    return str(created["id"])


async def test_mixed_steps_append_history_line_chat_and_reopen(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, model_provider=ToolProvider())
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "use tool"},
        )
        assert status == 200
        tool_step = sent["tool_steps"][0]
        assert tool_step["kind"] == "tool_call"
        assert sent["steps"][0]["kind"] == "tool_call"
        assert sent["agent_turn"]["steps"][0]["kind"] == "tool_call"
        turn_id = str(sent["agent_turn"]["id"])
        base = info.api_url + f"/api/v1/sessions/{session_id}"

        status, text_added = _request(
            base + f"/turns/{turn_id}/user-input",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-text",
                "inbox_id": "inbox-1",
                "text": "injected text",
                "exchange_id": "ex-1",
            },
        )
        assert status == 201
        assert text_added["kind"] == "user_input"
        assert text_added["actor"] == "user"
        assert text_added["text"] == "injected text"
        assert text_added["message_id"] == "m-text"
        assert text_added["inbox_id"] == "inbox-1"
        assert text_added["status"] == "delivered"
        assert text_added["input"] is None
        assert text_added["attachments"] == []
        assert text_added["exchange_id"] == "ex-1"
        assert text_added["step"]["kind"] == "user_input"
        assert text_added["user_input"]["message_id"] == "m-text"
        assert "tool_call" not in text_added
        assert "tool_result" not in text_added

        status, json_added = _request(
            base + "/user-input",
            method="POST",
            token=info.token,
            payload={
                "turn_id": turn_id,
                "message_id": "m-json",
                "inbox_id": "inbox-2",
                "input": {"payload": {"ok": True}, "n": 2},
                "status": "cancelled",
            },
        )
        assert status == 201
        assert json_added["kind"] == "user_input"
        assert json_added["text"] is None
        assert json_added["input"] == {"payload": {"ok": True}, "n": 2}
        assert json_added["status"] == "cancelled"

        blob_ref = {
            "sha256": "a" * 64,
            "media_type": "image/png",
            "size": 3,
        }
        status, attach_added = _request(
            base + f"/turns/{turn_id}/user-inputs",
            method="POST",
            token=info.token,
            payload={
                "message_id": "m-attach",
                "attachments": [blob_ref],
                "inbox_id": "inbox-3",
            },
        )
        assert status == 201
        assert attach_added["kind"] == "user_input"
        assert attach_added["text"] is None
        assert attach_added["input"] is None
        assert attach_added["attachments"] == [
            {
                **blob_ref,
                "uri": "blob://" + "a" * 64,
            }
        ]

        status, steps_payload = _request(
            base + f"/steps?turn_id={turn_id}",
            token=info.token,
        )
        assert status == 200
        steps = steps_payload["steps"]
        assert _steps_by_kind(steps) == [
            "tool_call",
            "user_input",
            "user_input",
            "user_input",
        ]
        assert steps[0]["tool_call"]["name"] == "echo"
        assert steps[0]["tool_result"]["status"] == "ok"
        assert [step["message_id"] for step in steps[1:]] == [
            "m-text",
            "m-json",
            "m-attach",
        ]
        assert steps[1]["actor"] == "user"
        assert steps[1]["status"] == "delivered"
        assert steps[2]["input"] == {"payload": {"ok": True}, "n": 2}
        assert steps[2]["status"] == "cancelled"
        assert steps[3]["attachments"][0]["sha256"] == "a" * 64
        for user_step in steps[1:]:
            assert "tool_call" not in user_step
            assert "tool_result" not in user_step
            assert "error_code" not in user_step

        status, history = _request(base + "/history", token=info.token)
        assert status == 200
        agent = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert _steps_by_kind(agent["steps"]) == _steps_by_kind(steps)
        assert [step["message_id"] for step in agent["steps"][1:]] == [
            "m-text",
            "m-json",
            "m-attach",
        ]

        status, line = _request(base + "/line", token=info.token)
        assert status == 200
        line_agent = next(turn for turn in line["turns"] if turn["author"] == "agent")
        assert _steps_by_kind(line_agent["steps"]) == _steps_by_kind(steps)
        assert line_agent["steps"][2]["input"] == {"payload": {"ok": True}, "n": 2}

        status, inputs = _request(base + f"/user-inputs?turn_id={turn_id}", token=info.token)
        assert status == 200
        assert [item["message_id"] for item in inputs["user_inputs"]] == [
            "m-text",
            "m-json",
            "m-attach",
        ]
        assert all(item["kind"] == "user_input" for item in inputs["user_inputs"])

        # Direct runtime passthrough exists as well.
        direct = UserInputStep(
            message_id="m-direct",
            text="direct",
            turn_id=TurnId(turn_id),
        )
        appended = await runtime.append_user_input(session_id, turn_id, direct)
        assert appended.message_id == "m-direct"
        assert (await runtime.user_inputs(session_id, turn_id=turn_id))[-1].message_id == "m-direct"
    finally:
        runtime.stop()

    reopened = Runtime(data_dir, model_provider=ToolProvider())
    reopened_info = await reopened.start()
    try:
        status, steps_payload = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/steps?turn_id={turn_id}",
            token=reopened_info.token,
        )
        assert status == 200
        steps = steps_payload["steps"]
        assert _steps_by_kind(steps) == [
            "tool_call",
            "user_input",
            "user_input",
            "user_input",
            "user_input",
        ]
        status, history = _request(
            reopened_info.api_url + f"/api/v1/sessions/{session_id}/history",
            token=reopened_info.token,
        )
        assert status == 200
        agent = next(turn for turn in history["turns"] if turn["author"] == "agent")
        assert _steps_by_kind(agent["steps"]) == _steps_by_kind(steps)
        assert agent["steps"][2]["input"] == {"payload": {"ok": True}, "n": 2}
    finally:
        reopened.stop()


async def test_user_input_endpoint_validation(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello"},
        )
        assert status == 200
        turn_id = str(sent["agent_turn"]["id"])
        base = info.api_url + f"/api/v1/sessions/{session_id}"
        invalid_payloads: list[dict[str, object]] = [
            {},
            {"message_id": "m1"},
            {"message_id": "m1", "text": "hi", "input": {"a": 1}},
            {"message_id": "m1", "text": "hi", "actor": "agent"},
            {"message_id": "m1", "text": "hi", "status": "bogus"},
            {"message_id": "m1", "text": "hi", "unknown": 1},
            {"message_id": "m1", "text": "hi", "attachments": [{"bad": 1}]},
            {"message_id": "m1", "text": "hi", "turn_id": "other-turn"},
        ]
        for payload in invalid_payloads:
            status, problem = _request(
                base + f"/turns/{turn_id}/user-input",
                method="POST",
                token=info.token,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        status, missing = _request(
            base + "/turns/missing-turn/user-input",
            method="POST",
            token=info.token,
            payload={"message_id": "m1", "text": "hi"},
        )
        assert status == 404
        assert missing["code"] in {"session_not_found", "not_found", "turn_not_found"}
    finally:
        runtime.stop()


async def test_chat_result_and_stream_kind_serialization(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path, model_provider=ToolProvider())
    info = await runtime.start()
    try:
        session_id = await _create_session(info, tmp_path)
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "hello"},
        )
        assert status == 200
        turn_id = str(sent["agent_turn"]["id"])
        status, added = _request(
            info.api_url + f"/api/v1/sessions/{session_id}/turns/{turn_id}/user-input",
            method="POST",
            token=info.token,
            payload={"message_id": "m-chat", "text": "injected"},
        )
        assert status == 201
        assert added["kind"] == "user_input"

        async def fetch() -> tuple[Any, ...]:
            assert runtime._agent is not None
            return (
                await runtime._agent.history(SessionId(session_id)),
                await runtime._agent.steps(SessionId(session_id), turn_id=TurnId(turn_id)),
            )

        turns, mixed = await runtime._call_on_loop(fetch())
        user_turn = next(turn for turn in turns if turn.author is TurnAuthor.USER)
        agent_turn = next(turn for turn in turns if turn.author is TurnAuthor.AGENT)
        result = ChatResult(
            user_turn=user_turn,
            agent_turn=agent_turn,
            frame_id=str(sent["frame_id"]),
            tool_steps=tuple(step for step in mixed if isinstance(step, ToolStep)),
        )
        payload = _chat_result_payload(result, steps=tuple(mixed))
        agent_payload = payload["agent_turn"]
        assert isinstance(agent_payload, dict)
        agent_steps = agent_payload["steps"]
        assert isinstance(agent_steps, list)
        top_steps = payload["steps"]
        assert isinstance(top_steps, list)
        tool_steps_payload = payload["tool_steps"]
        assert isinstance(tool_steps_payload, list)
        assert _steps_by_kind(agent_steps) == [
            "tool_call",
            "user_input",
        ]
        assert _steps_by_kind(top_steps) == ["tool_call", "user_input"]
        assert agent_steps[1]["message_id"] == "m-chat"
        assert tool_steps_payload[0]["kind"] == "tool_call"

        # Direct stream payload kinds remain tool_call/tool_result.
        call = ToolCall(id="s1", name="echo", arguments={"text": "x"})
        result_payload = ToolResult(
            call_id="s1",
            name="echo",
            ok=True,
            output="x",
            status=ToolResultStatus.OK,
        )
        call_payload = stream_event_payload(
            session_id,
            StreamEvent(StreamKind.TOOL_CALL, tool_call=call),
        )
        stream_result = stream_event_payload(
            session_id,
            StreamEvent(StreamKind.TOOL_RESULT, tool_call=call, tool_result=result_payload),
        )
        assert call_payload["kind"] == "tool_call"
        assert stream_result["kind"] == "tool_result"
        nested_result = stream_result["tool_result"]
        assert isinstance(nested_result, dict)
        assert nested_result["status"] == "ok"
    finally:
        runtime.stop()
