"""Session/chat API service over AgentRuntime."""

from __future__ import annotations

import asyncio
import builtins
import json
from collections.abc import AsyncGenerator, Mapping
from dataclasses import asdict, dataclass
from typing import Any, cast

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    BlobRefBlock,
    Budget,
    ChatResult,
    ContentBlock,
    ContextMode,
    DescriptionSource,
    Session,
    SessionId,
    SessionProfile,
    Step,
    StreamEvent,
    StreamKind,
    Summary,
    ToolCall,
    ToolResult,
    Turn,
    TurnId,
    UserInputStatus,
    UserInputStep,
    blocks_from_data,
    resolve_tool_step_description,
)
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.psi.contracts.alpha import BlobRef, IBlobStore
from hellen_storage.psi.contracts.delta import BlobError

from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.inbox import (
    InboxConflictError,
    InboxError,
    InboxInputSource,
    InboxItem,
    InboxNotFoundError,
    InboxRunTracker,
    InboxStatus,
    InboxStore,
    inbox_payload,
    item_to_user_input,
)


class SessionApiError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status
        self.extra = extra or {}

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self), **self.extra}


@dataclass(frozen=True, slots=True)
class UserInputStreamEvent:
    """Runtime-only SSE event emitted when inbox input is delivered."""

    step: UserInputStep


class SessionServiceApi:
    """Thin JSON-facing wrapper around AgentRuntime session/chat methods."""

    def __init__(
        self,
        runtime: AgentRuntime,
        event_bus: RuntimeEventBus | None = None,
        blob_store: IBlobStore | None = None,
        inbox_store: InboxStore | None = None,
        inbox_source: InboxInputSource | None = None,
        inbox_tracker: InboxRunTracker | None = None,
    ) -> None:
        self._runtime = runtime
        self._events = event_bus
        self._blob_store = blob_store
        self._inbox_store = inbox_store
        self._inbox_source = inbox_source
        self._inbox_tracker = inbox_tracker

    async def _emit(self, event_type: str, data: dict[str, object]) -> None:
        if self._events is not None:
            await self._events.publish(event_type, data)

    async def list(
        self, *, project: str | None = None, role: str | None = None
    ) -> list[dict[str, object]]:
        sessions = await self._runtime.list_sessions()
        if project is not None:
            sessions = tuple(item for item in sessions if item.project == project)
        if role is not None:
            sessions = tuple(item for item in sessions if item.role == role)
        return [_session_payload(item) for item in sessions]

    async def create(self, payload: dict[str, object]) -> dict[str, object]:
        role = _required_str(payload.get("role"), "role")
        cwd = _required_str(payload.get("cwd"), "cwd")
        project = _optional_str(payload.get("project"), "project")
        context_mode = _context_mode(payload.get("context_mode"))
        budget = _budget(payload.get("budget"))
        approval_id = _optional_str(payload.get("approval_id"), "approval_id")
        parent_raw = _optional_str(payload.get("parent_session_id"), "parent_session_id")
        parent = SessionId(parent_raw) if parent_raw is not None else None
        profile = parse_profile(payload.get("profile"))
        try:
            session = await self._runtime.create_session(
                role,
                cwd=cwd,
                project=project,
                context_mode=context_mode,
                budget=budget,
                actor=Actor.USER,
                approval_id=approval_id,
                parent_session=parent,
                profile=profile,
            )
        except ApprovalRequiredError as error:
            await self._emit(
                "approval.created",
                {
                    "approval_id": error.approval_id,
                    "role": role,
                    "cwd": cwd,
                    "project": project,
                    "context_mode": context_mode.value,
                },
            )
            raise
        payload = _session_payload(session)
        await self._emit("session.created", payload)
        return payload

    async def get(self, session_id: str) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        return _session_payload(session)

    async def _turns_with_steps(
        self,
        sid: SessionId,
        turns: tuple[Turn, ...],
    ) -> builtins.list[dict[str, object]]:
        payloads: builtins.list[dict[str, object]] = []
        for turn in turns:
            steps: tuple[Step, ...] = await self._runtime.steps(sid, turn_id=turn.id)
            payloads.append(_turn_payload(turn, steps=steps))
        return payloads

    async def history(self, session_id: str) -> dict[str, object]:
        sid = SessionId(session_id)
        turns = await self._runtime.history(sid)
        session = await self._runtime.sessions.session(sid)
        return {
            "session_id": session_id,
            "profile": _profile_payload(session.profile),
            "turns": await self._turns_with_steps(sid, turns),
        }

    async def line(self, session_id: str) -> dict[str, object]:
        sid = SessionId(session_id)
        turns = await self._runtime.line(sid)
        tip = await self._runtime.line_tip(sid)
        session = await self._runtime.sessions.session(sid)
        return {
            "session_id": session_id,
            "profile": _profile_payload(session.profile),
            "tip": str(tip) if tip is not None else None,
            "turn_ids": [str(turn.id) for turn in turns],
            "turns": await self._turns_with_steps(sid, turns),
        }

    async def set_line_tip(self, session_id: str, payload: dict[str, object]) -> dict[str, object]:
        raw = payload.get("tip") if "tip" in payload else payload.get("turn_id")
        if not isinstance(raw, str) or not raw.strip():
            raise SessionApiError("tip must be a non-empty string")
        sid = SessionId(session_id)
        try:
            await self._runtime.set_line_tip(sid, TurnId(raw))
        except KeyError as error:
            raise SessionApiError(
                f"unknown turn: {raw}",
                code="turn_not_found",
                status=404,
            ) from error
        tip = await self._runtime.line_tip(sid)
        tip_value = str(tip) if tip is not None else None
        return {"session_id": session_id, "tip": tip_value, "line_tip": tip_value}

    async def range_summaries(self, session_id: str) -> dict[str, object]:
        sid = SessionId(session_id)
        await self._runtime.sessions.session(sid)
        summaries = await self._runtime.range_summaries(sid)
        return {
            "session_id": session_id,
            "summaries": [_summary_payload(summary) for summary in summaries],
        }

    async def summarize_range(
        self, session_id: str, payload: dict[str, object]
    ) -> dict[str, object]:
        raw_turns = payload.get("turns")
        if raw_turns is None:
            raw_turns = payload.get("turn_ids")
        if (
            not isinstance(raw_turns, list)
            or not raw_turns
            or not all(isinstance(item, str) and item.strip() for item in raw_turns)
        ):
            raise SessionApiError("turns must be a non-empty list of ids")
        ratio = payload.get("ratio")
        if isinstance(ratio, bool) or not isinstance(ratio, int | float):
            raise SessionApiError("ratio must be a number")
        summary = await self._runtime.summarize_range(
            SessionId(session_id),
            tuple(TurnId(turn) for turn in raw_turns),
            float(ratio),
        )
        return {"summary": _summary_payload(summary)}

    async def steps(self, session_id: str, *, turn_id: str | None = None) -> dict[str, object]:
        steps = await self._runtime.steps(
            SessionId(session_id),
            turn_id=TurnId(turn_id) if turn_id is not None else None,
        )
        return {"session_id": session_id, "steps": [_step_payload(step) for step in steps]}

    async def user_inputs(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
    ) -> dict[str, object]:
        inputs = await self._runtime.user_inputs(
            SessionId(session_id),
            turn_id=TurnId(turn_id) if turn_id is not None else None,
        )
        return {
            "session_id": session_id,
            "user_inputs": [_step_payload(step) for step in inputs],
        }

    async def append_user_input(
        self,
        session_id: str,
        turn_id: str | Mapping[str, object] | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        body: Mapping[str, object]
        if payload is None and isinstance(turn_id, Mapping):
            body = turn_id
            turn_id = None
        else:
            body = payload or {}
        raw_turn = turn_id if turn_id is not None else body.get("turn_id")
        if not isinstance(raw_turn, str) or not raw_turn.strip():
            raise SessionApiError("turn_id is required")
        if turn_id is not None and "turn_id" in body and body.get("turn_id") != turn_id:
            raise SessionApiError("turn_id does not match path")
        turn_id_value = raw_turn.strip()
        step, exchange_id = _parse_user_input_payload(
            session_id,
            turn_id_value,
            body,
        )
        try:
            appended = await self._runtime.append_user_input(
                SessionId(session_id),
                TurnId(turn_id_value),
                step,
                exchange_id=exchange_id,
            )
        except (TypeError, ValueError) as error:
            raise SessionApiError(str(error)) from error
        except RuntimeError as error:
            message = str(error)
            if "turn" in message and "not found" in message:
                raise SessionApiError(
                    message,
                    code="turn_not_found",
                    status=404,
                ) from error
            if "session" in message and "not found" in message:
                raise SessionApiError(
                    message,
                    code="session_not_found",
                    status=404,
                ) from error
            raise SessionApiError(message) from error
        step_payload = _step_payload(appended)
        response: dict[str, object] = {
            **step_payload,
            "session_id": session_id,
            "turn_id": turn_id_value,
            "step": dict(step_payload),
            "user_input": dict(step_payload),
        }
        await self._emit(
            "session.user_input",
            {
                "session_id": session_id,
                "turn_id": turn_id_value,
                "message_id": appended.message_id,
            },
        )
        return response

    def _require_inbox_store(self) -> InboxStore:
        if self._inbox_store is None:
            raise SessionApiError("inbox is unavailable", code="inbox_unavailable", status=503)
        return self._inbox_store

    async def _ensure_session(self, session_id: str) -> None:
        await self._runtime.sessions.session(SessionId(session_id))

    def _begin_inbox_run(self, session_id: str) -> str | None:
        if self._inbox_tracker is None:
            return None
        return self._inbox_tracker.begin(session_id)

    def _end_inbox_run(self, session_id: str, run_id: str | None) -> None:
        if self._inbox_tracker is not None and run_id is not None:
            self._inbox_tracker.end(session_id, run_id)

    def _release_inbox_run(self, session_id: str, run_id: str | None) -> None:
        if self._inbox_store is None or run_id is None:
            return
        self._inbox_store.release_pending(session_id, run_id=run_id, retryable=True)
        self._inbox_store.mark_run_retryable(session_id, run_id)

    async def _emit_inbox_delivered(
        self,
        session_id: str,
        items: tuple[InboxItem, ...],
    ) -> None:
        if not items:
            return
        payloads = [inbox_payload(item) for item in items]
        await self._emit(
            "session.user_input.delivered",
            {
                "session_id": session_id,
                "status": "delivered",
                "items": payloads,
                "message_ids": [item.message_id for item in items],
                "inbox_ids": [item.inbox_id for item in items],
            },
        )

    async def _reconcile_inbox(self, session_id: str) -> None:
        store = self._inbox_store
        if store is None:
            return
        archived = await self._runtime.user_inputs(SessionId(session_id))
        acked, _released = store.reconcile_pending(
            session_id,
            [step.message_id for step in archived],
        )
        if acked:
            await self._emit_inbox_delivered(session_id, acked)

    async def _ack_inbox_steps(
        self,
        session_id: str,
        run_id: str | None,
        steps: tuple[Step, ...],
    ) -> None:
        store = self._inbox_store
        if store is None or run_id is None:
            return
        archived_ids = [step.message_id for step in steps if isinstance(step, UserInputStep)]
        acked = store.ack_delivered(session_id, archived_ids, run_id=run_id)
        store.release_pending(session_id, run_id=run_id, retryable=True)
        if acked:
            await self._emit_inbox_delivered(session_id, acked)

    async def queue_inbox(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        store = self._require_inbox_store()
        await self._ensure_session(session_id)
        allowed = {
            "message_id",
            "inbox_id",
            "text",
            "input",
            "attachments",
            "actor",
            "exchange_id",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown inbox fields: {sorted(unknown)}")
        message_id = _required_str(payload.get("message_id"), "message_id")
        inbox_id = _optional_str(payload.get("inbox_id"), "inbox_id")
        raw_text = payload.get("text")
        if raw_text is not None and not isinstance(raw_text, str):
            raise SessionApiError("text must be a string or null")
        raw_actor = payload.get("actor", Actor.USER.value)
        try:
            actor = Actor(str(raw_actor))
        except ValueError as error:
            raise SessionApiError("actor must be 'user'") from error
        exchange_id = _optional_str(payload.get("exchange_id"), "exchange_id")
        attachments = parse_attachments(payload.get("attachments"))
        await self._validate_blob_refs(attachments, ())
        active_run = (
            self._inbox_tracker.active(session_id) if self._inbox_tracker is not None else None
        )
        try:
            item = store.enqueue(
                session_id,
                message_id=message_id,
                inbox_id=inbox_id,
                text=raw_text,
                input=payload.get("input"),
                attachments=attachments,
                actor=actor,
                exchange_id=exchange_id,
                run_id=active_run,
            )
        except InboxConflictError as error:
            raise SessionApiError(
                str(error),
                code="inbox_duplicate",
                status=409,
            ) from error
        except InboxError as error:
            raise SessionApiError(str(error)) from error
        item_payload = inbox_payload(item)
        await self._emit(
            "session.user_input.queued",
            {**item_payload, "session_id": session_id, "status": "queued"},
        )
        return {**item_payload, "item": dict(item_payload)}

    async def list_inbox(
        self,
        session_id: str,
        *,
        status: str | None = None,
    ) -> dict[str, object]:
        store = self._require_inbox_store()
        await self._ensure_session(session_id)
        await self._reconcile_inbox(session_id)
        parsed_status: InboxStatus | None = None
        if status is not None:
            try:
                parsed_status = InboxStatus(str(status))
            except ValueError as error:
                raise SessionApiError(
                    "status must be queued|pending|delivered|cancelled"
                ) from error
        items = [inbox_payload(item) for item in store.list(session_id, status=parsed_status)]
        return {"session_id": session_id, "items": items, "inbox": items}

    async def get_inbox_item(self, session_id: str, message_id: str) -> dict[str, object]:
        store = self._require_inbox_store()
        await self._ensure_session(session_id)
        await self._reconcile_inbox(session_id)
        try:
            item = store.get(session_id, message_id)
        except InboxNotFoundError as error:
            raise SessionApiError(str(error), code="not_found", status=404) from error
        payload = inbox_payload(item)
        return {**payload, "item": dict(payload)}

    async def cancel_inbox(self, session_id: str, message_id: str) -> dict[str, object]:
        store = self._require_inbox_store()
        await self._ensure_session(session_id)
        await self._reconcile_inbox(session_id)
        try:
            item = store.cancel(session_id, message_id)
        except InboxNotFoundError as error:
            raise SessionApiError(str(error), code="not_found", status=404) from error
        except InboxConflictError as error:
            raise SessionApiError(
                str(error),
                code="inbox_already_delivered",
                status=409,
            ) from error
        except InboxError as error:
            raise SessionApiError(str(error)) from error
        payload = inbox_payload(item)
        await self._emit(
            "session.user_input.cancelled",
            {**payload, "session_id": session_id, "status": "cancelled"},
        )
        return {**payload, "item": dict(payload)}

    def _resolve_tool_description(self, call: ToolCall) -> tuple[str, str]:
        if call.description is not None and call.description.strip():
            return call.description.strip(), DescriptionSource.AGENT.value
        loop = self._runtime.tool_loop
        generator = loop.description_generator if loop is not None else None
        if generator is not None:
            cached = generator.cache.get((call.name, call.input_hash))
            if cached is not None:
                return cached, DescriptionSource.GENERATOR.value
        registry = self._runtime.tool_registry
        if registry is None and loop is not None:
            registry = loop.dispatcher.registry
        spec = None
        if registry is not None:
            try:
                spec = registry.get_spec(call.name)
            except LookupError:
                spec = None
        description, source = resolve_tool_step_description(call, spec)
        return description, source.value

    def stream_event_payload(
        self,
        session_id: str,
        event: StreamEvent | UserInputStreamEvent,
    ) -> dict[str, object]:
        if isinstance(event, UserInputStreamEvent):
            return _user_input_stream_payload(session_id, event.step)
        description: str | None = None
        description_source: str | None = None
        if (
            event.kind in {StreamKind.TOOL_CALL, StreamKind.TOOL_RESULT}
            and event.tool_call is not None
        ):
            description, description_source = self._resolve_tool_description(event.tool_call)
        return stream_event_payload(
            session_id,
            event,
            description=description,
            description_source=description_source,
        )

    async def stream(
        self,
        session_id: str,
        text: str,
        *,
        approval_id: str | None = None,
        attachments: tuple[BlobRef, ...] = (),
        blocks: tuple[ContentBlock, ...] = (),
    ) -> AsyncGenerator[StreamEvent | UserInputStreamEvent]:
        """Потоковый чат через AgentRuntime.stream с tool_loop/attachments/blocks."""
        final_turn: Turn | None = None
        loop = self._runtime.tool_loop
        generator_enabled = loop is not None and loop.description_generator is not None
        pending_tool_calls: list[StreamEvent] = []
        source = self._inbox_source
        await self._validate_blob_refs(attachments, blocks)
        await self._reconcile_inbox(session_id)
        run_id = self._begin_inbox_run(session_id)
        acked = False
        delivery_queue = source.bind_delivery_queue(session_id) if source is not None else None
        try:
            async for event in self._runtime.stream(
                SessionId(session_id),
                text,
                actor=Actor.USER,
                approval_id=approval_id,
                blocks=blocks,
                attachments=attachments,
                tool_loop=loop,
            ):
                if delivery_queue is not None:
                    for delivered_batch in _drain_delivery_queue(delivery_queue):
                        for delivered_item in delivered_batch:
                            yield UserInputStreamEvent(item_to_user_input(delivered_item))
                if event.kind is StreamKind.DONE and event.turn is not None:
                    final_turn = event.turn
                    if not acked and run_id is not None:
                        archived_steps = await self._runtime.steps(
                            SessionId(session_id),
                            turn_id=final_turn.id,
                        )
                        await self._ack_inbox_steps(session_id, run_id, archived_steps)
                        acked = True
                if (
                    event.kind is StreamKind.TOOL_CALL
                    and event.tool_call is not None
                    and generator_enabled
                    and event.tool_call.description is None
                ):
                    # Harness generates the description after tool execution.
                    # Hold this event until then so stream payloads and persisted
                    # ToolStep carry the same generator description/source.
                    pending_tool_calls.append(event)
                    continue
                if (
                    event.kind is StreamKind.TOOL_RESULT
                    and event.tool_call is not None
                    and pending_tool_calls
                ):
                    matched_index = next(
                        (
                            index
                            for index, pending in enumerate(pending_tool_calls)
                            if pending.tool_call is not None
                            and pending.tool_call.id == event.tool_call.id
                        ),
                        0,
                    )
                    yield pending_tool_calls.pop(matched_index)
                elif pending_tool_calls:
                    for pending in pending_tool_calls:
                        yield pending
                    pending_tool_calls.clear()
                if (
                    event.kind is StreamKind.ERROR
                    and event.approval_id is not None
                    and event.stop_reason == "approval_required"
                ):
                    await self._emit(
                        "approval.created",
                        {"approval_id": event.approval_id, "session_id": session_id},
                    )
                yield event
            if delivery_queue is not None:
                for delivered_batch in _drain_delivery_queue(delivery_queue):
                    for delivered_item in delivered_batch:
                        yield UserInputStreamEvent(item_to_user_input(delivered_item))
        except ApprovalRequiredError as error:
            await self._emit(
                "approval.created",
                {"approval_id": error.approval_id, "session_id": session_id},
            )
            raise
        finally:
            if source is not None and delivery_queue is not None:
                source.unbind_delivery_queue(session_id, delivery_queue)
            if run_id is not None and not acked:
                self._release_inbox_run(session_id, run_id)
            self._end_inbox_run(session_id, run_id)
        if final_turn is not None:
            await self._emit(
                "session.message_sent",
                {
                    "session_id": session_id,
                    "agent_turn_id": str(final_turn.id),
                    "text": final_turn.text,
                },
            )

    async def _validate_blob_refs(
        self,
        attachments: tuple[BlobRef, ...],
        blocks: tuple[ContentBlock, ...],
    ) -> None:
        if self._blob_store is None:
            return
        refs = list(attachments)
        refs.extend(block.blob_ref for block in blocks if isinstance(block, BlobRefBlock))
        for ref in refs:
            try:
                stored = await self._blob_store.stat(ref.sha256)
            except (BlobError, ValueError) as error:
                raise SessionApiError(str(error), code="bad_request") from error
            if stored is None:
                raise SessionApiError("attachment blob not found", code="bad_request")
            if stored != ref:
                raise SessionApiError(
                    "attachment blob metadata mismatch",
                    code="bad_request",
                )

    async def send(self, session_id: str, payload: dict[str, object]) -> dict[str, object]:
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SessionApiError("text is required")
        approval_id = _optional_str(payload.get("approval_id"), "approval_id")
        attachments = parse_attachments(payload.get("attachments"))
        blocks = parse_blocks(payload.get("blocks"))
        await self._validate_blob_refs(attachments, blocks)
        await self._reconcile_inbox(session_id)
        run_id = self._begin_inbox_run(session_id)
        try:
            try:
                result = await self._runtime.send(
                    SessionId(session_id),
                    text,
                    actor=Actor.USER,
                    approval_id=approval_id,
                    blocks=blocks,
                    attachments=attachments,
                )
            except ApprovalRequiredError as error:
                await self._emit(
                    "approval.created",
                    {"approval_id": error.approval_id, "session_id": session_id},
                )
                raise
            agent_steps = await self._runtime.steps(
                SessionId(session_id),
                turn_id=result.agent_turn.id,
            )
            payload = _chat_result_payload(result, steps=agent_steps)
            await self._ack_inbox_steps(session_id, run_id, agent_steps)
        except BaseException:
            self._release_inbox_run(session_id, run_id)
            raise
        finally:
            self._end_inbox_run(session_id, run_id)
        await self._emit(
            "session.message_sent",
            {
                "session_id": session_id,
                "user_turn_id": str(result.user_turn.id),
                "agent_turn_id": str(result.agent_turn.id),
                "text": result.agent_turn.text,
            },
        )
        return payload


def _blob_ref_data(ref: BlobRef) -> dict[str, object]:
    return {
        "sha256": ref.sha256,
        "media_type": ref.media_type,
        "size": ref.size,
        "uri": f"blob://{ref.sha256}",
    }


def parse_attachments(raw: object) -> tuple[BlobRef, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SessionApiError("attachments must be a list")
    refs: list[BlobRef] = []
    for item in raw:
        if not isinstance(item, dict):
            raise SessionApiError("attachment must be an object")
        nested = item.get("blob_ref")
        data = nested if isinstance(nested, dict) else item
        sha256 = data.get("sha256")
        media_type = data.get("media_type")
        size = data.get("size")
        if not isinstance(sha256, str) or not isinstance(media_type, str):
            raise SessionApiError("attachment sha256/media_type must be strings")
        if isinstance(size, bool) or not isinstance(size, int):
            raise SessionApiError("attachment size must be an integer")
        try:
            refs.append(BlobRef(sha256=sha256, media_type=media_type, size=size))
        except (TypeError, ValueError) as error:
            raise SessionApiError(f"invalid attachment: {error}") from error
    return tuple(refs)


def parse_blocks(raw: object) -> tuple[ContentBlock, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SessionApiError("blocks must be a list")
    if not all(isinstance(item, dict) for item in raw):
        raise SessionApiError("block must be an object")
    if any("data_base64" in item for item in raw if isinstance(item, dict)):
        raise SessionApiError("blocks must not carry inline bytes/base64")
    try:
        return blocks_from_data(cast(list[Mapping[str, Any]], raw))
    except (KeyError, TypeError, ValueError) as error:
        raise SessionApiError(f"invalid blocks: {error}") from error


PROFILE_FIELDS = frozenset(
    {
        "tools",
        "capabilities",
        "context_limit",
        "architecture",
        "workspace_scope",
        "max_depth",
    }
)


def parse_profile(raw: object) -> SessionProfile | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SessionApiError("profile must be an object")
    unknown = set(raw) - PROFILE_FIELDS
    if unknown:
        raise SessionApiError(f"unknown profile fields: {sorted(unknown)}")
    tools = _profile_strings(raw.get("tools", []), "tools")
    capabilities = _profile_strings(raw.get("capabilities", []), "capabilities")
    context_limit = raw.get("context_limit")
    if context_limit is not None and (
        isinstance(context_limit, bool) or not isinstance(context_limit, int) or context_limit < 1
    ):
        raise SessionApiError("profile context_limit must be a positive integer or null")
    architecture = raw.get("architecture", "")
    if not isinstance(architecture, str):
        raise SessionApiError("profile architecture must be a string")
    workspace_scope = raw.get("workspace_scope")
    if workspace_scope is not None and not isinstance(workspace_scope, str):
        raise SessionApiError("profile workspace_scope must be a string or null")
    max_depth = raw.get("max_depth")
    if max_depth is not None and (
        isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0
    ):
        raise SessionApiError("profile max_depth must be a non-negative integer or null")
    try:
        return SessionProfile(
            tools=tools,
            capabilities=capabilities,
            context_limit=context_limit,
            architecture=architecture,
            workspace_scope=workspace_scope,
            max_depth=max_depth,
        )
    except (TypeError, ValueError) as error:
        raise SessionApiError(f"invalid profile: {error}") from error


def _profile_strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise SessionApiError(f"profile {name} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SessionApiError(f"profile {name} must contain non-empty strings")
        items.append(item)
    return tuple(items)


def _profile_payload(profile: SessionProfile | None) -> dict[str, object] | None:
    if profile is None:
        return None
    return {
        "tools": list(profile.tools),
        "capabilities": list(profile.capabilities),
        "context_limit": profile.context_limit,
        "architecture": profile.architecture,
        "workspace_scope": profile.workspace_scope,
        "max_depth": profile.max_depth,
    }


def _required_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionApiError(f"{name} must be a non-empty string")
    return value


def _optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionApiError(f"{name} must be a non-empty string or null")
    return value


def _context_mode(value: object) -> ContextMode:
    if value is None:
        return ContextMode.DYNAMIC
    try:
        return ContextMode(str(value))
    except ValueError as error:
        raise SessionApiError("context_mode must be dynamic|static") from error


def _budget(value: object) -> Budget | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SessionApiError("budget must be an object")
    allowed = {"turns", "tokens_in", "minutes"}
    unknown = set(value) - allowed
    if unknown:
        raise SessionApiError(f"unknown budget fields: {sorted(unknown)}")
    try:
        return Budget(**value)
    except (TypeError, ValueError) as error:
        raise SessionApiError(f"invalid budget: {error}") from error


def _session_payload(session: Session) -> dict[str, object]:
    return {
        "id": str(session.id),
        "session_id": str(session.id),
        "role": session.role,
        "cwd": session.cwd,
        "created_at": session.created_at.isoformat(),
        "project": session.project,
        "context_mode": session.context_mode.value,
        "parent_session_id": (
            str(session.parent_session) if session.parent_session is not None else None
        ),
        "budget": asdict(session.budget) if session.budget is not None else None,
        "role_rev": session.role_rev,
        "profile": _profile_payload(session.profile),
    }


def _turn_payload(
    turn: Turn,
    *,
    steps: tuple[Step, ...] = (),
) -> dict[str, object]:
    return {
        "id": str(turn.id),
        "session_id": str(turn.session_id),
        "author": turn.author.value,
        "text": turn.text,
        "created_at": turn.created_at.isoformat(),
        "parent_id": str(turn.parent_id) if turn.parent_id is not None else None,
        "branch": turn.branch,
        "frame_id": turn.frame_id,
        "attachments": [_blob_ref_data(ref) for ref in turn.attachments],
        "steps": [_step_payload(step) for step in steps],
    }


def _tool_call_payload(call: ToolCall) -> dict[str, object]:
    return {
        "id": call.id,
        "name": call.name,
        "arguments": _safe_json(call.arguments),
        "description": call.description,
    }


def _tool_result_payload(result: ToolResult) -> dict[str, object]:
    return {
        "call_id": result.call_id,
        "name": result.name,
        "ok": result.ok,
        "output": _safe_json(result.output),
        "error": result.error,
        "status": result.status.value,
        "error_code": result.error_code,
    }


def _step_payload(step: Step) -> dict[str, object]:
    kind_value = getattr(getattr(step, "kind", None), "value", "tool_call")
    if isinstance(step, UserInputStep) or str(kind_value) == "user_input":
        if not isinstance(step, UserInputStep):
            raise SessionApiError("invalid user_input step")
        payload: dict[str, object] = {
            "kind": "user_input",
            "iteration": step.iteration,
            "status": step.status.value,
            "message_id": step.message_id,
            "inbox_id": step.inbox_id,
            "actor": step.actor.value,
            "text": step.text,
            "input": _safe_json(step.input) if step.input is not None else None,
            "attachments": [_blob_ref_data(ref) for ref in step.attachments],
        }
        if step.session_id is not None:
            payload["session_id"] = str(step.session_id)
        if step.turn_id is not None:
            payload["turn_id"] = str(step.turn_id)
        if step.exchange_id is not None:
            payload["exchange_id"] = step.exchange_id
        return payload
    return {
        "kind": str(kind_value),
        "iteration": step.iteration,
        "status": step.tool_result.status.value,
        "error_code": step.tool_result.error_code,
        "tool_call": _tool_call_payload(step.tool_call),
        "tool_result": _tool_result_payload(step.tool_result),
        "model_text": step.model_text,
        "description": step.description,
        "description_source": step.description_source.value,
    }


def _parse_user_input_payload(
    session_id: str,
    turn_id: str,
    payload: Mapping[str, object],
) -> tuple[UserInputStep, str | None]:
    allowed = {
        "turn_id",
        "session_id",
        "message_id",
        "inbox_id",
        "actor",
        "text",
        "input",
        "attachments",
        "status",
        "iteration",
        "exchange_id",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise SessionApiError(f"unknown user input fields: {sorted(unknown)}")
    if "session_id" in payload and payload.get("session_id") != session_id:
        raise SessionApiError("session_id does not match path")
    if "turn_id" in payload and payload.get("turn_id") != turn_id:
        raise SessionApiError("turn_id does not match path")
    message_id = _required_str(payload.get("message_id"), "message_id")
    inbox_id = _optional_str(payload.get("inbox_id"), "inbox_id")
    raw_text = payload.get("text")
    if raw_text is not None and not isinstance(raw_text, str):
        raise SessionApiError("text must be a string or null")
    raw_input = payload.get("input")
    attachments = parse_attachments(payload.get("attachments"))
    raw_actor = payload.get("actor", Actor.USER.value)
    try:
        actor = Actor(str(raw_actor))
    except ValueError as error:
        raise SessionApiError("actor must be 'user'") from error
    raw_status = payload.get("status")
    try:
        status = (
            UserInputStatus.DELIVERED if raw_status is None else UserInputStatus(str(raw_status))
        )
    except ValueError as error:
        raise SessionApiError("status must be delivered|cancelled") from error
    raw_iteration = payload.get("iteration", 1)
    if isinstance(raw_iteration, bool) or not isinstance(raw_iteration, int):
        raise SessionApiError("iteration must be a positive integer")
    exchange_id = _optional_str(payload.get("exchange_id"), "exchange_id")
    try:
        step = UserInputStep(
            message_id=message_id,
            inbox_id=inbox_id,
            text=raw_text,
            input=raw_input,
            attachments=attachments,
            actor=actor,
            status=status,
            iteration=raw_iteration,
            session_id=SessionId(session_id),
            turn_id=TurnId(turn_id),
            exchange_id=exchange_id,
        )
    except (TypeError, ValueError) as error:
        raise SessionApiError(f"invalid user input: {error}") from error
    return step, exchange_id


def _summary_payload(summary: Summary) -> dict[str, object]:
    return {
        "id": str(summary.id),
        "text": summary.text,
        "turns": [str(turn) for turn in summary.turns],
        "line_hash": summary.snapshot.line_hash,
        "tip": (str(summary.snapshot.tip) if summary.snapshot.tip is not None else None),
        "context_mode": summary.snapshot.context_mode.value,
        "frame_id": summary.snapshot.frame_id,
        "ratio": summary.ratio,
        "orphaned": summary.orphaned,
        "created_at": summary.created_at.isoformat(),
        "source_session": str(summary.source_session),
    }


def _chat_result_payload(
    result: ChatResult,
    *,
    steps: tuple[Step, ...] | None = None,
) -> dict[str, object]:
    tool_loop = result.tool_loop
    user_turn = _turn_payload(result.user_turn)
    agent_steps: tuple[Step, ...] = result.tool_steps if steps is None else steps
    agent_step_payloads = [_step_payload(step) for step in agent_steps]
    return {
        "user_turn": user_turn,
        "agent_turn": _turn_payload(result.agent_turn, steps=agent_steps),
        "attachments": user_turn["attachments"],
        "frame_id": result.frame_id,
        "usage": asdict(result.usage) if result.usage is not None else None,
        "steps": agent_step_payloads,
        "tool_steps": [_step_payload(step) for step in result.tool_steps],
        "tool_loop": (
            {
                "iterations": tool_loop.iterations,
                "stop_reason": tool_loop.stop_reason,
                "error": tool_loop.error,
                "usage": asdict(tool_loop.usage) if tool_loop.usage is not None else None,
                "text": tool_loop.text,
            }
            if tool_loop is not None
            else None
        ),
    }


def _drain_delivery_queue(
    queue: asyncio.Queue[tuple[InboxItem, ...]],
) -> list[tuple[InboxItem, ...]]:
    batches: list[tuple[InboxItem, ...]] = []
    while True:
        try:
            batches.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            return batches


def _user_input_stream_payload(
    session_id: str,
    step: UserInputStep,
) -> dict[str, object]:
    step_payload = _step_payload(step)
    return {
        **step_payload,
        "type": "message.user_input",
        "session_id": session_id,
        "status": step.status.value,
        "step": dict(step_payload),
        "user_input": dict(step_payload),
    }


def stream_event_payload(
    session_id: str,
    event: StreamEvent | UserInputStreamEvent,
    *,
    description: str | None = None,
    description_source: str | None = None,
) -> dict[str, object]:
    """JSON payload для SSE-событий streaming chat."""
    if isinstance(event, UserInputStreamEvent):
        return _user_input_stream_payload(session_id, event.step)
    if event.kind is StreamKind.USER and event.turn is not None:
        return {
            "type": "message.start",
            "session_id": session_id,
            "turn": _turn_payload(event.turn),
        }
    if event.kind is StreamKind.DELTA:
        return {
            "type": "message.delta",
            "session_id": session_id,
            "text": event.text or "",
        }
    if event.kind is StreamKind.TOOL_CALL and event.tool_call is not None:
        return {
            "type": "message.tool_call",
            "kind": "tool_call",
            "session_id": session_id,
            "status": "unknown",
            "error_code": None,
            "description": description,
            "description_source": description_source,
            "tool_call": _tool_call_payload(event.tool_call),
        }
    if event.kind is StreamKind.TOOL_RESULT and event.tool_result is not None:
        return {
            "type": "message.tool_result",
            "kind": "tool_result",
            "session_id": session_id,
            "status": event.tool_result.status.value,
            "error_code": event.tool_result.error_code,
            "description": description,
            "description_source": description_source,
            "tool_call": (
                _tool_call_payload(event.tool_call) if event.tool_call is not None else None
            ),
            "tool_result": _tool_result_payload(event.tool_result),
        }
    if event.kind is StreamKind.ERROR:
        payload: dict[str, object] = {
            "type": "message.error",
            "kind": "error",
            "session_id": session_id,
            "code": event.stop_reason or "error",
            "message": event.error or "stream error",
            "error": event.error or "stream error",
        }
        if event.approval_id is not None:
            payload["approval_id"] = event.approval_id
        if event.stop_reason is not None:
            payload["stop_reason"] = event.stop_reason
        return payload
    if event.kind is StreamKind.DONE and event.turn is not None:
        done_payload: dict[str, object] = {
            "type": "message.done",
            "session_id": session_id,
            "turn": _turn_payload(event.turn),
            "frame_id": event.frame_id,
            "usage": asdict(event.usage) if event.usage is not None else None,
        }
        if event.stop_reason is not None:
            done_payload["stop_reason"] = event.stop_reason
        return done_payload
    return {
        "type": "message.error",
        "session_id": session_id,
        "code": "stream_protocol_error",
        "message": f"unexpected stream event: {event.kind.value}",
    }


def _safe_json(value: Any) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


__all__ = [
    "PROFILE_FIELDS",
    "SessionApiError",
    "SessionServiceApi",
    "UserInputStreamEvent",
    "parse_attachments",
    "parse_blocks",
    "parse_profile",
    "stream_event_payload",
]
