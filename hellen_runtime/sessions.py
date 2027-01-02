"""Session/chat API service over AgentRuntime."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import json
from collections.abc import AsyncGenerator, Mapping
from contextvars import Token
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ArchiveAccessPolicy,
    BlobRefBlock,
    Budget,
    ChatResult,
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContentBlock,
    ContextMode,
    DescriptionSource,
    DynOwner,
    DynStatus,
    DynTurn,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantKind,
    ParticipantStatus,
    Session,
    SessionId,
    SessionNotFoundError,
    SessionProfile,
    SessionTopic,
    Step,
    StreamEvent,
    StreamKind,
    Summary,
    ToolCall,
    ToolResult,
    Turn,
    TurnAuthor,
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
    InboxRunContext,
    InboxRunTracker,
    InboxStatus,
    InboxStore,
    current_run_context,
    inbox_payload,
    item_to_user_input,
)
from hellen_runtime.workspace import (
    WorkspaceError,
    delete_workspace_file,
    list_workspace_directory,
    move_workspace_entry,
    read_workspace_file,
    write_workspace_file,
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
    item: InboxItem | None = None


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
        self,
        *,
        project: str | None = None,
        role: str | None = None,
        topic: str | None = None,
        pinned: bool | None = None,
    ) -> list[dict[str, object]]:
        if topic is not None or pinned is not None:
            try:
                sessions = await self._require_topic_store().list_sessions(
                    topic_id=topic,
                    pinned=pinned,
                )
            except (ArchiveSessionStoreError, ValueError) as error:
                raise self._topic_error(error) from error
        else:
            sessions = await self._runtime.list_sessions()
        if project is not None:
            sessions = tuple(item for item in sessions if item.project == project)
        if role is not None:
            sessions = tuple(item for item in sessions if item.role == role)
        return [_session_payload(item) for item in sessions]

    def _require_topic_store(self) -> ArchiveSessionStore:
        sessions = getattr(self._runtime, "sessions", None)
        log = getattr(sessions, "_log", None)
        store = getattr(log, "_store", None)
        if not isinstance(store, ArchiveSessionStore):
            raise SessionApiError(
                "session topics are unavailable",
                code="sessions_unavailable",
                status=503,
            )
        return store

    @staticmethod
    def _topic_error(error: Exception) -> SessionApiError:
        message = str(error)
        lower = message.lower()
        if "not found" in lower:
            if "session" in lower:
                return SessionApiError(message, code="session_not_found", status=404)
            return SessionApiError(message, code="topic_not_found", status=404)
        if "already exists" in lower or "duplicate" in lower:
            return SessionApiError(message, code="topic_conflict", status=409)
        if isinstance(error, ValueError):
            return SessionApiError(message, code="bad_request", status=400)
        return SessionApiError(message, code="topic_conflict", status=409)

    async def list_topics(self) -> dict[str, object]:
        try:
            topics = await self._require_topic_store().list_topics()
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        items = [_topic_payload(topic) for topic in topics]
        return {"topics": items, "count": len(items)}

    async def create_topic(self, payload: Mapping[str, object]) -> dict[str, object]:
        allowed = {
            "topic_id",
            "id",
            "title",
            "description",
            "icon",
            "color",
            "pinned",
            "pin_order",
            "order",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown topic fields: {sorted(unknown)}")
        if "topic_id" in payload and "id" in payload and payload["topic_id"] != payload["id"]:
            raise SessionApiError("topic_id and id differ")
        raw_topic_id = payload.get("topic_id", payload.get("id"))
        topic_id = (
            _parse_optional_topic_id(raw_topic_id, "topic_id") if raw_topic_id is not None else None
        )
        if topic_id is not None and topic_id.casefold() == "unsorted":
            raise SessionApiError("topic_id 'unsorted' is reserved")
        title = _required_str(payload.get("title"), "title")
        description = _optional_topic_text(payload, "description")
        icon = _optional_topic_text(payload, "icon")
        color = _optional_topic_text(payload, "color")
        pinned = _optional_bool(payload, "pinned", default=False)
        pin_order = _optional_non_negative_int(payload, "pin_order")
        order = _optional_non_negative_int(payload, "order")
        try:
            topic = await self._require_topic_store().create_topic(
                topic_id=topic_id,
                title=title,
                description=description,
                icon=icon,
                color=color,
                pinned=pinned,
                pin_order=pin_order,
                order=order,
            )
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _topic_payload(topic)

    async def get_topic(self, topic_id: str) -> dict[str, object]:
        key = _parse_topic_id(topic_id)
        try:
            topic = await self._require_topic_store().get_topic(key)
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        if topic is None:
            raise SessionApiError(
                f"topic {key!r} not found",
                code="topic_not_found",
                status=404,
            )
        return _topic_payload(topic)

    async def update_topic(
        self,
        topic_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        key = _parse_topic_id(topic_id)
        allowed = {"title", "description", "icon", "color", "pinned", "pin_order", "order"}
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown topic fields: {sorted(unknown)}")
        if not payload:
            raise SessionApiError("at least one topic field is required")
        kwargs: dict[str, Any] = {}
        if "title" in payload:
            kwargs["title"] = _required_str(payload.get("title"), "title")
        for field_name in ("description", "icon", "color"):
            if field_name in payload:
                value = payload[field_name]
                if value is not None and not isinstance(value, str):
                    raise SessionApiError(f"{field_name} must be a string or null")
                kwargs[field_name] = value
        if "pinned" in payload:
            value = payload["pinned"]
            if not isinstance(value, bool):
                raise SessionApiError("pinned must be a boolean")
            kwargs["pinned"] = value
        for field_name in ("pin_order", "order"):
            if field_name in payload:
                kwargs[field_name] = _optional_non_negative_int(payload, field_name)
        try:
            topic = await self._require_topic_store().update_topic(key, **kwargs)
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _topic_payload(topic)

    async def delete_topic(self, topic_id: str) -> dict[str, object]:
        key = _parse_topic_id(topic_id)
        try:
            topic = await self._require_topic_store().delete_topic(key)
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return {**_topic_payload(topic), "deleted": True}

    async def pin_topic(
        self,
        topic_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        key = _parse_topic_id(topic_id)
        body = payload or {}
        allowed = {"pin_order"}
        unknown = set(body) - allowed
        if unknown:
            raise SessionApiError(f"unknown topic pin fields: {sorted(unknown)}")
        pin_order = _optional_non_negative_int(body, "pin_order")
        try:
            topic = await self._require_topic_store().pin_topic(
                key,
                pin_order,
            )
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _topic_payload(topic)

    async def unpin_topic(self, topic_id: str) -> dict[str, object]:
        key = _parse_topic_id(topic_id)
        try:
            topic = await self._require_topic_store().unpin_topic(key)
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _topic_payload(topic)

    async def set_session_topic(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        unknown = set(payload) - {"topic_id"}
        if unknown:
            raise SessionApiError(f"unknown session topic fields: {sorted(unknown)}")
        if "topic_id" not in payload:
            raise SessionApiError("topic_id is required")
        raw_topic = payload["topic_id"]
        if raw_topic is None:
            normalized: str | None = None
        else:
            if not isinstance(raw_topic, str) or not raw_topic.strip():
                raise SessionApiError("topic_id must be a non-empty string, 'unsorted' or null")
            if raw_topic != raw_topic.strip():
                raise SessionApiError("topic_id must not have surrounding whitespace")
            normalized = raw_topic
        try:
            session = await self._require_topic_store().move_session(
                SessionId(session_id),
                normalized,
            )
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _session_payload(session)

    async def pin_session(
        self,
        session_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        unknown = set(body) - {"pin_order"}
        if unknown:
            raise SessionApiError(f"unknown session pin fields: {sorted(unknown)}")
        pin_order = _optional_non_negative_int(body, "pin_order")
        try:
            session = await self._require_topic_store().pin_session(
                SessionId(session_id),
                pin_order,
            )
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _session_payload(session)

    async def unpin_session(self, session_id: str) -> dict[str, object]:
        try:
            session = await self._require_topic_store().unpin_session(SessionId(session_id))
        except SessionApiError:
            raise
        except (ArchiveSessionStoreError, ValueError) as error:
            raise self._topic_error(error) from error
        return _session_payload(session)

    async def create(self, payload: dict[str, object]) -> dict[str, object]:
        role = _required_str(payload.get("role"), "role")
        raw_cwd = payload.get("cwd")
        if raw_cwd is None:
            cwd: str | None = None
        elif not isinstance(raw_cwd, str) or not raw_cwd.strip():
            raise SessionApiError("cwd must be a non-empty string or null")
        else:
            cwd = raw_cwd
        project = _optional_str(payload.get("project"), "project")
        context_mode = _context_mode(payload.get("context_mode"))
        budget = _budget(payload.get("budget"))
        approval_id = _optional_str(payload.get("approval_id"), "approval_id")
        parent_raw = _optional_str(payload.get("parent_session_id"), "parent_session_id")
        parent = SessionId(parent_raw) if parent_raw is not None else None
        profile = parse_profile(payload.get("profile"))
        raw_topic_id = payload.get("topic_id")
        topic_id: str | None = None
        if raw_topic_id is not None:
            if not isinstance(raw_topic_id, str) or not raw_topic_id.strip():
                raise SessionApiError("topic_id must be a non-empty string or null")
            if raw_topic_id != raw_topic_id.strip():
                raise SessionApiError("topic_id must not have surrounding whitespace")
            topic_id = raw_topic_id
            if topic_id.casefold() != "unsorted":
                try:
                    existing_topic = await self._require_topic_store().get_topic(topic_id)
                except SessionApiError:
                    raise
                except (ArchiveSessionStoreError, ValueError) as error:
                    raise self._topic_error(error) from error
                if existing_topic is None:
                    raise SessionApiError(
                        f"topic {topic_id!r} not found",
                        code="topic_not_found",
                        status=404,
                    )
        raw_participants = payload.get("participants")
        participant_templates: list[Participant] = []
        if raw_participants is not None:
            if not isinstance(raw_participants, list):
                raise SessionApiError("participants must be a list")
            seen_ids: set[str] = set()
            for item in raw_participants:
                if not isinstance(item, Mapping):
                    raise SessionApiError("participant must be an object")
                parsed = _parse_participant_payload(item, session_id=None)
                if parsed.participant_id in seen_ids:
                    raise SessionApiError(
                        f"duplicate participant_id {parsed.participant_id!r}",
                        code="participant_exists",
                        status=409,
                    )
                seen_ids.add(parsed.participant_id)
                participant_templates.append(parsed)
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
        if participant_templates:
            for template in participant_templates:
                participant = replace(template, session_id=SessionId(str(session.id)))
                try:
                    await self._runtime.append_participant(session.id, participant)
                except ArchiveSessionStoreError as error:
                    raise self._participant_error(error) from error
                except ValueError as error:
                    raise SessionApiError(str(error)) from error
            session = await self._runtime.sessions.session(SessionId(str(session.id)))
        if topic_id is not None:
            try:
                session = await self._require_topic_store().move_session(
                    SessionId(str(session.id)),
                    topic_id,
                )
            except SessionApiError:
                raise
            except (ArchiveSessionStoreError, ValueError) as error:
                raise self._topic_error(error) from error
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

    async def history(
        self,
        session_id: str,
        *,
        participant_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, object]:
        sid = SessionId(session_id)
        turns = await self._runtime.history(sid)
        session = await self._runtime.sessions.session(sid)
        turns = await self._filter_turns_for_participant(
            session_id,
            turns,
            participant_id,
            owner=owner,
        )
        return {
            "session_id": session_id,
            "profile": _profile_payload(session.profile),
            "turns": await self._turns_with_steps(sid, turns),
        }

    async def line(
        self,
        session_id: str,
        *,
        participant_id: str | None = None,
        owner: str | None = None,
    ) -> dict[str, object]:
        sid = SessionId(session_id)
        turns = await self._runtime.line(sid)
        tip = await self._runtime.line_tip(sid)
        session = await self._runtime.sessions.session(sid)
        turns = await self._filter_turns_for_participant(
            session_id,
            turns,
            participant_id,
            owner=owner,
        )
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

    async def _parse_summary_owner(
        self,
        session_id: str,
        raw_owner: object,
        *,
        require_active_agent: bool = False,
    ) -> DynOwner | None:
        if raw_owner is None:
            return None
        if not isinstance(raw_owner, str) or not raw_owner.strip():
            raise SessionApiError("owner must be shared or participant:<id>")
        if raw_owner != raw_owner.strip():
            raise SessionApiError("owner must be shared or participant:<id>")
        try:
            owner = DynOwner(raw_owner)
        except ValueError as error:
            raise SessionApiError("owner must be shared or participant:<id>") from error
        participant_id = owner.participant_id
        if participant_id is not None:
            await self._ensure_session(session_id)
            participant = await self._runtime.get_participant(
                SessionId(session_id),
                participant_id,
            )
            if participant is None:
                raise SessionApiError(
                    f"participant {participant_id!r} not found",
                    code="participant_not_found",
                    status=404,
                )
            if require_active_agent:
                if participant.kind is not ParticipantKind.AGENT:
                    raise SessionApiError(
                        f"participant {participant_id!r} is not an agent",
                        code="participant_not_agent",
                        status=400,
                    )
                if not participant.is_active:
                    raise SessionApiError(
                        f"participant {participant_id!r} is disabled",
                        code="participant_disabled",
                        status=400,
                    )
        return owner

    async def list_dyn_summaries(
        self,
        session_id: str,
        *,
        owner: str | None = None,
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        parsed_owner = await self._parse_summary_owner(session_id, owner)
        try:
            summaries = await self._runtime.summaries(
                SessionId(session_id),
                owner=parsed_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        payloads = [_dyn_summary_payload(summary) for summary in summaries]
        result: dict[str, object] = {
            "session_id": session_id,
            "summaries": payloads,
            "items": payloads,
        }
        if parsed_owner is not None:
            result["owner"] = str(parsed_owner)
        return result

    async def write_range_summary(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        allowed = {
            "start_turn_id",
            "end_turn_id",
            "start_turn",
            "end_turn",
            "owner",
            "text",
            "status",
            "supersedes",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown summary fields: {sorted(unknown)}")
        start_values: list[str] = []
        end_values: list[str] = []
        for key in ("start_turn_id", "start_turn"):
            if key in payload:
                start_values.append(_required_str(payload.get(key), key))
        for key in ("end_turn_id", "end_turn"):
            if key in payload:
                end_values.append(_required_str(payload.get(key), key))
        if not start_values or not end_values:
            raise SessionApiError("start_turn_id and end_turn_id are required")
        if len(set(start_values)) != 1:
            raise SessionApiError("start_turn_id and start_turn differ")
        if len(set(end_values)) != 1:
            raise SessionApiError("end_turn_id and end_turn differ")
        start_turn_id = start_values[0]
        end_turn_id = end_values[0]
        text = _required_str(payload.get("text"), "text")
        owner = await self._parse_summary_owner(
            session_id,
            payload.get("owner"),
            require_active_agent=True,
        )
        raw_status = payload.get("status", DynStatus.ACTIVE.value)
        try:
            status = DynStatus(str(raw_status))
        except ValueError as error:
            raise SessionApiError(
                f"status must be one of {', '.join(item.value for item in DynStatus)}"
            ) from error
        raw_supersedes = payload.get("supersedes")
        supersedes: str | None = None
        if raw_supersedes is not None:
            supersedes = _required_str(raw_supersedes, "supersedes")
            existing = await self._runtime.summaries(SessionId(session_id))
            target = next(
                (item for item in existing if str(item.id) == supersedes),
                None,
            )
            if target is None:
                raise SessionApiError(f"summary {supersedes!r} not found")
            resolved_owner = owner if owner is not None else DynOwner.SHARED
            if target.owner != resolved_owner:
                raise SessionApiError("summary cannot supersede a summary owned by another owner")
        try:
            summary = await self._runtime.write_summary(
                SessionId(session_id),
                start_turn_id=TurnId(start_turn_id),
                end_turn_id=TurnId(end_turn_id),
                text=text,
                status=status,
                supersedes=supersedes,
                owner=owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ValueError as error:
            raise SessionApiError(str(error), code="bad_request", status=400) from error
        summary_payload = _dyn_summary_payload(summary)
        return {
            **summary_payload,
            "session_id": session_id,
            "summary": summary_payload,
            "dyn_summary": summary_payload,
        }

    async def _resolve_compaction_owner(
        self,
        session_id: str,
        raw_owner: object,
    ) -> DynOwner:
        owner = await self._parse_summary_owner(
            session_id,
            raw_owner,
            require_active_agent=True,
        )
        return owner if owner is not None else DynOwner.SHARED

    async def create_compaction(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        allowed = {
            "prefix",
            "turn_ids",
            "owner",
            "status",
            "text",
            "supersedes",
            "sealed",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown compaction fields: {sorted(unknown)}")
        text = _required_str(payload.get("text"), "text")
        owner = await self._resolve_compaction_owner(session_id, payload.get("owner"))
        raw_status = payload.get("status", CompactionStatus.ACTIVE.value)
        try:
            status = CompactionStatus(str(raw_status))
        except ValueError as error:
            raise SessionApiError(
                f"status must be one of {', '.join(item.value for item in CompactionStatus)}"
            ) from error
        raw_sealed = payload.get("sealed", True)
        if not isinstance(raw_sealed, bool):
            raise SessionApiError("sealed must be a boolean")
        raw_prefix = payload.get("prefix", payload.get("turn_ids"))
        if (
            "prefix" in payload
            and "turn_ids" in payload
            and payload.get("prefix") != payload.get("turn_ids")
        ):
            raise SessionApiError("prefix and turn_ids differ")
        turn_ids: tuple[TurnId, ...] | None = None
        if raw_prefix is not None:
            if isinstance(raw_prefix, bool):
                raise SessionApiError("prefix must be a turn id list or positive integer")
            if isinstance(raw_prefix, int):
                if raw_prefix < 1:
                    raise SessionApiError("prefix count must be a positive integer")
                line_turns = await self._runtime.line(SessionId(session_id))
                owner_line = tuple(
                    turn
                    for turn in line_turns
                    if getattr(turn.owner, "is_shared", False) or turn.owner == owner
                )
                if raw_prefix > len(owner_line):
                    raise SessionApiError("compaction prefix exceeds owner-visible line")
                turn_ids = tuple(turn.id for turn in owner_line[:raw_prefix])
            elif isinstance(raw_prefix, list | tuple):
                if not raw_prefix:
                    raise SessionApiError("prefix must be non-empty")
                parsed_ids: list[TurnId] = []
                for item in raw_prefix:
                    if not isinstance(item, str) or not item.strip():
                        raise SessionApiError("prefix turn ids must be non-empty strings")
                    parsed_ids.append(TurnId(item))
                if len(set(parsed_ids)) != len(parsed_ids):
                    raise SessionApiError("prefix turn ids must be unique")
                turn_ids = tuple(parsed_ids)
            else:
                raise SessionApiError("prefix must be a turn id list or positive integer")
        raw_supersedes = payload.get("supersedes")
        supersedes: str | None = None
        if raw_supersedes is not None:
            supersedes = _required_str(raw_supersedes, "supersedes")
            existing = await self._runtime.compaction_checkpoints(SessionId(session_id))
            target = next(
                (item for item in existing if str(item.id) == supersedes),
                None,
            )
            if target is None:
                raise SessionApiError(f"compaction checkpoint {supersedes!r} not found")
            if target.owner != owner:
                raise SessionApiError(
                    "compaction checkpoint cannot supersede a checkpoint owned by another owner"
                )
        try:
            checkpoint = await self._runtime.create_compaction_checkpoint(
                SessionId(session_id),
                text,
                turn_ids=turn_ids,
                owner=owner,
                status=status,
                supersedes=supersedes,
                sealed=raw_sealed,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ValueError as error:
            raise SessionApiError(str(error), code="bad_request", status=400) from error
        result_payload = _compaction_payload(checkpoint)
        await self._emit(
            "session.compaction.created",
            {
                "session_id": session_id,
                "id": str(checkpoint.id),
                "owner": str(checkpoint.owner),
                "status": checkpoint.status.value,
                "sealed": checkpoint.sealed,
                "turn_ids": [str(turn_id) for turn_id in checkpoint.turn_ids],
                "tip": str(checkpoint.tip) if checkpoint.tip is not None else None,
                "source_hash": checkpoint.source_hash,
            },
        )
        return {
            **result_payload,
            "checkpoint": result_payload,
            "compaction": result_payload,
        }

    async def list_compactions(
        self,
        session_id: str,
        *,
        owner: str | None = None,
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        parsed_owner = await self._parse_summary_owner(session_id, owner)
        try:
            checkpoints = await self._runtime.compaction_checkpoints(
                SessionId(session_id),
                owner=parsed_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        payloads = [_compaction_payload(item) for item in checkpoints]
        result: dict[str, object] = {
            "session_id": session_id,
            "compactions": payloads,
            "checkpoints": payloads,
            "items": payloads,
        }
        if parsed_owner is not None:
            result["owner"] = str(parsed_owner)
        return result

    async def get_compaction(
        self,
        session_id: str,
        checkpoint_id: str,
        *,
        owner: str | None = None,
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        parsed_owner = await self._parse_summary_owner(session_id, owner)
        try:
            checkpoint = await self._runtime.get_compaction_checkpoint(
                SessionId(session_id),
                CompactionId(checkpoint_id),
                owner=parsed_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        if checkpoint is None:
            raise SessionApiError(
                f"compaction checkpoint {checkpoint_id!r} not found",
                code="compaction_not_found",
                status=404,
            )
        result_payload = _compaction_payload(checkpoint)
        return {
            **result_payload,
            "checkpoint": result_payload,
            "compaction": result_payload,
        }

    async def workspace_list(
        self,
        session_id: str,
        *,
        path: object = None,
    ) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        try:
            payload = list_workspace_directory(session.cwd, path)
        except WorkspaceError as error:
            raise SessionApiError(
                str(error),
                code=error.code,
                status=error.status,
            ) from error
        return {"session_id": session_id, **payload}

    async def workspace_file(
        self,
        session_id: str,
        *,
        path: object = None,
    ) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        try:
            payload = read_workspace_file(session.cwd, path)
        except WorkspaceError as error:
            raise SessionApiError(
                str(error),
                code=error.code,
                status=error.status,
            ) from error
        return {"session_id": session_id, **payload}

    async def workspace_write_file(
        self,
        session_id: str,
        *,
        path: object,
        payload: object,
    ) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        try:
            result = write_workspace_file(session.cwd, path, payload)
        except WorkspaceError as error:
            raise SessionApiError(
                str(error),
                code=error.code,
                status=error.status,
            ) from error
        return {"session_id": session_id, **result}

    async def workspace_delete_file(
        self,
        session_id: str,
        *,
        path: object = None,
    ) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        try:
            result = delete_workspace_file(session.cwd, path)
        except WorkspaceError as error:
            raise SessionApiError(
                str(error),
                code=error.code,
                status=error.status,
            ) from error
        return {"session_id": session_id, **result}

    async def workspace_move(
        self,
        session_id: str,
        payload: object,
    ) -> dict[str, object]:
        session = await self._runtime.sessions.session(SessionId(session_id))
        try:
            result = move_workspace_entry(session.cwd, payload)
        except WorkspaceError as error:
            raise SessionApiError(
                str(error),
                code=error.code,
                status=error.status,
            ) from error
        return {"session_id": session_id, **result}

    @staticmethod
    def _note_visible(note: Note, owner: DynOwner | None) -> bool:
        if owner is None:
            return note.owner.is_shared
        return note.owner.is_shared or note.owner == owner

    @staticmethod
    def _parse_note_owner_syntax(raw_owner: object) -> DynOwner | None:
        if raw_owner is None:
            return None
        if (
            not isinstance(raw_owner, str)
            or not raw_owner.strip()
            or raw_owner != raw_owner.strip()
        ):
            raise SessionApiError("owner must be shared or participant:<id>")
        try:
            return DynOwner(raw_owner)
        except ValueError as error:
            raise SessionApiError("owner must be shared or participant:<id>") from error

    async def _parse_note_owner(
        self,
        session_id: str,
        raw_owner: object,
    ) -> DynOwner | None:
        parsed = self._parse_note_owner_syntax(raw_owner)
        if parsed is None or parsed.is_shared:
            return parsed
        return await self._parse_summary_owner(
            session_id,
            raw_owner,
            require_active_agent=True,
        )

    @staticmethod
    def _parse_note_author(value: object) -> NoteAuthor:
        if isinstance(value, NoteAuthor):
            return value
        if not isinstance(value, str) or not value.strip():
            raise SessionApiError("author must be user or agent")
        try:
            return NoteAuthor(value.strip().lower())
        except ValueError as error:
            raise SessionApiError("author must be user or agent") from error

    @staticmethod
    def _note_payload(note: Note) -> dict[str, object]:
        updated_at = note.updated_at or note.created_at
        return {
            "id": str(note.id),
            "note_id": str(note.id),
            "session_id": str(note.session_id),
            "text": note.text,
            "author": note.author.value,
            "owner": str(note.owner),
            "participant_id": note.owner.participant_id,
            "visibility": note.owner.visibility,
            "supersedes": str(note.supersedes) if note.supersedes is not None else None,
            "created_at": note.created_at.isoformat(),
            "updated_at": updated_at.isoformat(),
        }

    async def _fetch_note(
        self,
        note_id: str,
        *,
        session_id: str | None = None,
    ) -> Note | None:
        if not isinstance(note_id, str) or not note_id.strip():
            raise SessionApiError("note_id must be a non-empty string")
        if session_id is not None:
            try:
                await self._ensure_session(session_id)
            except SessionNotFoundError as error:
                raise SessionApiError(
                    str(error),
                    code="session_not_found",
                    status=404,
                ) from error
            session_ids = [session_id]
        else:
            sessions = await self._runtime.list_sessions()
            session_ids = [str(item.id) for item in sessions]
        for sid in session_ids:
            try:
                note = await self._runtime.get_note(
                    SessionId(sid),
                    NoteId(note_id),
                )
            except SessionNotFoundError:
                continue
            if note is not None:
                return note
        return None

    async def _find_note(
        self,
        note_id: str,
        *,
        session_id: str | None = None,
        owner: DynOwner | None = None,
    ) -> Note | None:
        note = await self._fetch_note(note_id, session_id=session_id)
        if note is None:
            return None
        if not self._note_visible(note, owner):
            return None
        return note

    async def list_notes(
        self,
        session_id: str,
        *,
        owner: str | None = None,
        active_only: bool = True,
    ) -> dict[str, object]:
        self._parse_note_owner_syntax(owner)
        try:
            await self._ensure_session(session_id)
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        parsed_owner = await self._parse_note_owner(session_id, owner)
        try:
            notes = await self._runtime.notes(
                SessionId(session_id),
                owner=None,
                active_only=active_only,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ValueError as error:
            raise SessionApiError(str(error)) from error
        visible = [note for note in notes if self._note_visible(note, parsed_owner)]
        payloads = [self._note_payload(note) for note in visible]
        result: dict[str, object] = {
            "session_id": session_id,
            "notes": payloads,
            "items": payloads,
            "count": len(payloads),
            "active_only": active_only,
        }
        if parsed_owner is not None:
            result["owner"] = str(parsed_owner)
        return result

    async def get_note(
        self,
        note_id: str,
        *,
        owner: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, object]:
        self._parse_note_owner_syntax(owner)
        note = await self._fetch_note(note_id, session_id=session_id)
        if note is None:
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        owner_session = session_id if session_id is not None else str(note.session_id)
        parsed_owner = await self._parse_note_owner(owner_session, owner)
        if not self._note_visible(note, parsed_owner):
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        payload = self._note_payload(note)
        return {**payload, "note": payload, "item": payload}

    async def create_note(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        allowed = {"text", "author", "owner", "supersedes", "id", "note_id"}
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown note fields: {sorted(unknown)}")
        text = _required_str(payload.get("text"), "text")
        raw_author = payload.get("author", "user")
        author = self._parse_note_author(raw_author)
        raw_supersedes = payload.get("supersedes")
        supersedes = (
            _required_str(raw_supersedes, "supersedes") if raw_supersedes is not None else None
        )
        note_id = self._parse_note_id_alias(payload, ("id", "note_id"))
        try:
            await self._ensure_session(session_id)
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        parsed_owner = await self._parse_note_owner(session_id, payload.get("owner"))
        resolved_owner = parsed_owner if parsed_owner is not None else DynOwner.SHARED
        if supersedes is not None:
            target = await self._find_note(
                supersedes,
                session_id=session_id,
                owner=parsed_owner,
            )
            if target is None:
                raise SessionApiError(
                    f"note supersedes target {supersedes!r} not found",
                    code="note_not_found",
                    status=404,
                )
            if target.owner != resolved_owner:
                raise SessionApiError(
                    "note cannot supersede a note owned by another owner",
                    code="note_conflict",
                    status=409,
                )
        try:
            note = await self._runtime.create_note(
                SessionId(session_id),
                text,
                note_id=NoteId(note_id) if note_id is not None else None,
                author=author,
                supersedes=NoteId(supersedes) if supersedes is not None else None,
                owner=resolved_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ArchiveSessionStoreError as error:
            raise self._note_archive_error(error) from error
        except ValueError as error:
            raise SessionApiError(str(error)) from error
        note_payload = self._note_payload(note)
        await self._emit("session.note.created", dict(note_payload))
        return {**note_payload, "note": note_payload, "item": note_payload}

    async def update_note(
        self,
        note_id: str,
        payload: Mapping[str, object],
        *,
        owner_query: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, object]:
        allowed = {"text", "owner"}
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown note fields: {sorted(unknown)}")
        text = _required_str(payload.get("text"), "text")
        raw_owner = self._merge_note_owner(payload.get("owner"), owner_query)
        self._parse_note_owner_syntax(raw_owner)
        note = await self._fetch_note(note_id, session_id=session_id)
        if note is None:
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        owner_session = session_id if session_id is not None else str(note.session_id)
        parsed_owner = await self._parse_note_owner(owner_session, raw_owner)
        if not self._note_visible(note, parsed_owner):
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        if parsed_owner is not None and note.owner != parsed_owner:
            raise SessionApiError(
                "note belongs to another owner",
                code="note_conflict",
                status=409,
            )
        try:
            updated = await self._runtime.update_note(
                SessionId(str(note.session_id)),
                NoteId(str(note.id)),
                text,
                owner=parsed_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ArchiveSessionStoreError as error:
            raise self._note_archive_error(error) from error
        except ValueError as error:
            raise SessionApiError(str(error)) from error
        note_payload = self._note_payload(updated)
        await self._emit("session.note.updated", dict(note_payload))
        return {**note_payload, "note": note_payload, "item": note_payload}

    async def revise_note(
        self,
        note_id: str,
        payload: Mapping[str, object],
        *,
        owner_query: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, object]:
        allowed = {"text", "author", "owner", "new_id", "id", "note_id"}
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown note fields: {sorted(unknown)}")
        text = _required_str(payload.get("text"), "text")
        raw_author = payload.get("author")
        author = self._parse_note_author(raw_author) if raw_author is not None else None
        raw_owner = self._merge_note_owner(payload.get("owner"), owner_query)
        self._parse_note_owner_syntax(raw_owner)
        new_id = self._parse_note_id_alias(payload, ("new_id", "id", "note_id"))
        note = await self._fetch_note(note_id, session_id=session_id)
        if note is None:
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        owner_session = session_id if session_id is not None else str(note.session_id)
        parsed_owner = await self._parse_note_owner(owner_session, raw_owner)
        if not self._note_visible(note, parsed_owner):
            raise SessionApiError(
                f"note {note_id!r} not found",
                code="note_not_found",
                status=404,
            )
        if parsed_owner is not None and note.owner != parsed_owner:
            raise SessionApiError(
                "note belongs to another owner",
                code="note_conflict",
                status=409,
            )
        try:
            revised = await self._runtime.revise_note(
                SessionId(str(note.session_id)),
                NoteId(str(note.id)),
                text,
                new_id=NoteId(new_id) if new_id is not None else None,
                author=author,
                owner=parsed_owner,
            )
        except SessionNotFoundError as error:
            raise SessionApiError(
                str(error),
                code="session_not_found",
                status=404,
            ) from error
        except ArchiveSessionStoreError as error:
            raise self._note_archive_error(error) from error
        except KeyError as error:
            raise SessionApiError(
                str(error),
                code="note_not_found",
                status=404,
            ) from error
        except ValueError as error:
            if "belongs to another owner" in str(error):
                raise SessionApiError(
                    str(error),
                    code="note_conflict",
                    status=409,
                ) from error
            raise SessionApiError(str(error)) from error
        note_payload = self._note_payload(revised)
        await self._emit("session.note.revised", dict(note_payload))
        return {**note_payload, "note": note_payload, "item": note_payload}

    @staticmethod
    def _merge_note_owner(body_owner: object, query_owner: str | None) -> object:
        if body_owner is not None and query_owner is not None and body_owner != query_owner:
            raise SessionApiError("owner query and body disagree")
        return body_owner if body_owner is not None else query_owner

    @staticmethod
    def _parse_note_id_alias(
        payload: Mapping[str, object],
        keys: tuple[str, ...],
    ) -> str | None:
        values: list[str] = []
        for key in keys:
            if key not in payload or payload[key] is None:
                continue
            raw = payload[key]
            if not isinstance(raw, str) or not raw.strip():
                raise SessionApiError(f"{key} must be a non-empty string")
            values.append(raw.strip())
        if len(values) > 1 and any(value != values[0] for value in values[1:]):
            raise SessionApiError(f"{'/'.join(keys)} aliases disagree")
        return values[0] if values else None

    @staticmethod
    def _note_archive_error(error: ArchiveSessionStoreError) -> SessionApiError:
        message = str(error)
        if "already exists" in message:
            return SessionApiError(message, code="note_exists", status=409)
        if "another owner" in message:
            return SessionApiError(message, code="note_conflict", status=409)
        if "not found" in message:
            return SessionApiError(message, code="note_not_found", status=404)
        return SessionApiError(message, code="note_conflict", status=409)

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

    async def _resolve_agent_participant(
        self,
        session_id: str,
        participant_id: str,
    ) -> Participant:
        pid = participant_id.strip()
        if not pid or any(character.isspace() for character in pid):
            raise SessionApiError("participant_id must be a non-empty id")
        await self._ensure_session(session_id)
        participant = await self._runtime.get_participant(SessionId(session_id), pid)
        if participant is None:
            raise SessionApiError(
                f"participant {pid!r} not found",
                code="participant_not_found",
                status=404,
            )
        if participant.kind is not ParticipantKind.AGENT:
            raise SessionApiError(
                f"participant {pid!r} is not an agent",
                code="participant_not_agent",
                status=400,
            )
        if not participant.is_active:
            raise SessionApiError(
                f"participant {pid!r} is disabled",
                code="participant_disabled",
                status=403,
            )
        return participant

    async def _filter_turns_for_participant(
        self,
        session_id: str,
        turns: tuple[Turn, ...],
        participant_id: str | None,
        *,
        owner: str | None = None,
    ) -> tuple[Turn, ...]:
        if participant_id is not None and owner is not None:
            raise SessionApiError("participant_id and owner are mutually exclusive")
        if participant_id is None and owner is None:
            return turns
        wanted_owner: str | None = None
        if owner is not None:
            raw_owner = owner.strip()
            if not raw_owner:
                raise SessionApiError("owner must be non-empty")
            if raw_owner == "shared":
                wanted_owner = "shared"
            elif raw_owner.startswith("participant:"):
                pid = raw_owner[len("participant:") :].strip()
                if not pid or any(character.isspace() for character in pid):
                    raise SessionApiError("owner must be shared or participant:<id>")
                participant_id = pid
            else:
                raise SessionApiError("owner must be shared or participant:<id>")
        if participant_id is not None:
            pid = participant_id.strip()
            if not pid:
                raise SessionApiError("participant_id must be non-empty")
            await self._ensure_session(session_id)
            participant = await self._runtime.get_participant(SessionId(session_id), pid)
            if participant is None:
                raise SessionApiError(
                    f"participant {pid!r} not found",
                    code="participant_not_found",
                    status=404,
                )
            wanted_owner = f"participant:{pid}"
        visible: list[Turn] = []
        for turn in turns:
            turn_owner_raw = getattr(turn, "owner", None)
            turn_owner = str(getattr(turn_owner_raw, "value", turn_owner_raw or "shared"))
            if wanted_owner == "shared":
                if turn_owner == "shared":
                    visible.append(turn)
            elif turn_owner == "shared" or turn_owner == wanted_owner:
                visible.append(turn)
        return tuple(visible)

    def _begin_inbox_run(
        self,
        session_id: str,
        participant_id: str | None = None,
    ) -> str | None:
        if self._inbox_tracker is None:
            return None
        run_id = self._inbox_tracker.try_begin(session_id, participant_id)
        if run_id is None:
            raise SessionApiError(
                f"session {session_id!r} already has an active run",
                code="session_busy",
                status=409,
            )
        return run_id

    def _bind_inbox_run_context(
        self,
        session_id: str,
        participant_id: str | None,
        run_id: str | None,
    ) -> Token[InboxRunContext | None] | None:
        if run_id is None or self._inbox_tracker is None:
            return None
        context = self._inbox_tracker.active_context(session_id, participant_id)
        if context is None:
            return None
        return current_run_context.bind(context)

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

    @staticmethod
    def _participant_error(error: Exception) -> SessionApiError:
        message = str(error)
        if "already exists" in message:
            return SessionApiError(message, code="participant_exists", status=409)
        if "participant" in message and "not found" in message:
            return SessionApiError(message, code="participant_not_found", status=404)
        if "session" in message and "not found" in message:
            return SessionApiError(message, code="session_not_found", status=404)
        return SessionApiError(message, code="bad_request", status=400)

    async def list_participants(
        self,
        session_id: str,
        *,
        include_implicit: bool = True,
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        participants = await self._runtime.participants(
            SessionId(session_id),
            include_implicit_legacy=include_implicit,
        )
        explicit = await self._runtime.participants(
            SessionId(session_id),
            include_implicit_legacy=False,
        )
        explicit_ids = {item.participant_id for item in explicit}
        payloads = [
            _participant_payload(
                item,
                implicit=item.participant_id not in explicit_ids,
            )
            for item in participants
        ]
        by_id = {str(item["participant_id"]): item for item in payloads}
        return {
            "session_id": session_id,
            "participants": payloads,
            "items": payloads,
            "participants_by_id": by_id,
            "by_id": by_id,
        }

    async def get_participant(self, session_id: str, participant_id: str) -> dict[str, object]:
        await self._ensure_session(session_id)
        participant = await self._runtime.get_participant(
            SessionId(session_id),
            participant_id,
        )
        if participant is None:
            raise SessionApiError(
                f"participant {participant_id!r} not found",
                code="participant_not_found",
                status=404,
            )
        explicit = await self._runtime.participants(
            SessionId(session_id),
            include_implicit_legacy=False,
        )
        implicit = participant.participant_id not in {item.participant_id for item in explicit}
        payload = _participant_payload(participant, implicit=implicit)
        return {**payload, "participant": dict(payload)}

    async def add_participant(
        self,
        session_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        await self._ensure_session(session_id)
        participant = _parse_participant_payload(payload, session_id=session_id)
        try:
            added = await self._runtime.append_participant(
                SessionId(session_id),
                participant,
            )
        except ArchiveSessionStoreError as error:
            raise self._participant_error(error) from error
        except ValueError as error:
            raise SessionApiError(str(error)) from error
        response = _participant_payload(added, implicit=False)
        await self._emit(
            "session.participant_added",
            {"session_id": session_id, "participant": dict(response)},
        )
        return {**response, "participant": dict(response)}

    async def update_participant(
        self,
        session_id: str,
        participant_id: str,
        payload: Mapping[str, object],
        *,
        replace_all: bool = False,
    ) -> dict[str, object]:
        del replace_all
        await self._ensure_session(session_id)
        allowed = {"status", "metadata"}
        unknown = set(payload) - allowed
        if unknown:
            raise SessionApiError(f"unknown participant update fields: {sorted(unknown)}")
        raw_status = payload.get("status")
        if raw_status is not None:
            try:
                status = ParticipantStatus(str(raw_status))
            except ValueError as error:
                raise SessionApiError("status must be active|disabled") from error
        else:
            status = None
        metadata: dict[str, object] | None = None
        if "metadata" in payload:
            raw_metadata = payload.get("metadata")
            if not isinstance(raw_metadata, Mapping):
                raise SessionApiError("participant metadata must be an object")
            metadata = dict(raw_metadata)
        if status is None and metadata is None:
            raise SessionApiError("status is required")
        try:
            updated = await self._runtime.update_participant(
                SessionId(session_id),
                participant_id,
                status=status,
                metadata=metadata,
            )
        except ArchiveSessionStoreError as error:
            raise self._participant_error(error) from error
        except ValueError as error:
            raise SessionApiError(str(error)) from error
        response = _participant_payload(updated, implicit=False)
        await self._emit(
            "session.participant_updated",
            {"session_id": session_id, "participant": dict(response)},
        )
        return {**response, "participant": dict(response)}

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
            "participant_id",
            "target_participant_id",
            "owner",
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
        participant_id = parse_message_participant_selection(payload)
        owner_raw = payload.get("owner", "shared")
        if not isinstance(owner_raw, str) or (
            owner_raw != "shared"
            and not (
                owner_raw.startswith("participant:")
                and owner_raw[len("participant:") :].strip()
                and not any(character.isspace() for character in owner_raw[len("participant:") :])
            )
        ):
            raise SessionApiError("owner must be shared or participant:<id>")
        selected_participant = (
            await self._resolve_agent_participant(session_id, participant_id)
            if participant_id is not None
            else None
        )
        if owner_raw.startswith("participant:"):
            owner_pid = owner_raw[len("participant:") :]
            owner_participant = await self._resolve_agent_participant(session_id, owner_pid)
            if selected_participant is None:
                selected_participant = owner_participant
            elif selected_participant.participant_id != owner_participant.participant_id:
                raise SessionApiError("owner participant must match target participant")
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
                participant_id=selected_participant.participant_id
                if selected_participant is not None
                else None,
                target_participant_id=selected_participant.participant_id
                if selected_participant is not None
                else None,
                owner=owner_raw,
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
            return _user_input_stream_payload(session_id, event.step, event.item)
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
        participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> AsyncGenerator[StreamEvent | UserInputStreamEvent]:
        """Потоковый чат через AgentRuntime.stream с tool_loop/attachments/blocks."""
        final_turn: Turn | None = None
        loop = self._runtime.tool_loop
        generator_enabled = loop is not None and loop.description_generator is not None
        pending_tool_calls: list[StreamEvent] = []
        source = self._inbox_source
        await self._validate_blob_refs(attachments, blocks)
        if exchange_id is not None and participant_id is None:
            raise SessionApiError("exchange_id requires participant_id")
        await self._reconcile_inbox(session_id)
        run_id = self._begin_inbox_run(session_id, participant_id)
        acked = False
        delivery_queue = source.bind_delivery_queue(session_id) if source is not None else None
        runtime_stream = self._runtime.stream(
            SessionId(session_id),
            text,
            actor=Actor.USER,
            approval_id=approval_id,
            blocks=blocks,
            attachments=attachments,
            tool_loop=loop,
            participant_id=participant_id,
            exchange_id=exchange_id,
        )
        try:
            stream_done = False
            while not stream_done:
                emitted: list[StreamEvent | UserInputStreamEvent] = []
                context_token = self._bind_inbox_run_context(
                    session_id,
                    participant_id,
                    run_id,
                )
                try:
                    try:
                        event = await runtime_stream.__anext__()
                    except StopAsyncIteration:
                        stream_done = True
                        if delivery_queue is not None:
                            for delivered_batch in _drain_delivery_queue(delivery_queue):
                                for delivered_item in delivered_batch:
                                    emitted.append(
                                        UserInputStreamEvent(
                                            item_to_user_input(delivered_item),
                                            item=delivered_item,
                                        )
                                    )
                    else:
                        if delivery_queue is not None:
                            for delivered_batch in _drain_delivery_queue(delivery_queue):
                                for delivered_item in delivered_batch:
                                    emitted.append(
                                        UserInputStreamEvent(
                                            item_to_user_input(delivered_item),
                                            item=delivered_item,
                                        )
                                    )
                        if event.kind is StreamKind.DONE and event.turn is not None:
                            final_turn = event.turn
                            if not acked and run_id is not None:
                                archived_steps = await self._runtime.steps(
                                    SessionId(session_id),
                                    turn_id=final_turn.id,
                                )
                                await self._ack_inbox_steps(
                                    session_id,
                                    run_id,
                                    archived_steps,
                                )
                                acked = True
                        hold_event = False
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
                            hold_event = True
                        if not hold_event:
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
                                emitted.append(pending_tool_calls.pop(matched_index))
                            elif pending_tool_calls:
                                emitted.extend(pending_tool_calls)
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
                            emitted.append(event)
                finally:
                    if context_token is not None:
                        current_run_context.reset(context_token)
                for emitted_event in emitted:
                    yield emitted_event
        except ApprovalRequiredError as error:
            await self._emit(
                "approval.created",
                {"approval_id": error.approval_id, "session_id": session_id},
            )
            raise
        finally:
            close_stream = getattr(runtime_stream, "aclose", None)
            if callable(close_stream):
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await close_stream()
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

    async def regenerate(
        self,
        session_id: str,
        turn_id: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        body = payload or {}
        allowed = {
            "participant_id",
            "target_participant_id",
            "exchange_id",
            "approval_id",
        }
        unknown = set(body) - allowed
        if unknown:
            raise SessionApiError(f"unknown regenerate fields: {sorted(unknown)}")
        participant_id = parse_message_participant_selection(body)
        exchange_id = parse_message_exchange_id(body)
        approval_id = _optional_str(body.get("approval_id"), "approval_id")
        if exchange_id is not None and participant_id is None:
            raise SessionApiError("exchange_id requires participant_id")
        run_id = self._begin_inbox_run(session_id, participant_id)
        context_token = self._bind_inbox_run_context(session_id, participant_id, run_id)
        try:
            try:
                result = await self._runtime.regenerate(
                    SessionId(session_id),
                    TurnId(turn_id),
                    actor=Actor.USER,
                    approval_id=approval_id,
                    participant_id=participant_id,
                    exchange_id=exchange_id,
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
            response = _chat_result_payload(result, steps=agent_steps)
            await self._ack_inbox_steps(session_id, run_id, agent_steps)
        except BaseException:
            self._release_inbox_run(session_id, run_id)
            raise
        finally:
            try:
                if context_token is not None:
                    current_run_context.reset(context_token)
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
        return response

    async def send(self, session_id: str, payload: dict[str, object]) -> dict[str, object]:
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SessionApiError("text is required")
        approval_id = _optional_str(payload.get("approval_id"), "approval_id")
        attachments = parse_attachments(payload.get("attachments"))
        blocks = parse_blocks(payload.get("blocks"))
        participant_id = parse_message_participant_selection(payload)
        exchange_id = parse_message_exchange_id(payload)
        await self._validate_blob_refs(attachments, blocks)
        if exchange_id is not None and participant_id is None:
            raise SessionApiError("exchange_id requires participant_id")
        await self._reconcile_inbox(session_id)
        run_id = self._begin_inbox_run(session_id, participant_id)
        context_token = self._bind_inbox_run_context(session_id, participant_id, run_id)
        try:
            try:
                result = await self._runtime.send(
                    SessionId(session_id),
                    text,
                    actor=Actor.USER,
                    approval_id=approval_id,
                    blocks=blocks,
                    attachments=attachments,
                    participant_id=participant_id,
                    exchange_id=exchange_id,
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
            try:
                if context_token is not None:
                    current_run_context.reset(context_token)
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
        "archive_policy",
    }
)


def parse_message_participant_selection(payload: Mapping[str, object]) -> str | None:
    raw_participant = payload.get("participant_id")
    raw_target = payload.get("target_participant_id")

    def _parse(raw: object, name: str) -> str | None:
        if raw is None:
            return None
        if not isinstance(raw, str) or not raw.strip():
            raise SessionApiError(f"{name} must be a non-empty string")
        value = raw.strip()
        if value != raw or any(character.isspace() for character in value):
            raise SessionApiError(f"{name} must not contain whitespace")
        return value

    participant_id = _parse(raw_participant, "participant_id")
    target_id = _parse(raw_target, "target_participant_id")
    if participant_id is not None and target_id is not None and participant_id != target_id:
        raise SessionApiError("participant_id and target_participant_id differ")
    return participant_id if participant_id is not None else target_id


def parse_message_exchange_id(payload: Mapping[str, object]) -> str | None:
    raw = payload.get("exchange_id")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise SessionApiError("exchange_id must be a non-empty string")
    value = raw.strip()
    if value != raw or any(character.isspace() for character in value):
        raise SessionApiError("exchange_id must not contain whitespace")
    return value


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
    raw_policy = raw.get("archive_policy")
    archive_policy: ArchiveAccessPolicy | None = None
    if raw_policy is not None:
        if not isinstance(raw_policy, dict):
            raise SessionApiError("profile archive_policy must be an object or null")
        try:
            archive_policy = ArchiveAccessPolicy.from_dict(raw_policy)
        except (TypeError, ValueError) as error:
            raise SessionApiError(f"invalid profile archive_policy: {error}") from error
    try:
        return SessionProfile(
            tools=tools,
            capabilities=capabilities,
            context_limit=context_limit,
            architecture=architecture,
            workspace_scope=workspace_scope,
            max_depth=max_depth,
            archive_policy=archive_policy,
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
    payload: dict[str, object] = {
        "tools": list(profile.tools),
        "capabilities": list(profile.capabilities),
        "context_limit": profile.context_limit,
        "architecture": profile.architecture,
        "workspace_scope": profile.workspace_scope,
        "max_depth": profile.max_depth,
    }
    if profile.archive_policy is not None:
        payload["archive_policy"] = profile.archive_policy.to_dict()
    return payload


def _archive_policy_dict(profile: SessionProfile | None) -> dict[str, object] | None:
    if profile is None or profile.archive_policy is None:
        return None
    return profile.archive_policy.to_dict()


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


def _parse_participant_payload(
    payload: Mapping[str, object],
    *,
    session_id: str | None,
) -> Participant:
    allowed = {
        "participant_id",
        "id",
        "session_id",
        "kind",
        "display_name",
        "role_id",
        "profile_key",
        "status",
        "metadata",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise SessionApiError(f"unknown participant fields: {sorted(unknown)}")
    if "session_id" in payload:
        raw_session = payload.get("session_id")
        if session_id is None:
            raise SessionApiError("session_id is not allowed in participants list")
        if raw_session != session_id:
            raise SessionApiError("session_id does not match path")
    participant_id_raw = payload.get("participant_id", payload.get("id"))
    if (
        "participant_id" in payload
        and "id" in payload
        and payload["participant_id"] != payload["id"]
    ):
        raise SessionApiError("participant_id and id differ")
    participant_id = _required_str(participant_id_raw, "participant_id")
    kind_raw = payload.get("kind")
    if not isinstance(kind_raw, str) or not kind_raw.strip():
        raise SessionApiError("kind is required")
    try:
        kind = ParticipantKind(kind_raw)
    except ValueError as error:
        raise SessionApiError("kind must be user|agent") from error
    display_name = _required_str(payload.get("display_name"), "display_name")
    role_id = _optional_str(payload.get("role_id"), "role_id")
    profile_key = _optional_str(payload.get("profile_key"), "profile_key")
    raw_status = payload.get("status", ParticipantStatus.ACTIVE.value)
    try:
        status = ParticipantStatus(str(raw_status))
    except ValueError as error:
        raise SessionApiError("status must be active|disabled") from error
    raw_metadata = payload.get("metadata")
    if raw_metadata is None:
        metadata: dict[str, object] = {}
    elif not isinstance(raw_metadata, Mapping):
        raise SessionApiError("participant metadata must be an object")
    else:
        metadata = dict(raw_metadata)
    try:
        return Participant(
            participant_id=participant_id,
            session_id=SessionId(session_id or "__pending__"),
            kind=kind,
            display_name=display_name,
            role_id=role_id,
            profile_key=profile_key,
            status=status,
            metadata=metadata,
        )
    except ValueError as error:
        raise SessionApiError(f"invalid participant: {error}") from error


def _participant_payload(
    participant: Participant,
    *,
    implicit: bool = False,
) -> dict[str, object]:
    return {
        "participant_id": participant.participant_id,
        "id": participant.participant_id,
        "session_id": str(participant.session_id),
        "kind": participant.kind.value,
        "display_name": participant.display_name,
        "role_id": participant.role_id,
        "profile_key": participant.profile_key,
        "status": participant.status.value,
        "is_active": participant.is_active,
        "implicit": implicit,
        "metadata": dict(participant.metadata),
    }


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
        "participants": [_participant_payload(participant) for participant in session.participants],
        "topic_id": str(session.topic_id) if session.topic_id is not None else None,
        "pinned": bool(session.pinned),
        "pin_order": session.pin_order,
        "archive_policy": _archive_policy_dict(session.profile),
    }


def _topic_payload(topic: SessionTopic) -> dict[str, object]:
    updated_at = topic.updated_at if topic.updated_at is not None else topic.created_at
    return {
        "id": str(topic.id),
        "topic_id": str(topic.id),
        "title": topic.title,
        "description": topic.description,
        "icon": topic.icon,
        "color": topic.color,
        "pinned": bool(topic.pinned),
        "pin_order": topic.pin_order,
        "order": topic.order,
        "created_at": topic.created_at.isoformat(),
        "updated_at": updated_at.isoformat(),
    }


def _parse_topic_id(value: object, name: str = "topic_id") -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionApiError(f"{name} must be a non-empty string")
    if value != value.strip() or any(character.isspace() for character in value):
        raise SessionApiError(f"{name} must not contain whitespace or surrounding spaces")
    return value


def _parse_optional_topic_id(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _parse_topic_id(value, name)


def _optional_bool(
    payload: Mapping[str, object],
    name: str,
    *,
    default: bool,
) -> bool:
    if name not in payload:
        return default
    value = payload[name]
    if not isinstance(value, bool):
        raise SessionApiError(f"{name} must be a boolean")
    return value


def _optional_non_negative_int(
    payload: Mapping[str, object],
    name: str,
) -> int | None:
    if name not in payload or payload[name] is None:
        return None
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SessionApiError(f"{name} must be a non-negative integer or null")
    return value


def _optional_topic_text(payload: Mapping[str, object], name: str) -> str | None:
    if name not in payload or payload[name] is None:
        return None
    value = payload[name]
    if not isinstance(value, str):
        raise SessionApiError(f"{name} must be a string or null")
    return value


def _turn_payload(
    turn: Turn,
    *,
    steps: tuple[Step, ...] = (),
) -> dict[str, object]:
    default_kind = "user_message" if turn.author is TurnAuthor.USER else "agent_run"
    raw_kind = getattr(turn, "kind", None)
    kind = str(getattr(raw_kind, "value", raw_kind or default_kind))
    raw_owner = getattr(turn, "owner", None)
    owner = str(getattr(raw_owner, "value", raw_owner or "shared"))
    sender = getattr(turn, "sender_participant_id", None)
    if sender is None:
        sender = "user" if turn.author is TurnAuthor.USER else "agent"
    target = getattr(turn, "target_participant_id", None)
    exchange_id = getattr(turn, "exchange_id", None)
    raw_status = getattr(turn, "status", None)
    status = str(getattr(raw_status, "value", raw_status or "complete"))
    raw_finish = getattr(turn, "finish_reason", None)
    finish_reason = None if raw_finish is None else str(getattr(raw_finish, "value", raw_finish))
    raw_error_code = getattr(turn, "error_code", None)
    error_code = None if raw_error_code is None else str(raw_error_code)
    return {
        "id": str(turn.id),
        "session_id": str(turn.session_id),
        "author": turn.author.value,
        "kind": kind,
        "owner": owner,
        "sender_participant_id": str(sender),
        "target_participant_id": target,
        "exchange_id": exchange_id,
        "status": status,
        "finish_reason": finish_reason,
        "error_code": error_code,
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


def _compaction_payload(checkpoint: CompactionCheckpoint) -> dict[str, object]:
    snapshot_payload: dict[str, object] = {
        "line_hash": checkpoint.snapshot.line_hash,
        "context_mode": checkpoint.snapshot.context_mode.value,
        "tip": (str(checkpoint.snapshot.tip) if checkpoint.snapshot.tip is not None else None),
        "frame_id": checkpoint.snapshot.frame_id,
    }
    return {
        "id": str(checkpoint.id),
        "checkpoint_id": str(checkpoint.id),
        "session_id": str(checkpoint.session_id),
        "owner": str(checkpoint.owner),
        "participant_id": checkpoint.owner.participant_id,
        "status": checkpoint.status.value,
        "sealed": checkpoint.sealed,
        "is_sealed": checkpoint.is_sealed,
        "read_only": checkpoint.read_only,
        "turn_ids": [str(turn_id) for turn_id in checkpoint.turn_ids],
        "snapshot": snapshot_payload,
        "source_hash": checkpoint.source_hash,
        "text": checkpoint.text,
        "tip": str(checkpoint.tip) if checkpoint.tip is not None else None,
        "context_mode": (
            checkpoint.context_mode.value if checkpoint.context_mode is not None else None
        ),
        "supersedes": (str(checkpoint.supersedes) if checkpoint.supersedes is not None else None),
        "created_at": checkpoint.created_at.isoformat(),
    }


def _dyn_summary_payload(summary: DynTurn) -> dict[str, object]:
    return {
        "id": str(summary.id),
        "dyn_id": str(summary.id),
        "session_id": str(summary.session_id),
        "static_turn_id": str(summary.static_turn_id),
        "start_turn_id": str(summary.start_turn),
        "end_turn_id": str(summary.end_turn),
        "covers_from": summary.covers_from,
        "covers_to": summary.covers_to,
        "text": summary.text,
        "author": summary.author.value,
        "status": summary.status.value,
        "owner": str(summary.owner),
        "participant_id": summary.owner.participant_id,
        "supersedes": str(summary.supersedes) if summary.supersedes is not None else None,
        "dyn_parent": str(summary.dyn_parent) if summary.dyn_parent is not None else None,
        "is_range": summary.is_range,
        "applicable": summary.applicable,
        "created_at": summary.created_at.isoformat(),
    }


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
    item: InboxItem | None = None,
) -> dict[str, object]:
    step_payload = _step_payload(step)
    payload: dict[str, object] = {
        **step_payload,
        "type": "message.user_input",
        "session_id": session_id,
        "status": step.status.value,
        "step": dict(step_payload),
        "user_input": dict(step_payload),
    }
    if item is not None:
        payload.update(
            {
                "owner": item.owner,
                "participant_id": item.participant_id,
                "target_participant_id": item.target_participant_id,
                "target": item.target_participant_id,
            }
        )
    return payload


def stream_event_payload(
    session_id: str,
    event: StreamEvent | UserInputStreamEvent,
    *,
    description: str | None = None,
    description_source: str | None = None,
) -> dict[str, object]:
    """JSON payload для SSE-событий streaming chat."""
    if isinstance(event, UserInputStreamEvent):
        return _user_input_stream_payload(session_id, event.step, event.item)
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
    "parse_message_exchange_id",
    "parse_message_participant_selection",
    "parse_profile",
    "stream_event_payload",
]
