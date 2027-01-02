"""In-memory runtime agents API over harness AgentRuntime/AgentOrchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    AgentResult,
    AgentStatus,
    AgentWaitOutcome,
    AgentWaitResult,
    ArchiveAccessPolicy,
    ReviewReport,
    ReviewRequest,
    Session,
    SessionId,
    SessionNotFoundError,
    SessionProfile,
)
from hellen_harness.psi.contracts.beta import AgentStore
from hellen_harness.psi.core import AgentRuntime

from hellen_runtime.events import RuntimeEventBus, Subscription
from hellen_runtime.inbox import InboxStatus, InboxStore

MAX_WAIT_SECONDS = 60.0
DEFAULT_WAIT_SECONDS = 30.0
_PENDING_STATUSES = frozenset({AgentStatus.STARTING, AgentStatus.RUNNING, AgentStatus.WAITING})
_TERMINAL_STATUSES = frozenset({AgentStatus.DONE, AgentStatus.FAILED, AgentStatus.STOPPED})


def wait_metadata() -> dict[str, object]:
    """Safe metadata describing interruptible wait support."""
    return {
        "interruptible": True,
        "wake_on_input": True,
        "legacy_compatible": True,
        "outcomes": ["completed", "timeout", "interrupted"],
        "default_wait_seconds": DEFAULT_WAIT_SECONDS,
        "max_wait_seconds": MAX_WAIT_SECONDS,
        "wake_source": "parent_session_inbox",
    }


class AgentApiError(Exception):
    code = "agent_error"
    http_status = 400

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


class AgentNotFoundError(AgentApiError):
    code = "agent_not_found"
    http_status = 404


class AgentBusyError(AgentApiError):
    code = "agent_busy"
    http_status = 409


class AgentStoppedError(AgentApiError):
    code = "agent_stopped"
    http_status = 409


class AgentScopeError(AgentApiError):
    code = "policy_denied"
    http_status = 403


@dataclass(slots=True)
class AgentRecord:
    agent_id: str
    session_id: SessionId
    parent_session_id: SessionId
    role_id: str
    kind: AgentKind
    profile: SessionProfile | None
    project: str | None
    cwd: str | None
    timeout_sec: float | None = None
    status: AgentStatus = AgentStatus.STARTING
    result: AgentResult | None = None
    report: ReviewReport | None = None
    inbox: list[dict[str, object]] = field(default_factory=list)
    send_task: asyncio.Task[None] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AgentService:
    """Registry/control surface over orchestrator + optional archive AgentStore."""

    def __init__(
        self,
        runtime: AgentRuntime,
        event_bus: RuntimeEventBus | None = None,
        store: AgentStore | None = None,
        inbox_store: InboxStore | None = None,
    ) -> None:
        self._runtime = runtime
        self._events = event_bus
        self._store = store
        self._inbox_store = inbox_store
        self._records: dict[str, AgentRecord] = {}
        self._seen_wake_inputs: dict[str, set[str]] = {}

    def metadata(self) -> dict[str, object]:
        return {"wait": wait_metadata()}

    async def load(self) -> None:
        """Загрузить checkpoint'ы при старте; stale running → stopped."""
        if self._store is None:
            return
        for data in await self._store.list_agents():
            record = _record_from_data(data)
            if record.status in {AgentStatus.STARTING, AgentStatus.RUNNING, AgentStatus.WAITING}:
                record.status = AgentStatus.STOPPED
                if record.result is None:
                    record.result = AgentResult(
                        agent_id=record.agent_id,
                        session_id=record.session_id,
                        status=AgentStatus.STOPPED,
                        error="interrupted after runtime restart",
                    )
                    payload = _result_payload(record.result)
                    if payload is not None and payload not in record.inbox:
                        record.inbox.append(payload)
                await self._persist(record)
            self._records[record.agent_id] = record

    async def _persist(self, record: AgentRecord) -> None:
        if self._store is None:
            return
        saved = await self._store.save_agent(_record_data(record))
        record.created_at = saved.created_at
        record.updated_at = saved.updated_at

    async def _emit(self, event_type: str, data: dict[str, object]) -> None:
        if self._events is not None:
            await self._events.publish(event_type, data)

    async def list_agents(self, *, project: str | None = None) -> list[dict[str, object]]:
        records = list(self._records.values())
        if project is not None:
            records = [record for record in records if record.project == project]
        for record in records:
            await self._refresh(record)
        return [self._payload(record) for record in records]

    async def get(self, agent_id: str) -> dict[str, object]:
        record = await self._get(agent_id)
        await self._refresh(record)
        return self._payload(record)

    async def inbox(self, agent_id: str) -> dict[str, object]:
        record = await self._get(agent_id)
        await self._refresh(record)
        items = list(record.inbox)
        return {
            "agent_id": record.agent_id,
            "inbox": items,
            "messages": items,
            "result": _result_payload(record.result),
            "report": _report_payload(record.report),
            "wait": wait_metadata(),
            "created_at": None if record.created_at is None else record.created_at.isoformat(),
            "updated_at": None if record.updated_at is None else record.updated_at.isoformat(),
        }

    async def create(self, payload: dict[str, object]) -> dict[str, object]:
        mode_raw = payload.get("mode")
        try:
            kind = AgentKind(str(mode_raw))
        except ValueError as error:
            raise AgentApiError("mode must be subagent|long_lived|reviewer") from error
        role_id = str(payload.get("role") or payload.get("role_id") or "").strip()
        if not role_id:
            raise AgentApiError("role is required")
        parent = await self._parent_session(payload.get("parent_session_id"))
        profile = _parse_profile(payload.get("profile"))
        project, cwd = _validate_scope(
            parent,
            project=_optional_str(payload.get("project"), "project"),
            cwd=_optional_str(payload.get("cwd"), "cwd"),
        )
        task_raw = payload.get("task")
        if task_raw is not None and not isinstance(task_raw, str):
            raise AgentApiError("task must be a string")
        task = task_raw if isinstance(task_raw, str) else ""
        timeout_sec = _optional_float(payload.get("timeout_sec"), "timeout_sec")
        if timeout_sec is not None and timeout_sec <= 0:
            raise AgentApiError("timeout_sec must be positive")

        if kind is AgentKind.REVIEWER:
            return await self._create_reviewer(
                parent=parent,
                role_id=role_id,
                payload=payload,
                profile=profile,
                project=project,
                cwd=cwd,
                timeout_sec=timeout_sec,
                task=task,
            )
        if kind is AgentKind.SUBAGENT:
            if not task.strip():
                raise AgentApiError("task is required for subagent")
            result = await self._runtime.spawn_agent(
                parent.id,
                role_id,
                task,
                profile=profile,
            )
            record = self._record_from_result(
                result,
                parent=parent,
                role_id=role_id,
                kind=kind,
                profile=profile,
                project=project,
                cwd=cwd,
                timeout_sec=timeout_sec,
            )
            await self._record_result(record, result)
            self._records[record.agent_id] = record
            await self._emit("agent.created", self._payload(record))
            return self._payload(record)

        handle = await self._runtime.start_agent(
            parent.id,
            role_id,
            task,
            profile=profile,
        )
        record = AgentRecord(
            agent_id=handle.agent_id,
            session_id=handle.session_id,
            parent_session_id=handle.parent_session_id,
            role_id=role_id,
            kind=kind,
            profile=handle.profile or profile,
            project=project,
            cwd=cwd,
            timeout_sec=timeout_sec,
            status=self._runtime.agent_status(handle.agent_id),
        )
        self._records[record.agent_id] = record
        await self._persist(record)
        await self._emit("agent.created", self._payload(record))
        return self._payload(record)

    async def send(self, agent_id: str, payload: dict[str, object]) -> dict[str, object]:
        record = await self._get(agent_id)
        await self._refresh(record)
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise AgentApiError("text is required")
        if record.send_task is not None and not record.send_task.done():
            raise AgentBusyError("agent is busy")
        if record.status in {AgentStatus.STARTING, AgentStatus.RUNNING}:
            raise AgentBusyError("agent is busy")
        if record.status is AgentStatus.STOPPED:
            raise AgentStoppedError("agent is stopped")
        record.status = AgentStatus.RUNNING
        await self._persist(record)
        await self._emit("agent.status", {"agent_id": record.agent_id, "status": "running"})
        record.send_task = asyncio.create_task(self._send_background(record, text))
        return {
            "agent_id": record.agent_id,
            "status": "accepted",
            "pending": True,
        }

    async def wait(
        self, agent_id: str, payload: dict[str, object]
    ) -> tuple[int, dict[str, object]]:
        record = await self._get(agent_id)
        interruptible, wake_on_input = _wait_mode(payload)
        timeout_s = _timeout_seconds(payload)
        if not interruptible:
            return await self._legacy_wait(record, timeout_s)
        return await self._interruptible_wait(
            record,
            timeout_s,
            wake_on_input=wake_on_input,
        )

    async def _legacy_wait(
        self,
        record: AgentRecord,
        timeout_s: float,
    ) -> tuple[int, dict[str, object]]:
        try:
            result = await self._runtime.wait_agent(record.agent_id, timeout_s=timeout_s)
        except KeyError:
            if record.result is not None:
                return 200, {
                    "agent_id": record.agent_id,
                    "status": record.status.value,
                    "pending": False,
                    "result": _result_payload(record.result),
                }
            return 202, {
                "agent_id": record.agent_id,
                "status": record.status.value,
                "pending": True,
            }
        if result is None:
            await self._refresh(record)
            return 202, {
                "agent_id": record.agent_id,
                "status": record.status.value,
                "pending": True,
            }
        await self._record_result(record, result)
        return 200, {
            "agent_id": record.agent_id,
            "status": record.status.value,
            "pending": False,
            "result": _result_payload(result),
        }

    async def _interruptible_wait(
        self,
        record: AgentRecord,
        timeout_s: float,
        *,
        wake_on_input: bool,
    ) -> tuple[int, dict[str, object]]:
        if record.status in _TERMINAL_STATUSES and record.result is not None:
            response = _interruptible_wait_response(
                record,
                AgentWaitOutcome.COMPLETED,
                record.status,
                record.result,
                wake_on_input=wake_on_input,
            )
            await self._emit_wait(record, response)
            return 200, response

        wake_event: asyncio.Event | None = None
        subscription: Subscription | None = None
        listener: asyncio.Task[None] | None = None
        if wake_on_input:
            (
                wake_event,
                subscription,
                listener,
            ) = await self._start_input_wake(record)
        try:
            try:
                wait_result = await self._runtime_wait_interruptible(
                    record,
                    timeout_s,
                    wake_event,
                )
            except KeyError:
                if record.result is not None:
                    response = _interruptible_wait_response(
                        record,
                        AgentWaitOutcome.COMPLETED,
                        record.status,
                        record.result,
                        wake_on_input=wake_on_input,
                    )
                    await self._emit_wait(record, response)
                    return 200, response
                response = _interruptible_wait_response(
                    record,
                    AgentWaitOutcome.TIMEOUT,
                    record.status,
                    None,
                    wake_on_input=wake_on_input,
                )
                await self._emit_wait(record, response)
                return 202, response
        finally:
            await self._stop_input_wake(
                self._events,
                subscription,
                listener,
            )

        outcome = wait_result.outcome
        result = wait_result.result
        if outcome is AgentWaitOutcome.COMPLETED:
            if result is None:
                result = record.result
            if result is not None:
                await self._record_result(record, result)
            else:
                await self._refresh(record)
            status = record.status
            response = _interruptible_wait_response(
                record,
                AgentWaitOutcome.COMPLETED,
                status,
                result,
                wake_on_input=wake_on_input,
            )
            await self._emit_wait(record, response)
            return 200, response
        if outcome is AgentWaitOutcome.INTERRUPTED:
            status = wait_result.status
            if status is not None:
                record.status = status
            response = _interruptible_wait_response(
                record,
                AgentWaitOutcome.INTERRUPTED,
                status or record.status,
                None,
                wake_on_input=wake_on_input,
            )
            await self._emit_wait(record, response)
            return 202, response
        await self._refresh(record)
        if record.result is not None and record.status in _TERMINAL_STATUSES:
            response = _interruptible_wait_response(
                record,
                AgentWaitOutcome.COMPLETED,
                record.status,
                record.result,
                wake_on_input=wake_on_input,
            )
            await self._emit_wait(record, response)
            return 200, response
        status = wait_result.status or record.status
        response = _interruptible_wait_response(
            record,
            AgentWaitOutcome.TIMEOUT,
            status,
            None,
            wake_on_input=wake_on_input,
        )
        await self._emit_wait(record, response)
        return 202, response

    async def _runtime_wait_interruptible(
        self,
        record: AgentRecord,
        timeout_s: float,
        wake_event: asyncio.Event | None,
    ) -> AgentWaitResult:
        runtime = self._runtime
        for name in ("wait_agent_interruptible", "wait_interruptible"):
            method = getattr(runtime, name, None)
            if not callable(method):
                continue
            try:
                raw = method(
                    record.agent_id,
                    timeout_s=timeout_s,
                    wake_event=wake_event,
                )
            except TypeError:
                raw = method(record.agent_id, timeout_s=timeout_s)
            if inspect.isawaitable(raw):
                raw = await raw
            return self._coerce_wait_result(record, raw)
        return await self._fallback_interruptible_wait(record, timeout_s, wake_event)

    def _coerce_wait_result(
        self,
        record: AgentRecord,
        raw: object,
    ) -> AgentWaitResult:
        if isinstance(raw, AgentWaitResult):
            return raw
        if isinstance(raw, AgentResult):
            return AgentWaitResult(
                outcome=AgentWaitOutcome.COMPLETED,
                status=raw.status,
                result=raw,
                agent_id=record.agent_id,
            )
        outcome = getattr(raw, "outcome", None)
        status = getattr(raw, "status", None)
        result = getattr(raw, "result", None)
        if outcome is not None:
            try:
                parsed_outcome = (
                    outcome
                    if isinstance(outcome, AgentWaitOutcome)
                    else AgentWaitOutcome(str(outcome))
                )
                parsed_status = (
                    status
                    if isinstance(status, AgentStatus)
                    else AgentStatus(str(status))
                    if status is not None
                    else self._agent_status(record)
                )
            except ValueError as error:
                raise AgentApiError("invalid agent wait result") from error
            return AgentWaitResult(
                outcome=parsed_outcome,
                status=parsed_status,
                result=result if isinstance(result, AgentResult) else None,
                agent_id=record.agent_id,
            )
        if raw is None:
            return AgentWaitResult(
                outcome=AgentWaitOutcome.TIMEOUT,
                status=self._agent_status(record),
                result=None,
                agent_id=record.agent_id,
            )
        raise AgentApiError("invalid agent wait result")

    async def _fallback_interruptible_wait(
        self,
        record: AgentRecord,
        timeout_s: float,
        wake_event: asyncio.Event | None,
    ) -> AgentWaitResult:
        runtime = self._runtime

        async def call_legacy() -> object:
            method = getattr(runtime, "wait_agent", None)
            if not callable(method):
                raise AgentApiError("agent runtime does not support wait")
            raw = method(record.agent_id, timeout_s=timeout_s)
            if inspect.isawaitable(raw):
                raw = await raw
            return raw

        if wake_event is None:
            raw = await call_legacy()
            if raw is None:
                return AgentWaitResult(
                    outcome=AgentWaitOutcome.TIMEOUT,
                    status=self._agent_status(record),
                    result=None,
                    agent_id=record.agent_id,
                )
            if isinstance(raw, AgentResult):
                return AgentWaitResult(
                    outcome=AgentWaitOutcome.COMPLETED,
                    status=raw.status,
                    result=raw,
                    agent_id=record.agent_id,
                )
            return self._coerce_wait_result(record, raw)

        wait_task: asyncio.Task[object] = asyncio.create_task(call_legacy())
        wake_task: asyncio.Task[bool] = asyncio.create_task(wake_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {wait_task, wake_task},
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wait_task in done:
                raw = wait_task.result()
                if raw is None:
                    return AgentWaitResult(
                        outcome=AgentWaitOutcome.TIMEOUT,
                        status=self._agent_status(record),
                        result=None,
                        agent_id=record.agent_id,
                    )
                if isinstance(raw, AgentResult):
                    return AgentWaitResult(
                        outcome=AgentWaitOutcome.COMPLETED,
                        status=raw.status,
                        result=raw,
                        agent_id=record.agent_id,
                    )
                return self._coerce_wait_result(record, raw)
            if wake_task in done:
                return AgentWaitResult(
                    outcome=AgentWaitOutcome.INTERRUPTED,
                    status=self._agent_status(record),
                    result=None,
                    agent_id=record.agent_id,
                )
            return AgentWaitResult(
                outcome=AgentWaitOutcome.TIMEOUT,
                status=self._agent_status(record),
                result=None,
                agent_id=record.agent_id,
            )
        finally:
            for task in (wait_task, wake_task):
                if not task.done():
                    task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(wait_task, wake_task, return_exceptions=True)

    def _agent_status(self, record: AgentRecord) -> AgentStatus:
        try:
            return self._runtime.agent_status(record.agent_id)
        except KeyError:
            return record.status

    async def _start_input_wake(
        self,
        record: AgentRecord,
    ) -> tuple[asyncio.Event, Subscription | None, asyncio.Task[None]]:
        wake = asyncio.Event()
        parent_id = str(record.parent_session_id)
        subscription: Subscription | None = None
        if self._events is not None:
            subscription = await self._events.subscribe()
        seen = self._seen_wake_inputs.setdefault(record.agent_id, set())
        queued_now = self._queued_message_ids(parent_id)
        new_inputs = queued_now - seen
        if new_inputs:
            seen.update(new_inputs)
            wake.set()
        listener = asyncio.create_task(
            self._watch_input(
                parent_id,
                wake,
                subscription,
                seen,
            )
        )
        return wake, subscription, listener

    async def _watch_input(
        self,
        parent_session_id: str,
        wake: asyncio.Event,
        subscription: Subscription | None,
        seen: set[str],
    ) -> None:
        try:
            while not wake.is_set():
                if subscription is not None:
                    try:
                        event = await asyncio.wait_for(
                            subscription.get(),
                            timeout=0.05,
                        )
                    except TimeoutError:
                        event = None
                    if (
                        event is not None
                        and event.type.endswith(".queued")
                        and self._event_matches(event.data, parent_session_id)
                    ):
                        message_id = event.data.get("message_id")
                        if isinstance(message_id, str) and message_id:
                            seen.add(message_id)
                        seen.update(self._queued_message_ids(parent_session_id))
                        wake.set()
                        return
                else:
                    await asyncio.sleep(0.05)
                queued = self._queued_message_ids(parent_session_id)
                new_inputs = queued - seen
                if new_inputs:
                    seen.update(new_inputs)
                    wake.set()
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - wake watcher must not break wait
            return

    @staticmethod
    def _event_matches(data: dict[str, object], parent_session_id: str) -> bool:
        raw = data.get("session_id")
        if raw is not None and str(raw) == parent_session_id:
            return True
        item = data.get("item")
        if isinstance(item, dict):
            raw_item = item.get("session_id")
            if raw_item is not None and str(raw_item) == parent_session_id:
                return True
        return False

    def _queued_message_ids(self, parent_session_id: str) -> set[str]:
        store = self._inbox_store
        if store is None:
            return set()
        try:
            items = store.list(parent_session_id, status=InboxStatus.QUEUED)
        except Exception:  # noqa: BLE001 - store errors do not break wait
            return set()
        return {item.message_id for item in items}

    @staticmethod
    async def _stop_input_wake(
        events: RuntimeEventBus | None,
        subscription: Subscription | None,
        listener: asyncio.Task[None] | None,
    ) -> None:
        if listener is not None:
            if not listener.done():
                listener.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await listener
        if events is not None and subscription is not None:
            with contextlib.suppress(Exception):
                await events.unsubscribe(subscription)

    async def _emit_wait(
        self,
        record: AgentRecord,
        response: dict[str, object],
    ) -> None:
        await self._emit(
            "agent.wait",
            {
                "agent_id": record.agent_id,
                "session_id": str(record.session_id),
                "parent_session_id": str(record.parent_session_id),
                "outcome": response.get("outcome"),
                "status": response.get("status"),
                "pending": response.get("pending"),
                "result": response.get("result"),
                "wake_on_input": bool(response.get("wake_on_input", False)),
            },
        )

    async def stop(self, agent_id: str) -> dict[str, object]:
        record = await self._get(agent_id)
        try:
            status = await self._runtime.stop_agent(record.agent_id)
        except KeyError:
            status = AgentStatus.STOPPED
        record.status = status
        await self._persist(record)
        await self._emit("agent.status", {"agent_id": record.agent_id, "status": status.value})
        if record.send_task is not None and not record.send_task.done():
            record.send_task.cancel()
        return {"agent_id": record.agent_id, "status": status.value}

    async def _create_reviewer(
        self,
        *,
        parent: Session,
        role_id: str,
        payload: dict[str, object],
        profile: SessionProfile | None,
        project: str | None,
        cwd: str | None,
        timeout_sec: float | None,
        task: str,
    ) -> dict[str, object]:
        target = payload.get("target")
        if target is None:
            target = task
        if not isinstance(target, str) or not target.strip():
            raise AgentApiError("task/target is required for reviewer")
        checklist_raw = payload.get("checklist", [])
        if not isinstance(checklist_raw, list | tuple):
            raise AgentApiError("checklist must be a list")
        checklist = tuple(str(item) for item in checklist_raw)
        report = await self._runtime.review_agent(
            ReviewRequest(
                parent_session_id=parent.id,
                role_id=role_id,
                target=target,
                checklist=checklist,
                profile=profile,
            )
        )
        result = AgentResult(
            agent_id=report.agent_id,
            session_id=report.session_id,
            status=report.status,
            text=report.text,
        )
        record = self._record_from_result(
            result,
            parent=parent,
            role_id=role_id,
            kind=AgentKind.REVIEWER,
            profile=profile,
            project=project,
            cwd=cwd,
            timeout_sec=timeout_sec,
        )
        record.report = report
        await self._record_result(record, result)
        self._records[record.agent_id] = record
        await self._emit("agent.created", self._payload(record))
        return self._payload(record)

    async def _send_background(self, record: AgentRecord, text: str) -> None:
        try:
            try:
                result = await self._runtime.send_agent(record.agent_id, text)
            except KeyError:
                # Восстановленный long-lived агент: orchestrator in-memory
                # handle отсутствует, но сессия в archive осталась.
                chat = await self._runtime.sessions.send(
                    record.session_id,
                    text,
                    actor=Actor.AGENT,
                )
                result = AgentResult(
                    agent_id=record.agent_id,
                    session_id=record.session_id,
                    status=AgentStatus.DONE,
                    text=chat.agent_turn.text,
                    usage=chat.usage,
                )
        except asyncio.CancelledError:
            record.status = AgentStatus.STOPPED
            await self._persist(record)
            raise
        except Exception as error:  # noqa: BLE001 - preserve result for inbox
            failed = AgentResult(
                agent_id=record.agent_id,
                session_id=record.session_id,
                status=AgentStatus.FAILED,
                error=str(error),
            )
            await self._record_result(record, failed)
            return
        await self._record_result(record, result)
        record.send_task = None

    async def _parent_session(self, raw: object) -> Session:
        if raw is None:
            sessions = await self._runtime.list_sessions()
            if not sessions:
                raise AgentApiError(
                    "parent_session_id is required when no session exists",
                    code="parent_required",
                )
            return sessions[0]
        if not isinstance(raw, str) or not raw.strip():
            raise AgentApiError("parent_session_id must be a non-empty string")
        try:
            return await self._runtime.sessions.session(SessionId(raw))
        except SessionNotFoundError as error:
            raise AgentNotFoundError(
                f"session {raw!r} not found", code="session_not_found"
            ) from error

    async def _get(self, agent_id: str) -> AgentRecord:
        record = self._records.get(agent_id)
        if record is None:
            raise AgentNotFoundError(f"unknown agent: {agent_id}")
        return record

    async def _refresh(self, record: AgentRecord) -> None:
        try:
            status = self._runtime.agent_status(record.agent_id)
        except KeyError:
            return
        previous_status = record.status
        record.status = status
        if previous_status != status and record.result is None:
            await self._persist(record)
            await self._emit("agent.status", {"agent_id": record.agent_id, "status": status.value})
        if record.result is None and status in {
            AgentStatus.DONE,
            AgentStatus.FAILED,
            AgentStatus.STOPPED,
        }:
            result = await self._runtime.wait_agent(record.agent_id, timeout_s=0.01)
            if result is not None:
                await self._record_result(record, result)

    async def _record_result(self, record: AgentRecord, result: AgentResult) -> None:
        previous_status = record.status
        previous_result = record.result
        record.result = result
        record.status = result.status
        payload = _result_payload(result)
        if payload is not None and payload not in record.inbox:
            record.inbox.append(payload)
        if previous_status != record.status:
            await self._emit(
                "agent.status", {"agent_id": record.agent_id, "status": record.status.value}
            )
        if previous_result != result:
            await self._emit(
                "agent.result",
                {
                    "agent_id": record.agent_id,
                    "status": record.status.value,
                    "result": payload,
                },
            )
        await self._persist(record)

    def _record_from_result(
        self,
        result: AgentResult,
        *,
        parent: Session,
        role_id: str,
        kind: AgentKind,
        profile: SessionProfile | None,
        project: str | None,
        cwd: str | None,
        timeout_sec: float | None,
    ) -> AgentRecord:
        return AgentRecord(
            agent_id=result.agent_id,
            session_id=result.session_id,
            parent_session_id=parent.id,
            role_id=role_id,
            kind=kind,
            profile=profile,
            project=project,
            cwd=cwd,
            timeout_sec=timeout_sec,
            status=result.status,
        )

    @staticmethod
    def _payload(record: AgentRecord) -> dict[str, object]:
        return {
            "agent_id": record.agent_id,
            "session_id": str(record.session_id),
            "parent_session_id": str(record.parent_session_id),
            "role": record.role_id,
            "mode": record.kind.value,
            "status": record.status.value,
            "profile": asdict(record.profile) if record.profile is not None else None,
            "project": record.project,
            "cwd": record.cwd,
            "timeout_sec": record.timeout_sec,
            "result": _result_payload(record.result),
            "report": _report_payload(record.report),
            "wait": wait_metadata(),
            "created_at": None if record.created_at is None else record.created_at.isoformat(),
            "updated_at": None if record.updated_at is None else record.updated_at.isoformat(),
        }


def _record_data(record: AgentRecord) -> AgentRecordData:
    return AgentRecordData(
        agent_id=record.agent_id,
        session_id=record.session_id,
        parent_session_id=record.parent_session_id,
        role_id=record.role_id,
        kind=record.kind,
        profile=record.profile,
        project=record.project,
        cwd=record.cwd,
        timeout_sec=record.timeout_sec,
        status=record.status,
        result=record.result,
        report=record.report,
        inbox=tuple(record.inbox),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _record_from_data(data: AgentRecordData) -> AgentRecord:
    return AgentRecord(
        agent_id=data.agent_id,
        session_id=data.session_id,
        parent_session_id=data.parent_session_id,
        role_id=data.role_id,
        kind=data.kind,
        profile=data.profile,
        project=data.project,
        cwd=data.cwd,
        timeout_sec=data.timeout_sec,
        status=data.status,
        result=data.result,
        report=data.report,
        inbox=[dict(item) for item in data.inbox],
        created_at=data.created_at,
        updated_at=data.updated_at,
    )


def _parse_profile(raw: object) -> SessionProfile | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise AgentApiError("profile must be an object")
    allowed = {
        "tools",
        "capabilities",
        "context_limit",
        "architecture",
        "workspace_scope",
        "max_depth",
        "archive_policy",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise AgentApiError(f"unknown profile fields: {sorted(unknown)}")
    data = dict(raw)
    raw_policy = data.get("archive_policy")
    if raw_policy is not None:
        if not isinstance(raw_policy, Mapping):
            raise AgentApiError("profile archive_policy must be an object or null")
        try:
            data["archive_policy"] = ArchiveAccessPolicy.from_dict(raw_policy)
        except (TypeError, ValueError) as error:
            raise AgentApiError(f"invalid profile archive_policy: {error}") from error
    try:
        return SessionProfile(**data)
    except (TypeError, ValueError) as error:
        raise AgentApiError(f"invalid profile: {error}") from error


def _validate_scope(
    parent: Session, *, project: str | None, cwd: str | None
) -> tuple[str | None, str | None]:
    if project is not None and project != parent.project:
        raise AgentScopeError("project must be within parent project")
    if parent.cwd is None:
        if cwd is not None:
            raise AgentScopeError("cwd is unavailable for no-workspace parent session")
        return parent.project, None
    parent_path = Path(parent.cwd).expanduser().resolve()
    if cwd is None:
        resolved = parent_path
    else:
        if not cwd.strip():
            raise AgentScopeError("cwd must be non-empty or null")
        candidate = Path(cwd).expanduser()
        if not candidate.is_absolute():
            candidate = parent_path / candidate
        resolved = candidate.resolve()
        if resolved != parent_path and not resolved.is_relative_to(parent_path):
            raise AgentScopeError("cwd must be within parent cwd")
    return parent.project, str(resolved)


def _optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AgentApiError(f"{name} must be a string")
    return value


def _optional_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise AgentApiError(f"{name} must be a number", code="bad_request")
    try:
        return float(value)
    except ValueError as error:
        raise AgentApiError(f"{name} must be a number", code="bad_request") from error


def _wait_mode(payload: dict[str, object]) -> tuple[bool, bool]:
    raw_interruptible = payload.get("interruptible", False)
    raw_wake = payload.get("wake_on_input", False)
    if not isinstance(raw_interruptible, bool):
        raise AgentApiError("interruptible must be bool", code="bad_request")
    if not isinstance(raw_wake, bool):
        raise AgentApiError("wake_on_input must be bool", code="bad_request")
    interruptible = raw_interruptible or raw_wake
    wake_on_input = raw_wake or raw_interruptible
    return interruptible, wake_on_input


def _timeout_seconds(payload: dict[str, object]) -> float:
    based = None
    if "timeout_ms" in payload:
        raw = payload["timeout_ms"]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise AgentApiError("timeout_ms must be a number", code="bad_request")
        based = float(raw) / 1000.0
    elif any(key in payload for key in ("timeout_sec", "timeout_s", "timeout")):
        values: list[float | None] = []
        for key in ("timeout_sec", "timeout_s", "timeout"):
            if key in payload:
                values.append(_optional_float(payload.get(key), key))
        if len(set(values)) > 1:
            raise AgentApiError(
                "timeout_sec, timeout_s and timeout differ",
                code="bad_request",
            )
        based = values[0] if values else None
    if based is None:
        return DEFAULT_WAIT_SECONDS
    if based <= 0:
        raise AgentApiError("timeout must be positive", code="bad_request")
    return min(float(based), MAX_WAIT_SECONDS)


def _interruptible_wait_response(
    record: AgentRecord,
    outcome: AgentWaitOutcome,
    status: AgentStatus,
    result: AgentResult | None,
    *,
    wake_on_input: bool,
) -> dict[str, object]:
    pending = outcome is not AgentWaitOutcome.COMPLETED and status in _PENDING_STATUSES
    response: dict[str, object] = {
        "agent_id": record.agent_id,
        "outcome": outcome.value,
        "status": status.value,
        "pending": pending,
        "result": _result_payload(result),
        "interruptible": True,
        "wake_on_input": wake_on_input,
    }
    if outcome is AgentWaitOutcome.INTERRUPTED:
        response["wake_source"] = "parent_session_inbox"
    return response


def _result_payload(result: AgentResult | None) -> dict[str, object] | None:
    if result is None:
        return None
    usage = asdict(result.usage) if result.usage is not None else None
    return {
        "agent_id": result.agent_id,
        "session_id": str(result.session_id),
        "status": result.status.value,
        "text": result.text,
        "error": result.error,
        "usage": usage,
    }


def _report_payload(report: ReviewReport | None) -> dict[str, object] | None:
    if report is None:
        return None
    return {
        "agent_id": report.agent_id,
        "session_id": str(report.session_id),
        "status": report.status.value,
        "text": report.text,
        "findings": [asdict(item) for item in report.findings],
    }


__all__ = [
    "AgentApiError",
    "AgentBusyError",
    "AgentNotFoundError",
    "AgentScopeError",
    "AgentService",
    "AgentStoppedError",
    "DEFAULT_WAIT_SECONDS",
    "MAX_WAIT_SECONDS",
    "wait_metadata",
]
