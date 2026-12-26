"""Participant-selected agent runs over harness services (ADR-0011)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor, Address
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.history import active_pins, effects_from, turns_from
from hellen_harness.beta.public.identity import profile_from_entity, role_from_entity
from hellen_harness.beta.public.profile_tools import filter_tools_for_profile
from hellen_harness.beta.public.sessions import SessionService
from hellen_harness.beta.public.tool_loop import ToolLoop
from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    ChatResult,
    ContentBlock,
    DynOwner,
    Participant,
    ResponderError,
    Session,
    SessionId,
    Step,
    StreamEvent,
    StreamKind,
    TextBlock,
    ToolContext,
    ToolLoopResult,
    ToolStep,
    ToolStreamKind,
    Turn,
    TurnAuthor,
    TurnKind,
)
from hellen_harness.psi.contracts.delta import IStreamingResponder
from hellen_harness.psi.contracts.iota import frame_id, new_client_id
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.psi.contracts.alpha import BlobRef


def _clock() -> datetime:
    return datetime.now(UTC)


def _role_id(session: Session) -> str:
    try:
        return Address.parse(session.role).id
    except ValueError:
        return session.role


def _normalize_blocks(blocks: Sequence[ContentBlock] | None) -> tuple[ContentBlock, ...]:
    if blocks is None:
        return ()
    if isinstance(blocks, (TextBlock, BlobRefBlock)):
        return (blocks,)
    return tuple(blocks)


def _user_attachments(
    attachments: Sequence[BlobRef] | None,
    blocks: tuple[ContentBlock, ...],
) -> tuple[BlobRef, ...]:
    if attachments is None:
        raw: tuple[object, ...] = ()
    elif isinstance(attachments, BlobRef | BlobRefBlock):
        raw = (attachments,)
    else:
        raw = tuple(attachments)
    refs: list[BlobRef] = []
    seen: set[tuple[str, str, int]] = set()
    for candidate in [*raw, *(b.blob_ref for b in blocks if isinstance(b, BlobRefBlock))]:
        ref = candidate.blob_ref if isinstance(candidate, BlobRefBlock) else candidate
        if not isinstance(ref, BlobRef):
            raise ValueError("attachment must be BlobRef or BlobRefBlock")
        key = (ref.sha256, ref.media_type, ref.size)
        if key in seen:
            continue
        seen.add(key)
        refs.append(ref)
    return tuple(refs)


def _user_blocks(
    prompt: str,
    blocks: tuple[ContentBlock, ...],
    attachments: tuple[BlobRef, ...],
) -> tuple[ContentBlock, ...]:
    if blocks:
        base = blocks
        if not any(isinstance(block, TextBlock) for block in base) and prompt.strip():
            base = (TextBlock(prompt),) + base
        present = {block.blob_ref.sha256 for block in base if isinstance(block, BlobRefBlock)}
        extra = tuple(
            BlobRefBlock(blob_ref=ref) for ref in attachments if ref.sha256 not in present
        )
        return base + extra
    if not prompt.strip():
        return tuple(BlobRefBlock(blob_ref=ref) for ref in attachments)
    return (TextBlock(prompt),) + tuple(BlobRefBlock(blob_ref=ref) for ref in attachments)


def _role_scopes(role: object) -> frozenset[str]:
    facets = getattr(role, "facets", {})
    getter = getattr(facets, "get", None)
    values = getter("tool", ()) if callable(getter) else ()
    scopes: list[str] = []
    for value in values:
        raw = getattr(value, "value", None)
        if isinstance(raw, str) and raw.strip():
            scopes.append(raw)
    return frozenset(scopes)


def _owner_text(turn: Turn) -> str:
    owner = getattr(turn, "owner", None)
    return str(getattr(owner, "value", owner or "shared"))


def _visible_turns(turns: tuple[Turn, ...], participant_id: str) -> tuple[Turn, ...]:
    wanted = DynOwner.participant(participant_id)
    return tuple(turn for turn in turns if turn.owner.is_shared or turn.owner == wanted)


def _resolve_service(runtime: AgentRuntime) -> SessionService:
    return runtime.sessions


async def _prepare_participant_run(
    runtime: AgentRuntime,
    session_id: SessionId,
    participant: Participant,
    *,
    exchange_id: str | None,
    actor: Actor,
) -> tuple[
    SessionService,
    Session,
    Session,
    object,
    object,
    tuple[Turn, ...],
    tuple[object, ...],
    tuple[object, ...],
    tuple[object, ...],
    tuple[object, ...],
    bool,
    object,
    object,
    str,
    str,
]:
    sessions = _resolve_service(runtime)
    session = await sessions.session(session_id)
    role_id = participant.role_id or _role_id(session)
    role = await sessions._roles.get_role(role_id)  # noqa: SLF001
    if role is None and participant.role_id is not None:
        try:
            role_id = Address.parse(participant.role_id).id
        except ValueError:
            pass
        else:
            role = await sessions._roles.get_role(role_id)  # noqa: SLF001
    if role is None:
        from hellen_harness.psi.contracts.alpha import RoleNotFoundError

        raise RoleNotFoundError(f"role {role_id!r} not found")
    if participant.profile_key is not None:
        profile_role = await sessions._roles.get_role(participant.profile_key)  # noqa: SLF001
        if profile_role is not None and str(profile_role.kind) == "role":
            effective_profile = profile_from_entity(profile_role)
        elif participant.role_id is not None:
            effective_profile = profile_from_entity(role)
        else:
            effective_profile = session.profile or profile_from_entity(role)
    elif participant.role_id is not None:
        effective_profile = profile_from_entity(role)
    else:
        effective_profile = session.profile or profile_from_entity(role)
    role_override = participant.role_id is not None or participant.profile_key is not None
    run_session = (
        replace(
            session,
            role=str(role.address),
            role_rev=role.rev,
            profile=effective_profile,
        )
        if role_override
        else session
    )
    records = await sessions._log.read(session_id)  # noqa: SLF001
    all_turns = turns_from(records, session_id)
    visible_turns = _visible_turns(all_turns, participant.participant_id)
    pins = active_pins(records, session_id)
    effects = effects_from(records, session_id)
    dyn = await sessions._log.dyn(session_id)  # noqa: SLF001
    settings = await sessions._context.get(session_id, session.context_mode)  # noqa: SLF001
    summaries = await sessions._summaries.list(session_id)  # noqa: SLF001
    decision = await sessions._policy.decide(role, actor, session.budget)  # noqa: SLF001
    if not decision.allowed:
        from hellen_harness.psi.contracts.alpha import PolicyDeniedError

        raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")
    if (
        session.budget is not None
        and session.budget.turns is not None
        and len(all_turns) >= session.budget.turns
    ):
        from hellen_harness.psi.contracts.alpha import BudgetExceededError

        raise BudgetExceededError(f"session {session_id!r} turns budget exhausted")
    if session.budget is not None and session.budget.tokens_in is not None:
        used = await sessions._usage.total_for_session(session_id)  # noqa: SLF001
        if used >= session.budget.tokens_in:
            from hellen_harness.psi.contracts.alpha import BudgetExceededError

            raise BudgetExceededError(f"session {session_id!r} token budget exhausted")
    resolved_exchange = exchange_id or f"ex-{uuid.uuid4().hex}"
    return (
        sessions,
        session,
        run_session,
        role,
        effective_profile,
        visible_turns,
        tuple(pins),
        tuple(effects),
        tuple(dyn),
        tuple(summaries),
        role_override,
        settings,
        decision,
        resolved_exchange,
        role_id,
    )


def _build_request(
    *,
    sessions: SessionService,
    run_session: Session,
    role: object,
    effective_profile: object,
    visible_turns: tuple[Turn, ...],
    user_turn: Turn,
    prompt: str,
    normalized_blocks: tuple[ContentBlock, ...],
    turn_attachments: tuple[BlobRef, ...],
    approval_id: str | None,
    loop: ToolLoop | None,
) -> ChatRequest:
    from hellen_harness.psi.contracts.alpha import ToolSpec

    tools: tuple[ToolSpec, ...] = ()
    if loop is not None:
        tools = filter_tools_for_profile(
            tuple(loop.dispatcher.registry.tools),
            effective_profile,  # type: ignore[arg-type]
        )
    request_blocks = _user_blocks(prompt, normalized_blocks, turn_attachments)
    return ChatRequest(
        session=run_session,
        user_turn=user_turn,
        role=role,  # type: ignore[arg-type]
        history=visible_turns,
        prompt=prompt,
        blocks=request_blocks,
        tools=tools,
        approval_id=approval_id,
        profile=effective_profile,  # type: ignore[arg-type]
    )


def _tool_context(
    *,
    participant: Participant,
    actor: Actor,
    role: object,
    run_session: Session,
    approval_id: str | None,
    effective_profile: object,
) -> ToolContext:
    from hellen_harness.psi.contracts.alpha import SessionProfile

    profile = effective_profile if isinstance(effective_profile, SessionProfile) else None
    return ToolContext(
        actor=actor,
        scopes=_role_scopes(role),
        session_id=run_session.id,
        cwd=run_session.cwd,
        role=run_session.role,
        project=run_session.project,
        context_mode=run_session.context_mode,
        approval_id=approval_id,
        allowed_tools=(frozenset(profile.tools) if profile is not None and profile.tools else None),
        profile=profile,
    )


async def run_participant_send(
    runtime: AgentRuntime,
    session_id: SessionId,
    text: str,
    participant: Participant,
    *,
    actor: Actor = Actor.USER,
    approval_id: str | None = None,
    blocks: Sequence[ContentBlock] | None = None,
    attachments: Sequence[BlobRef] | None = None,
    exchange_id: str | None = None,
) -> ChatResult:
    """Run one send for a selected active agent participant."""
    normalized_blocks = _normalize_blocks(blocks)
    turn_attachments = _user_attachments(attachments, normalized_blocks)
    (
        sessions,
        _session,
        run_session,
        role,
        effective_profile,
        visible_turns,
        pins,
        effects,
        dyn,
        summaries,
        role_override,
        settings,
        _decision,
        resolved_exchange,
        _role_id_value,
    ) = await _prepare_participant_run(
        runtime,
        session_id,
        participant,
        exchange_id=exchange_id,
        actor=actor,
    )
    role_identity = role_from_entity(role) if role_override else None  # type: ignore[arg-type]
    profile_arg = effective_profile if role_override else None
    now = _clock()
    client_id = new_client_id()
    async with sessions._lease_keeper(session_id, client_id):  # noqa: SLF001
        parent = visible_turns[-1].id if visible_turns else None
        user_turn = await sessions._log.append_turn(  # noqa: SLF001
            session_id,
            author=TurnAuthor.USER,
            text=text,
            now=now,
            client_id=client_id,
            parent_id=parent,
            attachments=turn_attachments,
            kind=TurnKind.USER_MESSAGE,
            owner=DynOwner.shared(),
            sender_participant_id="user",
            target_participant_id=participant.participant_id,
            exchange_id=resolved_exchange,
        )
        prompt = assemble_prompt(
            run_session,
            role,  # type: ignore[arg-type]
            visible_turns,
            user_turn,
            pins=pins,  # type: ignore[arg-type]
            effects=effects,  # type: ignore[arg-type]
            dyn=dyn,  # type: ignore[arg-type]
            mode=settings.mode,  # type: ignore[attr-defined]
            raw_tail=settings.raw_tail,  # type: ignore[attr-defined]
            summaries=summaries,  # type: ignore[arg-type]
            role_identity=role_identity,
            profile=profile_arg,  # type: ignore[arg-type]
            participant_id=participant.participant_id,
        )
        frame = frame_id(
            session_id=str(session_id),
            role=run_session.role,
            role_rev=run_session.role_rev,
            user_turn_id=str(user_turn.id),
            user_text=user_turn.text,
            history_ids=tuple(str(turn.id) for turn in visible_turns),
            prompt=prompt,
        )
        loop = sessions.tool_loop
        request = _build_request(
            sessions=sessions,
            run_session=run_session,
            role=role,
            effective_profile=effective_profile,
            visible_turns=visible_turns,
            user_turn=user_turn,
            prompt=prompt,
            normalized_blocks=normalized_blocks,
            turn_attachments=turn_attachments,
            approval_id=approval_id,
            loop=loop,
        )
        tool_loop_result: ToolLoopResult | None = None
        if loop is not None:
            context = _tool_context(
                participant=participant,
                actor=actor,
                role=role,
                run_session=run_session,
                approval_id=approval_id,
                effective_profile=effective_profile,
            )
            tool_loop_result = await loop.run(request, context)
            if tool_loop_result.reply is None:
                raise ResponderError("tool loop returned no final reply")
            reply = tool_loop_result.reply
            usage = tool_loop_result.usage
            tool_steps: tuple[Step, ...] = tool_loop_result.steps
        else:
            reply = await sessions._responder.respond(request)  # noqa: SLF001
            usage = reply.usage
            tool_steps = ()
        agent_turn = await sessions._log.append_turn(  # noqa: SLF001
            session_id,
            author=TurnAuthor.AGENT,
            text=reply.text,
            now=_clock(),
            client_id=client_id,
            parent_id=user_turn.id,
            frame_id=frame,
            kind=TurnKind.AGENT_RUN,
            owner=DynOwner.shared(),
            sender_participant_id=participant.participant_id,
            target_participant_id="user",
            exchange_id=resolved_exchange,
        )
        filtered_tool_steps: tuple[ToolStep, ...] = ()
        if tool_loop_result is not None and tool_steps:
            appended = await sessions._log.append_steps(  # noqa: SLF001
                session_id,
                agent_turn.id,
                tool_steps,
                client_id=client_id,
                now=_clock(),
                exchange_id=resolved_exchange,
            )
            filtered_tool_steps = tuple(step for step in appended if isinstance(step, ToolStep))
        if usage is not None:
            await sessions._usage.record(session_id, agent_turn.id, usage)  # noqa: SLF001
        await sessions._line_state.set(session_id, agent_turn.id)  # noqa: SLF001
    return ChatResult(
        user_turn=user_turn,
        agent_turn=agent_turn,
        frame_id=frame,
        usage=usage,
        tool_steps=filtered_tool_steps,
        tool_loop=tool_loop_result,
    )


async def run_participant_stream(
    runtime: AgentRuntime,
    session_id: SessionId,
    text: str,
    participant: Participant,
    *,
    actor: Actor = Actor.USER,
    approval_id: str | None = None,
    blocks: Sequence[ContentBlock] | None = None,
    attachments: Sequence[BlobRef] | None = None,
    exchange_id: str | None = None,
    tool_loop: ToolLoop | None = None,
) -> AsyncIterator[StreamEvent]:
    """Stream one run for a selected active agent participant."""
    normalized_blocks = _normalize_blocks(blocks)
    turn_attachments = _user_attachments(attachments, normalized_blocks)
    (
        sessions,
        _session,
        run_session,
        role,
        effective_profile,
        visible_turns,
        pins,
        effects,
        dyn,
        summaries,
        role_override,
        settings,
        _decision,
        resolved_exchange,
        _role_id_value,
    ) = await _prepare_participant_run(
        runtime,
        session_id,
        participant,
        exchange_id=exchange_id,
        actor=actor,
    )
    role_identity = role_from_entity(role) if role_override else None  # type: ignore[arg-type]
    profile_arg = effective_profile if role_override else None
    now = _clock()
    client_id = new_client_id()
    async with sessions._lease_keeper(session_id, client_id):  # noqa: SLF001
        parent = visible_turns[-1].id if visible_turns else None
        user_turn = await sessions._log.append_turn(  # noqa: SLF001
            session_id,
            author=TurnAuthor.USER,
            text=text,
            now=now,
            client_id=client_id,
            parent_id=parent,
            attachments=turn_attachments,
            kind=TurnKind.USER_MESSAGE,
            owner=DynOwner.shared(),
            sender_participant_id="user",
            target_participant_id=participant.participant_id,
            exchange_id=resolved_exchange,
        )
        prompt = assemble_prompt(
            run_session,
            role,  # type: ignore[arg-type]
            visible_turns,
            user_turn,
            pins=pins,  # type: ignore[arg-type]
            effects=effects,  # type: ignore[arg-type]
            dyn=dyn,  # type: ignore[arg-type]
            mode=settings.mode,  # type: ignore[attr-defined]
            raw_tail=settings.raw_tail,  # type: ignore[attr-defined]
            summaries=summaries,  # type: ignore[arg-type]
            role_identity=role_identity,
            profile=profile_arg,  # type: ignore[arg-type]
            participant_id=participant.participant_id,
        )
        frame = frame_id(
            session_id=str(session_id),
            role=run_session.role,
            role_rev=run_session.role_rev,
            user_turn_id=str(user_turn.id),
            user_text=user_turn.text,
            history_ids=tuple(str(turn.id) for turn in visible_turns),
            prompt=prompt,
        )
        effective_loop = tool_loop if tool_loop is not None else sessions.tool_loop
        request = _build_request(
            sessions=sessions,
            run_session=run_session,
            role=role,
            effective_profile=effective_profile,
            visible_turns=visible_turns,
            user_turn=user_turn,
            prompt=prompt,
            normalized_blocks=normalized_blocks,
            turn_attachments=turn_attachments,
            approval_id=approval_id,
            loop=effective_loop,
        )
        yield StreamEvent(StreamKind.USER, turn=user_turn)
        if effective_loop is not None:
            context = _tool_context(
                participant=participant,
                actor=actor,
                role=role,
                run_session=run_session,
                approval_id=approval_id,
                effective_profile=effective_profile,
            )
            stream = effective_loop.stream(request, context)
            tool_result: ToolLoopResult | None = None
            try:
                async for tool_event in stream:
                    if tool_event.kind is ToolStreamKind.DELTA:
                        yield StreamEvent(StreamKind.DELTA, text=tool_event.text)
                    elif tool_event.kind is ToolStreamKind.TOOL_CALL:
                        yield StreamEvent(
                            StreamKind.TOOL_CALL,
                            tool_call=tool_event.tool_call,
                        )
                    elif tool_event.kind is ToolStreamKind.TOOL_RESULT:
                        yield StreamEvent(
                            StreamKind.TOOL_RESULT,
                            tool_call=tool_event.tool_call,
                            tool_result=tool_event.tool_result,
                        )
                    elif tool_event.kind is ToolStreamKind.ERROR:
                        yield StreamEvent(
                            StreamKind.ERROR,
                            error=tool_event.error or "tool loop failed",
                            approval_id=tool_event.approval_id,
                            stop_reason=tool_event.stop_reason,
                        )
                        return
                    elif tool_event.kind is ToolStreamKind.DONE:
                        tool_result = tool_event.result
            finally:
                close = getattr(stream, "aclose", None)
                if callable(close):
                    await close()
            if tool_result is None or tool_result.reply is None:
                raise ResponderError("tool loop returned no final reply")
            reply_text = tool_result.text
            usage = tool_result.usage
            tool_steps: tuple[Step, ...] = tool_result.steps
        else:
            parts: list[str] = []
            usage = None
            if isinstance(sessions._responder, IStreamingResponder):  # noqa: SLF001
                async for chunk in sessions._responder.stream(request):  # noqa: SLF001
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if chunk.text:
                        parts.append(chunk.text)
                        yield StreamEvent(StreamKind.DELTA, text=chunk.text)
            else:
                reply = await sessions._responder.respond(request)  # noqa: SLF001
                parts.append(reply.text)
                usage = reply.usage
                yield StreamEvent(StreamKind.DELTA, text=reply.text)
            reply_text = "".join(parts)
            if not reply_text.strip():
                raise ResponderError("responder returned empty stream")
            tool_steps = ()
        agent_turn = await sessions._log.append_turn(  # noqa: SLF001
            session_id,
            author=TurnAuthor.AGENT,
            text=reply_text,
            now=_clock(),
            client_id=client_id,
            parent_id=user_turn.id,
            frame_id=frame,
            kind=TurnKind.AGENT_RUN,
            owner=DynOwner.shared(),
            sender_participant_id=participant.participant_id,
            target_participant_id="user",
            exchange_id=resolved_exchange,
        )
        if tool_steps:
            await sessions._log.append_steps(  # noqa: SLF001
                session_id,
                agent_turn.id,
                tool_steps,
                client_id=client_id,
                now=_clock(),
                exchange_id=resolved_exchange,
            )
        if usage is not None:
            await sessions._usage.record(session_id, agent_turn.id, usage)  # noqa: SLF001
        await sessions._line_state.set(session_id, agent_turn.id)  # noqa: SLF001
        yield StreamEvent(
            StreamKind.DONE,
            turn=agent_turn,
            frame_id=frame,
            usage=usage,
        )
