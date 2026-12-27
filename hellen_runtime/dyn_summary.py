"""Opt-in model-backed DynSummary generator for runtime sessions."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    DynOwner,
    DynStatus,
    DynSummaryDraft,
    FinishReason,
    IModelProvider,
    ResponderReply,
    Session,
    Step,
    StreamChunk,
    TokenUsage,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    TurnStatus,
    UserInputStep,
)

if TYPE_CHECKING:
    from hellen_runtime.model_settings import ModelSettings

from hellen_harness.psi.contracts.beta import (
    DynSummaryGeneratorError,
    DynSummaryTimeoutError,
    EchoModelProvider,
    ModelNotExecutableError,
    ModelNotFoundError,
    ModelRegistry,
    parse_dyn_summary_draft,
)

DEFAULT_DYN_SUMMARY_MAX_CHARS = 800
DEFAULT_DYN_SUMMARY_TIMEOUT_S = 30.0
DYN_SUMMARY_SOURCE = "model"

_ON_VALUES = frozenset(
    {
        "on",
        "1",
        "true",
        "yes",
        "enabled",
        "auto",
        "current",
        "default",
    }
)
_OFF_VALUES = frozenset(
    {
        "",
        "off",
        "none",
        "null",
        "0",
        "false",
        "no",
        "disabled",
    }
)


class DynSummaryConfigError(ValueError):
    """Invalid runtime DynSummary generator configuration."""


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value is not None and value.strip() else None


def _parse_model(raw: object) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise DynSummaryConfigError("dyn summary model must be a string or None")
    text = raw.strip()
    lowered = text.lower()
    if lowered in _OFF_VALUES:
        return None
    if lowered in _ON_VALUES:
        return "on"
    return text


def _parse_positive_int(value: object, name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise DynSummaryConfigError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except ValueError as error:
        raise DynSummaryConfigError(f"{name} must be a positive integer") from error
    if number < 1:
        raise DynSummaryConfigError(f"{name} must be a positive integer")
    return number


def _parse_positive_finite(value: object, name: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise DynSummaryConfigError(f"{name} must be a positive finite number")
    try:
        number = float(value)
    except ValueError as error:
        raise DynSummaryConfigError(f"{name} must be a positive finite number") from error
    if not math.isfinite(number) or number <= 0:
        raise DynSummaryConfigError(f"{name} must be a positive finite number")
    return number


@dataclass(frozen=True, slots=True)
class DynSummaryConfig:
    model: str | None = None
    max_chars: int = DEFAULT_DYN_SUMMARY_MAX_CHARS
    timeout_s: float = DEFAULT_DYN_SUMMARY_TIMEOUT_S

    @property
    def enabled(self) -> bool:
        return bool(self.model)

    @property
    def timeout(self) -> float:
        return self.timeout_s

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        dyn_summary_model: str | None = None,
        dyn_summary_max_chars: int | None = None,
        dyn_summary_timeout: float | None = None,
        dyn_summary_timeout_s: float | None = None,
        settings: ModelSettings | None = None,
    ) -> DynSummaryConfig:
        timeout_values = [
            value for value in (dyn_summary_timeout, dyn_summary_timeout_s) if value is not None
        ]
        if len(timeout_values) == 2 and timeout_values[0] != timeout_values[1]:
            raise DynSummaryConfigError("dyn summary timeout and timeout_s differ")
        raw_model: object
        if dyn_summary_model is not None:
            raw_model = dyn_summary_model
        else:
            env_model = _env_value(env, "HELLEN_DYN_SUMMARY_MODEL")
            if env_model is not None:
                raw_model = env_model
            elif settings is not None:
                raw_model = settings.dyn_summary_model
            else:
                raw_model = None
        model = _parse_model(raw_model)
        raw_chars: object
        if dyn_summary_max_chars is not None:
            raw_chars = dyn_summary_max_chars
        else:
            env_chars = _env_value(env, "HELLEN_DYN_SUMMARY_MAX_CHARS")
            if env_chars is not None:
                raw_chars = env_chars
            elif settings is not None:
                raw_chars = settings.dyn_summary_max_chars
            else:
                raw_chars = None
        max_chars = _parse_positive_int(
            raw_chars,
            "dyn summary max_chars",
            DEFAULT_DYN_SUMMARY_MAX_CHARS,
        )
        if timeout_values:
            raw_timeout: object = timeout_values[0]
        else:
            env_timeout = _env_value(env, "HELLEN_DYN_SUMMARY_TIMEOUT") or _env_value(
                env, "HELLEN_DYN_SUMMARY_TIMEOUT_S"
            )
            if env_timeout is not None:
                raw_timeout = env_timeout
            elif settings is not None:
                raw_timeout = settings.dyn_summary_timeout
            else:
                raw_timeout = None
        timeout_s = _parse_positive_finite(
            raw_timeout,
            "dyn summary timeout",
            DEFAULT_DYN_SUMMARY_TIMEOUT_S,
        )
        return cls(model=model, max_chars=max_chars, timeout_s=timeout_s)

    def make_generator(
        self,
        registry: ModelRegistry | None,
        *,
        provider: IModelProvider | None = None,
        history_loader: Callable[..., Any] | None = None,
        steps_loader: Callable[..., Any] | None = None,
    ) -> ModelDynSummaryGenerator:
        if not self.enabled:
            raise DynSummaryConfigError("dyn summary generator is disabled")
        current = self.model is None or self.model == "on"
        selected = provider if provider is not None and current else None
        if selected is None:
            if registry is None:
                raise DynSummaryConfigError(
                    f"dyn summary model {self.model!r} not found: model registry is unavailable"
                )
            selected = resolve_dyn_summary_provider(registry, self.model or "on")
        return ModelDynSummaryGenerator(
            selected,
            max_chars=self.max_chars,
            timeout_s=self.timeout_s,
            history_loader=history_loader,
            steps_loader=steps_loader,
        )

    def metadata(
        self,
        generator: Any | None = None,
    ) -> dict[str, object]:
        if isinstance(generator, ModelDynSummaryGenerator):
            model: str | None = generator.model_key
            max_chars = generator.max_chars
            timeout_s = generator.timeout_s
        else:
            model = (self.model or "custom") if generator is not None else self.model
            max_chars = self.max_chars
            timeout_s = self.timeout_s
        return {
            "enabled": generator is not None,
            "model": model,
            "max_chars": max_chars,
            "timeout": timeout_s,
        }


def resolve_dyn_summary_provider(
    registry: ModelRegistry,
    model: str,
) -> IModelProvider:
    """Resolve current/default or explicit model provider from ModelRegistry."""
    key = model.strip() if isinstance(model, str) else ""
    if not key or key.lower() in _ON_VALUES:
        fallback: IModelProvider | None = None
        for registration in registry.available:
            provider = registration.provider
            if provider is None:
                continue
            if registration.manifest.provider_id != "echo":
                return provider
            if fallback is None:
                fallback = provider
        if fallback is not None:
            return fallback
        raise DynSummaryConfigError("dyn summary model registry has no executable providers")
    try:
        return registry.provider(key)
    except (ModelNotFoundError, ModelNotExecutableError) as error:
        matches: list[IModelProvider] = []
        for registration in registry.available:
            provider = registration.provider
            if provider is None:
                continue
            manifest = registration.manifest
            if manifest.model == key or manifest.key == key or manifest.provider_id == key:
                matches.append(provider)
        if len(matches) == 1:
            return matches[0]
        raise DynSummaryConfigError(
            f"dyn summary model {key!r} not found in model registry"
        ) from error


def _select_provider(
    provider: IModelProvider | ModelRegistry,
    model: str | None,
) -> IModelProvider:
    if isinstance(provider, ModelRegistry):
        return resolve_dyn_summary_provider(provider, model or "on")
    if (
        callable(getattr(provider, "complete", None))
        or callable(getattr(provider, "respond", None))
        or callable(getattr(provider, "stream", None))
    ):
        return provider
    raise DynSummaryConfigError("dyn summary generator requires IModelProvider or ModelRegistry")


def _json_safe(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _format_step(step: Step) -> str:
    if isinstance(step, ToolStep):
        call = step.tool_call
        result = step.tool_result
        lines = [
            f"[tool_step iteration={step.iteration} tool={call.name} "
            f"call_id={call.id} status={result.status.value}]",
            f"arguments: {_json_safe(call.arguments)}",
        ]
        if result.ok:
            lines.append(f"output: {_json_safe(result.output)}")
        else:
            lines.append(f"error: {result.error or ''} (code={result.error_code or '-'})")
        if step.description:
            lines.append(f"description: {step.description}")
        if step.model_text:
            lines.append(f"model_text: {step.model_text}")
        return "\n".join(lines)
    if isinstance(step, UserInputStep):
        payload = step.text if step.text is not None else step.input
        return (
            f"[user_input message_id={step.message_id} iteration={step.iteration}]\n"
            f"{_json_safe(payload)}"
        )
    return f"[step] {_json_safe(step)}"


def build_dyn_summary_prompt(
    session: Session,
    turns: Sequence[Turn],
    turn_ids: Sequence[TurnId],
    steps_by_turn: Mapping[TurnId, Sequence[Step]],
    *,
    max_chars: int,
    owner: DynOwner | None = None,
) -> str:
    """Build a raw turn/Steps prompt for automatic dynamic summaries."""
    lines = [
        "Write a concise dynamic context summary for the raw conversation turns "
        "and tool steps below.",
        f"Return plain text only, at most {max_chars} characters, without quotes or explanation.",
        f"Session: {session.id}",
        f"Role: {session.role}",
        f"Cwd: {session.cwd}",
        f"Owner: {owner or DynOwner.SHARED}",
        f"Requested turn ids: {', '.join(str(turn_id) for turn_id in turn_ids)}",
        "Raw turns:",
    ]
    if not turns:
        for turn_id in turn_ids:
            lines.append(f"- turn id={turn_id} (raw turn content unavailable)")
    else:
        for index, turn in enumerate(turns):
            finish = turn.finish_reason.value if turn.finish_reason is not None else "-"
            lines.extend(
                [
                    f"[turn {index} id={turn.id} author={turn.author.value} "
                    f"status={turn.status.value} finish={finish} "
                    f"owner={turn.owner}]",
                    turn.text if turn.text else "(empty)",
                ]
            )
    lines.append("Raw steps:")
    has_steps = False
    for turn in turns:
        steps = steps_by_turn.get(turn.id, ())
        if not steps:
            continue
        has_steps = True
        lines.append(f"[steps for turn {turn.id}]")
        for index, step in enumerate(steps, start=1):
            lines.append(f"step {index}:")
            lines.append(_format_step(step))
    if not has_steps:
        lines.append("(no steps)")
    return "\n".join(lines)


def _merge_usage(left: TokenUsage | None, right: TokenUsage | None) -> TokenUsage | None:
    if right is None:
        return left
    if left is None:
        return right
    return TokenUsage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


class ModelDynSummaryGenerator:
    """Model-backed DynSummaryGenerator over raw turns and persisted steps."""

    def __init__(
        self,
        provider: IModelProvider | ModelRegistry,
        *,
        model: str | None = None,
        max_chars: int = DEFAULT_DYN_SUMMARY_MAX_CHARS,
        timeout_s: float = DEFAULT_DYN_SUMMARY_TIMEOUT_S,
        timeout: float | None = None,
        history_loader: Callable[..., Any] | None = None,
        steps_loader: Callable[..., Any] | None = None,
        source: str = DYN_SUMMARY_SOURCE,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise DynSummaryConfigError("dyn summary max_chars must be a positive integer")
        if timeout is not None:
            if timeout_s != DEFAULT_DYN_SUMMARY_TIMEOUT_S and timeout != timeout_s:
                raise DynSummaryConfigError("dyn summary timeout and timeout_s differ")
            timeout_s = timeout
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, int | float)
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0
        ):
            raise DynSummaryConfigError("dyn summary timeout must be a positive finite number")
        if not isinstance(source, str) or not source.strip():
            raise DynSummaryConfigError("dyn summary source must be non-empty")
        self._provider = _select_provider(provider, model)
        self._max_chars = max_chars
        self._timeout_s = float(timeout_s)
        self._history_loader = history_loader
        self._steps_loader = steps_loader
        self._source = source.strip()
        self._clock = clock or (lambda: datetime.now(UTC))

    @property
    def provider(self) -> IModelProvider:
        return self._provider

    @property
    def model_key(self) -> str | None:
        manifest = getattr(self._provider, "manifest", None)
        key = getattr(manifest, "key", None)
        if isinstance(key, str) and key.strip():
            return key
        return None

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def timeout(self) -> float:
        return self._timeout_s

    @property
    def source(self) -> str:
        return self._source

    async def __call__(
        self,
        session: Session,
        turn_ids: Sequence[TurnId],
        owner: DynOwner | None = None,
    ) -> DynSummaryDraft:
        return await self.generate(session, turn_ids, owner)

    async def _load_history(
        self,
        session: Session,
        turn_ids: tuple[TurnId, ...],
    ) -> tuple[Turn, ...]:
        del turn_ids
        loader = self._history_loader
        if loader is not None:
            raw: Any = loader(session.id)
            if inspect.isawaitable(raw):
                raw = await raw
            if raw is None:
                return ()
            return tuple(turn for turn in raw if isinstance(turn, Turn))
        raw_turns = getattr(session, "turns", None)
        if isinstance(raw_turns, Sequence) and not isinstance(raw_turns, str | bytes):
            return tuple(turn for turn in raw_turns if isinstance(turn, Turn))
        return ()

    async def _load_steps(
        self,
        session: Session,
        turn_id: TurnId,
    ) -> tuple[Step, ...]:
        loader = self._steps_loader
        if loader is None:
            return ()
        raw: Any = loader(session.id, turn_id)
        if inspect.isawaitable(raw):
            raw = await raw
        if raw is None:
            return ()
        return tuple(step for step in raw if isinstance(step, ToolStep | UserInputStep))

    async def generate(
        self,
        session: Session,
        turn_ids: Sequence[TurnId],
        owner: DynOwner | None = None,
    ) -> DynSummaryDraft:
        ids = tuple(TurnId(str(turn_id)) for turn_id in turn_ids)
        if not ids:
            raise DynSummaryGeneratorError("dyn summary requires turn ids")
        context_mode = getattr(session, "context_mode", None)
        if (
            context_mode is ContextMode.STATIC
            or getattr(context_mode, "value", context_mode) == "static"
        ):
            raise DynSummaryGeneratorError("dyn summary skipped for static context mode")
        raw_history = await self._load_history(session, ids)
        selected_set = set(ids)
        turns = tuple(turn for turn in raw_history if turn.id in selected_set)
        if raw_history and not turns:
            raise DynSummaryGeneratorError(
                "dyn summary selected turns were not found in session history"
            )
        for turn in turns:
            if turn.author is TurnAuthor.USER and turn.status is not TurnStatus.COMPLETE:
                raise DynSummaryGeneratorError("dyn summary skipped for incomplete user turn")
            if turn.author is TurnAuthor.AGENT and (
                turn.status is not TurnStatus.COMPLETE
                or turn.finish_reason not in {None, FinishReason.STOP}
            ):
                raise DynSummaryGeneratorError(
                    "dyn summary skipped for interrupted or incomplete agent turn"
                )
        steps_by_turn: dict[TurnId, tuple[Step, ...]] = {}
        for turn in turns:
            steps_by_turn[turn.id] = await self._load_steps(session, turn.id)
        prompt = build_dyn_summary_prompt(
            session,
            turns,
            ids,
            steps_by_turn,
            max_chars=self._max_chars,
            owner=owner,
        )
        request = self._chat_request(session, turns, prompt)
        try:
            raw_reply = await asyncio.wait_for(
                self._invoke_provider(request),
                timeout=self._timeout_s,
            )
        except TimeoutError as error:
            raise DynSummaryTimeoutError(
                f"dyn summary model timeout after {self._timeout_s}s"
            ) from error
        except DynSummaryGeneratorError:
            raise
        except Exception as error:  # noqa: BLE001 - harness catches generator errors
            raise DynSummaryGeneratorError(f"dyn summary model failed: {error}") from error
        try:
            return self._draft_from_reply(raw_reply)
        except DynSummaryGeneratorError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DynSummaryGeneratorError(f"invalid dyn summary model result: {error}") from error

    def _chat_request(
        self,
        session: Session,
        turns: tuple[Turn, ...],
        prompt: str,
    ) -> ChatRequest:
        now = turns[0].created_at if turns else self._clock()
        prompt_turn = Turn(
            id=TurnId("dyn-summary-prompt"),
            session_id=session.id,
            author=TurnAuthor.USER,
            text=prompt,
            created_at=now,
        )
        role = Entity(
            id=EntityId("dyn-summary-generator"),
            kind=Kind("role"),
            provenance=Provenance(
                actor=Actor.AGENT,
                source="dyn_summary_generator",
                at=now,
            ),
        )
        return ChatRequest(
            session=session,
            user_turn=prompt_turn,
            role=role,
            history=turns,
            prompt=prompt,
        )

    async def _invoke_provider(self, request: ChatRequest) -> Any:
        complete = getattr(self._provider, "complete", None)
        if callable(complete):
            raw = complete(request)
            if inspect.isawaitable(raw):
                raw = await raw
            return raw
        respond = getattr(self._provider, "respond", None)
        if callable(respond):
            raw = respond(request)
            if inspect.isawaitable(raw):
                raw = await raw
            return raw
        stream = getattr(self._provider, "stream", None)
        if not callable(stream):
            raise DynSummaryGeneratorError(
                "dyn summary provider must implement complete()/respond()/stream()"
            )
        raw_stream = stream(request)
        if inspect.isawaitable(raw_stream):
            raw_stream = await raw_stream
        text_parts: list[str] = []
        usage: TokenUsage | None = None
        chunks: list[Any] = []
        if hasattr(raw_stream, "__aiter__"):
            async for chunk in raw_stream:
                chunks.append(chunk)
        elif hasattr(raw_stream, "__iter__") and not isinstance(raw_stream, str | bytes | Mapping):
            chunks.extend(raw_stream)
        else:
            chunks.append(raw_stream)
        for chunk in chunks:
            if isinstance(chunk, StreamChunk | ResponderReply):
                text_parts.append(chunk.text)
                usage = _merge_usage(usage, chunk.usage)
            elif isinstance(chunk, str):
                text_parts.append(chunk)
            else:
                chunk_text = getattr(chunk, "text", None)
                if isinstance(chunk_text, str):
                    text_parts.append(chunk_text)
                chunk_usage = getattr(chunk, "usage", None)
                if isinstance(chunk_usage, TokenUsage):
                    usage = _merge_usage(usage, chunk_usage)
        if not text_parts:
            raise DynSummaryGeneratorError("dyn summary provider stream returned no text")
        return ResponderReply(text="".join(text_parts), usage=usage)

    def _draft_from_reply(self, raw: Any) -> DynSummaryDraft:
        structured: DynSummaryDraft | None = None
        usage: TokenUsage | None = None
        raw_text: str | None = None
        if isinstance(raw, ResponderReply):
            raw_text = raw.text
            usage = raw.usage
        elif isinstance(raw, str):
            raw_text = raw
        elif isinstance(raw, DynSummaryDraft):
            structured = raw
        elif isinstance(raw, Mapping):
            structured = parse_dyn_summary_draft(raw)
            usage = structured.usage
        else:
            raw_text = getattr(raw, "text", None)
            candidate_usage = getattr(raw, "usage", None)
            if isinstance(candidate_usage, TokenUsage):
                usage = candidate_usage
            if not isinstance(raw_text, str):
                raise DynSummaryGeneratorError("dyn summary provider returned an invalid response")
        status = DynStatus.ACTIVE
        source = self._source
        if structured is not None:
            text = structured.text.strip()
            status = structured.status
            if structured.usage is not None and usage is None:
                usage = structured.usage
            if structured.source:
                source = structured.source
        else:
            assert raw_text is not None
            stripped = raw_text.strip()
            parsed = self._parse_structured_text(stripped)
            if parsed is not None:
                text = parsed.text.strip()
                status = parsed.status
                if parsed.usage is not None and usage is None:
                    usage = parsed.usage
                if parsed.source:
                    source = parsed.source
            else:
                text = stripped
        if not text:
            raise DynSummaryGeneratorError("dyn summary model returned empty text")
        if len(text) > self._max_chars:
            text = text[: self._max_chars].rstrip()
            status = DynStatus.PARTIAL
        if not text:
            raise DynSummaryGeneratorError("dyn summary model returned empty text")
        return DynSummaryDraft(text=text, status=status, usage=usage, source=source)

    @staticmethod
    def _parse_structured_text(text: str) -> DynSummaryDraft | None:
        if not text.startswith("{"):
            return None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, Mapping):
            return None
        if not any(key in payload for key in ("text", "summary", "content")):
            return None
        return parse_dyn_summary_draft(payload)


def fallback_dyn_summary_registry(*, discover: bool) -> ModelRegistry:
    return ModelRegistry(
        entry_points_iter=None if discover else [],
        builtins=[EchoModelProvider()],
    )


RuntimeDynSummaryGenerator = ModelDynSummaryGenerator


__all__ = [
    "DEFAULT_DYN_SUMMARY_MAX_CHARS",
    "DEFAULT_DYN_SUMMARY_TIMEOUT_S",
    "DYN_SUMMARY_SOURCE",
    "DynSummaryConfig",
    "DynSummaryConfigError",
    "ModelDynSummaryGenerator",
    "RuntimeDynSummaryGenerator",
    "build_dyn_summary_prompt",
    "fallback_dyn_summary_registry",
    "resolve_dyn_summary_provider",
]
