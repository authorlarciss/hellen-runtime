"""Runtime HTTP model provider configuration (env + explicit overrides)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hellen_harness.psi.contracts.alpha import IModelProvider
from hellen_harness.psi.contracts.beta import DEFAULT_MAX_RESULT_TOKENS
from hellen_harness.psi.contracts.delta import AgentResolver
from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_runtime.description_config import (
    DEFAULT_DESCRIPTION_MAX_CHARS,
    DEFAULT_DESCRIPTION_TIMEOUT,
    DescriptionConfig,
)
from hellen_runtime.dyn_summary import (
    DEFAULT_DYN_SUMMARY_MAX_CHARS,
    DEFAULT_DYN_SUMMARY_TIMEOUT_S,
    DynSummaryConfig,
)

if TYPE_CHECKING:
    from hellen_runtime.model_settings import ModelSettings

DEFAULT_TIMEOUT = 60.0
DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_MAX_OUTPUT = 1024
DEFAULT_TOKENIZER = "heuristic"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Resolved HTTP model config; api_key is excluded from repr/log output."""

    url: str | None = None
    model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    timeout: float = DEFAULT_TIMEOUT
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_output: int = DEFAULT_MAX_OUTPUT
    tokenizer: str | None = DEFAULT_TOKENIZER
    tools: tuple[str, ...] | bool = ()
    description_model: str | None = None
    description_max_chars: int = DEFAULT_DESCRIPTION_MAX_CHARS
    description_timeout: float = DEFAULT_DESCRIPTION_TIMEOUT
    dyn_summary_model: str | None = None
    dyn_summary_max_chars: int = DEFAULT_DYN_SUMMARY_MAX_CHARS
    dyn_summary_timeout: float = DEFAULT_DYN_SUMMARY_TIMEOUT_S
    tool_max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS

    @property
    def configured(self) -> bool:
        return bool(self.url and self.model)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        model_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        model_timeout: float | None = None,
        timeout: float | None = None,
        model_context_window: int | None = None,
        context_window: int | None = None,
        model_max_output: int | None = None,
        max_output: int | None = None,
        model_tokenizer: str | None = None,
        tokenizer: str | None = None,
        description_model: str | None = None,
        description_max_chars: int | None = None,
        description_timeout: float | None = None,
        dyn_summary_model: str | None = None,
        dyn_summary_max_chars: int | None = None,
        dyn_summary_timeout: float | None = None,
        dyn_summary_timeout_s: float | None = None,
        tool_max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS,
        settings: ModelSettings | None = None,
    ) -> ModelConfig:
        description = DescriptionConfig.from_sources(
            env,
            description_model=description_model,
            description_max_chars=description_max_chars,
            description_timeout=description_timeout,
            settings=settings,
        )
        dyn_summary = DynSummaryConfig.from_sources(
            env,
            dyn_summary_model=dyn_summary_model,
            dyn_summary_max_chars=dyn_summary_max_chars,
            dyn_summary_timeout=dyn_summary_timeout,
            dyn_summary_timeout_s=dyn_summary_timeout_s,
            settings=settings,
        )
        if tool_max_result_tokens is not None and (
            isinstance(tool_max_result_tokens, bool)
            or not isinstance(tool_max_result_tokens, int)
            or tool_max_result_tokens < 1
        ):
            raise ValueError("max_result_tokens must be a positive integer or None")
        raw_url = _pick(
            model_url,
            _env_value(env, "HELLEN_MODEL_URL"),
            settings.url if settings is not None else None,
        )
        raw_model = _pick(
            model,
            _env_value(env, "HELLEN_MODEL_MODEL"),
            settings.model if settings is not None else None,
        )
        url = _optional_text(raw_url)
        model_name = _optional_text(raw_model)
        if not url or not model_name:
            return cls(
                url=url,
                model=model_name,
                description_model=description.model,
                description_max_chars=description.max_chars,
                description_timeout=description.timeout,
                dyn_summary_model=dyn_summary.model,
                dyn_summary_max_chars=dyn_summary.max_chars,
                dyn_summary_timeout=dyn_summary.timeout_s,
                tool_max_result_tokens=tool_max_result_tokens,
            )
        raw_key = _pick(
            api_key,
            _env_value(env, "HELLEN_MODEL_API_KEY"),
            settings.api_key if settings is not None else None,
        )
        raw_timeout = _pick(
            model_timeout,
            timeout,
            _env_value(env, "HELLEN_MODEL_TIMEOUT"),
            settings.timeout if settings is not None else None,
        )
        raw_context = _pick(
            model_context_window,
            context_window,
            _env_value(env, "HELLEN_MODEL_CONTEXT_WINDOW"),
            settings.context_window if settings is not None else None,
        )
        raw_output = _pick(
            model_max_output,
            max_output,
            _env_value(env, "HELLEN_MODEL_MAX_OUTPUT"),
            settings.max_output if settings is not None else None,
        )
        env_tokenizer = _env_value(env, "HELLEN_MODEL_TOKENIZER")
        if model_tokenizer is not None:
            token = _optional_text(model_tokenizer, default=DEFAULT_TOKENIZER)
        elif tokenizer is not None:
            token = _optional_text(tokenizer, default=DEFAULT_TOKENIZER)
        elif env_tokenizer is not None:
            token = _optional_text(env_tokenizer, default=DEFAULT_TOKENIZER)
        elif settings is not None:
            token = settings.tokenizer
        else:
            token = DEFAULT_TOKENIZER

        resolved_timeout = _positive_float(raw_timeout, "model timeout", DEFAULT_TIMEOUT)
        resolved_context = _positive_int(
            raw_context,
            "model context_window",
            DEFAULT_CONTEXT_WINDOW,
        )
        resolved_output = _positive_int(raw_output, "model max_output", DEFAULT_MAX_OUTPUT)
        if resolved_output > resolved_context:
            raise ValueError("model max_output cannot exceed context_window")
        secret = _optional_text(raw_key)
        return cls(
            url=url,
            model=model_name,
            api_key=secret,
            timeout=resolved_timeout,
            context_window=resolved_context,
            max_output=resolved_output,
            tokenizer=token,
            tools=settings.tools if settings is not None else (),
            description_model=description.model,
            description_max_chars=description.max_chars,
            description_timeout=description.timeout,
            dyn_summary_model=dyn_summary.model,
            dyn_summary_max_chars=dyn_summary.max_chars,
            dyn_summary_timeout=dyn_summary.timeout_s,
            tool_max_result_tokens=tool_max_result_tokens,
        )

    def make_provider(self, *, blob_store: IBlobStore | None = None) -> IModelProvider:
        if not self.configured:
            raise ValueError("HTTP model provider requires both url and model")
        assert self.url is not None and self.model is not None
        return AgentResolver().make_http_model_provider(
            self.url,
            self.model,
            api_key=self.api_key,
            timeout=self.timeout,
            context_window=self.context_window,
            max_output=self.max_output,
            tokenizer=self.tokenizer,
            tools=self.tools if isinstance(self.tools, bool) else True,
            blob_store=blob_store,
        )


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value is not None and value.strip() else None


def _pick(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


def _optional_text(value: object, *, default: str | None = None) -> str | None:
    if value is None:
        return default
    if not isinstance(value, str):
        value = str(value)
    stripped = value.strip()
    return stripped if stripped else None


def _positive_float(value: object, name: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{name} must be a positive number")
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number") from error
    if number <= 0:
        raise ValueError(f"{name} must be a positive number")
    return number


def _positive_int(value: object, name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return number


__all__ = ["DEFAULT_CONTEXT_WINDOW", "DEFAULT_MAX_OUTPUT", "DEFAULT_TIMEOUT", "ModelConfig"]
