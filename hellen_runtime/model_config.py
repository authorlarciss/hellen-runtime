"""Runtime HTTP model provider configuration (env + explicit overrides)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from hellen_harness.psi.contracts.alpha import IModelProvider
from hellen_harness.psi.contracts.delta import AgentResolver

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
    ) -> ModelConfig:
        raw_url = model_url if model_url is not None else env.get("HELLEN_MODEL_URL")
        raw_model = model if model is not None else env.get("HELLEN_MODEL_MODEL")
        url = _optional_text(raw_url)
        model_name = _optional_text(raw_model)
        if not url or not model_name:
            return cls(url=url, model=model_name)
        raw_key = api_key if api_key is not None else env.get("HELLEN_MODEL_API_KEY")
        raw_timeout = _first_not_none(
            model_timeout,
            timeout,
            _env_value(env, "HELLEN_MODEL_TIMEOUT"),
        )
        raw_context = _first_not_none(
            model_context_window,
            context_window,
            _env_value(env, "HELLEN_MODEL_CONTEXT_WINDOW"),
        )
        raw_output = _first_not_none(
            model_max_output,
            max_output,
            _env_value(env, "HELLEN_MODEL_MAX_OUTPUT"),
        )
        raw_tokenizer = _first_not_none(
            model_tokenizer,
            tokenizer,
            _env_value(env, "HELLEN_MODEL_TOKENIZER"),
        )

        resolved_timeout = _positive_float(raw_timeout, "model timeout", DEFAULT_TIMEOUT)
        resolved_context = _positive_int(
            raw_context,
            "model context_window",
            DEFAULT_CONTEXT_WINDOW,
        )
        resolved_output = _positive_int(raw_output, "model max_output", DEFAULT_MAX_OUTPUT)
        if resolved_output > resolved_context:
            raise ValueError("model max_output cannot exceed context_window")
        token = _optional_text(raw_tokenizer, default=DEFAULT_TOKENIZER)
        secret = _optional_text(raw_key)
        return cls(
            url=url,
            model=model_name,
            api_key=secret,
            timeout=resolved_timeout,
            context_window=resolved_context,
            max_output=resolved_output,
            tokenizer=token,
        )

    def make_provider(self) -> IModelProvider:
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
        )


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value is not None and value.strip() else None


def _first_not_none(*values: object) -> object:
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
