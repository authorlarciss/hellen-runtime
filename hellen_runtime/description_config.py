"""Opt-in ToolDescriptionGenerator configuration and metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hellen_harness.psi.contracts.alpha import IModelProvider
from hellen_harness.psi.contracts.beta import (
    EchoModelProvider,
    ModelNotExecutableError,
    ModelNotFoundError,
    ModelRegistry,
    ToolDescriptionGenerator,
)

if TYPE_CHECKING:
    from hellen_runtime.model_settings import ModelSettings

DEFAULT_DESCRIPTION_MAX_CHARS = 120
DEFAULT_DESCRIPTION_TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class DescriptionConfig:
    model: str | None = None
    max_chars: int = DEFAULT_DESCRIPTION_MAX_CHARS
    timeout: float = DEFAULT_DESCRIPTION_TIMEOUT

    @property
    def enabled(self) -> bool:
        return bool(self.model)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        description_model: str | None = None,
        description_max_chars: int | None = None,
        description_timeout: float | None = None,
        settings: ModelSettings | None = None,
    ) -> DescriptionConfig:
        raw_model: object
        if description_model is not None:
            raw_model = description_model
        else:
            env_model = _env_value(env, "HELLEN_DESCRIPTION_MODEL")
            raw_model = (
                env_model
                if env_model is not None
                else settings.description_model
                if settings is not None
                else None
            )
        model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
        raw_chars: object
        if description_max_chars is not None:
            raw_chars = description_max_chars
        else:
            env_chars = _env_value(env, "HELLEN_DESCRIPTION_MAX_CHARS")
            raw_chars = (
                env_chars
                if env_chars is not None
                else settings.description_max_chars
                if settings is not None
                else None
            )
        raw_timeout: object
        if description_timeout is not None:
            raw_timeout = description_timeout
        else:
            env_timeout = _env_value(env, "HELLEN_DESCRIPTION_TIMEOUT")
            raw_timeout = (
                env_timeout
                if env_timeout is not None
                else settings.description_timeout
                if settings is not None
                else None
            )
        max_chars = _positive_int(
            raw_chars,
            "description max_chars",
            DEFAULT_DESCRIPTION_MAX_CHARS,
        )
        timeout = _positive_finite(
            raw_timeout,
            "description timeout",
            DEFAULT_DESCRIPTION_TIMEOUT,
        )
        return cls(model=model, max_chars=max_chars, timeout=timeout)

    def make_generator(
        self,
        registry: ModelRegistry | None,
    ) -> ToolDescriptionGenerator:
        if not self.enabled:
            raise ValueError("description generator is disabled")
        if registry is None:
            raise ValueError(
                f"description model {self.model!r} not found: model registry is unavailable"
            )
        provider = resolve_description_provider(registry, self.model or "")
        return ToolDescriptionGenerator(
            provider,
            max_chars=self.max_chars,
            timeout=self.timeout,
        )

    def metadata(self, generator: ToolDescriptionGenerator | None = None) -> dict[str, object]:
        provider = generator.provider if generator is not None else None
        model = provider.manifest.key if provider is not None else self.model
        return {
            "enabled": generator is not None,
            "model": model,
            "max_chars": (generator.max_chars if generator is not None else self.max_chars),
            "timeout": generator.timeout if generator is not None else self.timeout,
        }


def resolve_description_provider(
    registry: ModelRegistry,
    model: str,
) -> IModelProvider:
    """Resolve provider/model key, provider id, or bare model via model registry."""
    key = model.strip()
    if not key:
        raise ValueError("description model must be non-empty")
    try:
        return registry.provider(key)
    except (ModelNotFoundError, ModelNotExecutableError) as error:
        if "/" not in key:
            matches: list[IModelProvider] = []
            for registration in registry.available:
                provider = registration.provider
                if provider is None:
                    continue
                if registration.manifest.model == key or registration.manifest.key == key:
                    matches.append(provider)
            if len(matches) == 1:
                return matches[0]
        raise ValueError(f"description model {key!r} not found in model registry") from error


def fallback_description_registry(*, discover: bool) -> ModelRegistry:
    """Registry used when an HTTP/custom text model was not configured."""
    return ModelRegistry(
        entry_points_iter=None if discover else [],
        builtins=[EchoModelProvider()],
    )


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value is not None and value.strip() else None


def _positive_int(value: object, name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if number < 1:
        raise ValueError(f"{name} must be a positive integer")
    return number


def _positive_finite(value: object, name: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{name} must be a positive number")
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive number")
    return number


__all__ = [
    "DEFAULT_DESCRIPTION_MAX_CHARS",
    "DEFAULT_DESCRIPTION_TIMEOUT",
    "DescriptionConfig",
    "fallback_description_registry",
    "resolve_description_provider",
]
