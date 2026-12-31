"""Runtime HTTP embedding provider configuration (env + explicit overrides)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from hellen_harness.psi.contracts.alpha import (
    DEFAULT_BATCH,
    DEFAULT_HTTP_TIMEOUT_S,
    EmbeddingModelSpec,
    EmbeddingProviderRegistry,
    EmbeddingValidationError,
    HttpEmbeddingConfig,
    HttpEmbeddingProvider,
    LocalEmbeddingConfig,
    LocalSentenceTransformerProvider,
)

_UNSET = object()
DEFAULT_PROVIDER_ID = "http"


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Resolved HTTP embedding provider config; api_key excluded from repr."""

    url: str | None = None
    model: str | None = None
    model_key: str | None = None
    provider_id: str | None = None
    api_key: str | None = field(default=None, repr=False)
    dimension: int | None = None
    dtype: str | None = None
    normalized: bool | None = None
    timeout: float | None = None
    batch: int | None = None

    @property
    def configured(self) -> bool:
        return bool(self.url and self.model)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        embedding_url: object = _UNSET,
        embedding_model: object = _UNSET,
        embedding_model_key: object = _UNSET,
        embedding_provider_id: object = _UNSET,
        embedding_api_key: object = _UNSET,
        embedding_dimension: object = _UNSET,
        embedding_timeout: object = _UNSET,
        embedding_normalized: object = _UNSET,
        embedding_batch: object = _UNSET,
    ) -> EmbeddingConfig:
        if (
            embedding_url is not _UNSET
            and isinstance(embedding_url, str)
            and not embedding_url.strip()
        ):
            raise ValueError("embedding_url must be a non-empty string or None")
        raw_url = _source(
            embedding_url,
            env,
            "HELLEN_EMBEDDING_URL",
        )
        url = _optional_text(raw_url, "embedding_url")
        if url is None:
            return cls(
                provider_id=None,
                dimension=None,
                dtype=None,
                normalized=None,
                timeout=None,
                batch=None,
            )
        raw_model = _source(
            embedding_model,
            env,
            "HELLEN_EMBEDDING_MODEL",
        )
        model = _optional_text(raw_model, "embedding_model")
        if model is None:
            raise ValueError("embedding_model is required when embedding_url is set")
        if (
            embedding_model_key is not _UNSET
            and isinstance(embedding_model_key, str)
            and not embedding_model_key.strip()
        ):
            raise ValueError("embedding_model_key must be a non-empty string or None")
        raw_model_key = _source(
            embedding_model_key,
            env,
            "HELLEN_EMBEDDING_MODEL_KEY",
        )
        model_key = _optional_text(raw_model_key, "embedding_model_key")
        raw_provider = _source(
            embedding_provider_id,
            env,
            "HELLEN_EMBEDDING_PROVIDER_ID",
        )
        if raw_provider is None:
            provider_id = DEFAULT_PROVIDER_ID
        elif not isinstance(raw_provider, str):
            raise ValueError("embedding_provider_id must be a string")
        elif not raw_provider.strip():
            provider_id = "" if embedding_provider_id is not _UNSET else DEFAULT_PROVIDER_ID
        else:
            provider_id = raw_provider
        raw_key = _source(
            embedding_api_key,
            env,
            "HELLEN_EMBEDDING_API_KEY",
        )
        if raw_key is not None and not isinstance(raw_key, str):
            raise ValueError("embedding_api_key must be a string or None")
        api_key = raw_key
        raw_dimension = _source(
            embedding_dimension,
            env,
            "HELLEN_EMBEDDING_DIMENSION",
        )
        dimension = _positive_int(raw_dimension, "embedding dimension", 64)
        raw_timeout = _source(
            embedding_timeout,
            env,
            "HELLEN_EMBEDDING_TIMEOUT",
        )
        timeout = _positive_float(raw_timeout, "embedding timeout", DEFAULT_HTTP_TIMEOUT_S)
        raw_normalized = _source(
            embedding_normalized,
            env,
            "HELLEN_EMBEDDING_NORMALIZED",
        )
        normalized = _parse_bool(raw_normalized, "embedding normalized", True)
        raw_batch = _source(
            embedding_batch,
            env,
            "HELLEN_EMBEDDING_BATCH",
        )
        batch = _positive_int(raw_batch, "embedding batch", DEFAULT_BATCH)
        try:
            http_config = HttpEmbeddingConfig(
                url=url,
                model=model,
                model_key=model_key,
                provider_id=provider_id,
                dimension=dimension,
                dtype="float32",
                normalized=normalized,
                timeout=timeout,
                batch=batch,
                api_key=api_key,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid HTTP embedding config: {error}") from error
        return cls(
            url=http_config.url,
            model=http_config.model,
            model_key=http_config.model_key,
            provider_id=http_config.provider_id,
            api_key=http_config.api_key,
            dimension=http_config.dimension,
            dtype=http_config.dtype,
            normalized=http_config.normalized,
            timeout=http_config.timeout,
            batch=http_config.batch,
        )

    def to_http_config(self) -> HttpEmbeddingConfig:
        if not self.configured:
            raise ValueError("HTTP embedding provider is not configured")
        assert self.url is not None
        assert self.model is not None
        try:
            return HttpEmbeddingConfig(
                url=self.url,
                model=self.model,
                model_key=self.model_key,
                provider_id=self.provider_id or DEFAULT_PROVIDER_ID,
                dimension=self.dimension or 64,
                dtype=self.dtype or "float32",
                normalized=bool(self.normalized),
                timeout=self.timeout or DEFAULT_HTTP_TIMEOUT_S,
                batch=self.batch or DEFAULT_BATCH,
                api_key=self.api_key,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid HTTP embedding config: {error}") from error

    def make_provider(self) -> HttpEmbeddingProvider | None:
        if not self.configured:
            return None
        try:
            return HttpEmbeddingProvider(self.to_http_config())
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid HTTP embedding provider: {error}") from error

    def metadata(self) -> dict[str, object]:
        if not self.configured:
            return {
                "enabled": False,
                "url": None,
                "model": None,
                "model_key": None,
                "provider_id": None,
                "dimension": None,
                "dtype": None,
                "normalized": None,
                "timeout": None,
                "batch": None,
                "api_key_set": False,
            }
        assert self.model_key is not None
        assert self.provider_id is not None
        assert self.dimension is not None
        assert self.dtype is not None
        assert self.normalized is not None
        assert self.timeout is not None
        assert self.batch is not None
        return {
            "enabled": True,
            "url": self.url,
            "model": self.model,
            "model_key": self.model_key,
            "provider_id": self.provider_id,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "timeout": self.timeout,
            "batch": self.batch,
            "api_key_set": self.api_key is not None,
        }


def _source(value: object, env: Mapping[str, str], env_name: str) -> object:
    if value is not _UNSET:
        return value
    raw = env.get(env_name)
    if raw is None or not str(raw).strip():
        return None
    return raw


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    stripped = value.strip()
    return stripped if stripped else None


def _positive_int(value: object, name: str, default: int) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError as error:
            raise ValueError(f"{name} must be a positive integer") from error
    else:
        raise ValueError(f"{name} must be a positive integer")
    if number < 1:
        raise ValueError(f"{name} must be a positive integer")
    return number


def _positive_float(value: object, name: str, default: float) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive finite number") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _parse_bool(value: object, name: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return default
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class LocalEmbeddingProviderConfig:
    """Resolved local sentence-transformers embedding config."""

    model_name: str | None = None
    model_id: str | None = None
    model_key: str | None = None
    provider_id: str | None = None
    dimension: int | None = None
    dtype: str | None = None
    normalized: bool | None = None
    device: str | None = None
    batch: int | None = None

    @property
    def configured(self) -> bool:
        return bool(self.model_name)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        embedding_local_model: object = _UNSET,
        embedding_local_model_key: object = _UNSET,
        embedding_local_dimension: object = _UNSET,
        embedding_local_normalized: object = _UNSET,
        embedding_local_device: object = _UNSET,
        embedding_local_batch: object = _UNSET,
        embedding_local_loader: Callable[..., Any] | None = None,
    ) -> LocalEmbeddingProviderConfig:
        if embedding_local_loader is not None and not callable(embedding_local_loader):
            raise ValueError("embedding_local_loader must be callable or None")
        if (
            embedding_local_model is not _UNSET
            and isinstance(embedding_local_model, str)
            and not embedding_local_model.strip()
        ):
            raise ValueError("embedding_local_model must be a non-empty string or None")
        raw_model = _source(
            embedding_local_model,
            env,
            "HELLEN_EMBEDDING_LOCAL_MODEL",
        )
        model_name = _optional_text(raw_model, "embedding_local_model")
        if model_name is None:
            return cls(
                provider_id=None,
                dtype=None,
                normalized=None,
                device=None,
                batch=None,
            )
        if (
            embedding_local_model_key is not _UNSET
            and isinstance(embedding_local_model_key, str)
            and not embedding_local_model_key.strip()
        ):
            raise ValueError("embedding_local_model_key must be a non-empty string or None")
        raw_key = _source(
            embedding_local_model_key,
            env,
            "HELLEN_EMBEDDING_LOCAL_MODEL_KEY",
        )
        model_key = _optional_text(raw_key, "embedding_local_model_key")
        raw_dimension = _source(
            embedding_local_dimension,
            env,
            "HELLEN_EMBEDDING_LOCAL_DIMENSION",
        )
        dimension = _optional_positive_int(raw_dimension, "embedding local dimension")
        raw_normalized = _source(
            embedding_local_normalized,
            env,
            "HELLEN_EMBEDDING_LOCAL_NORMALIZED",
        )
        normalized = _parse_bool(raw_normalized, "embedding local normalized", True)
        raw_device = _source(
            embedding_local_device,
            env,
            "HELLEN_EMBEDDING_LOCAL_DEVICE",
        )
        explicit_device = embedding_local_device is not _UNSET
        if raw_device is None:
            device: str | None = None if explicit_device else "cpu"
        elif not isinstance(raw_device, str):
            raise ValueError("embedding_local_device must be a string or None")
        else:
            device = raw_device
        raw_batch = _source(
            embedding_local_batch,
            env,
            "HELLEN_EMBEDDING_LOCAL_BATCH",
        )
        batch = _positive_int(raw_batch, "embedding local batch", DEFAULT_BATCH)
        try:
            local_config = LocalEmbeddingConfig(
                model_name=model_name,
                model_key=model_key,
                provider_id="local",
                dimension=dimension,
                normalized=normalized,
                device=device,
                batch=batch,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid local embedding config: {error}") from error
        return cls(
            model_name=local_config.model_name,
            model_id=local_config.model_id,
            model_key=local_config.model_key,
            provider_id=local_config.provider_id,
            dimension=local_config.dimension,
            dtype=local_config.dtype,
            normalized=local_config.normalized,
            device=local_config.device,
            batch=local_config.batch,
        )

    def to_local_config(self) -> LocalEmbeddingConfig:
        if not self.configured:
            raise ValueError("local embedding provider is not configured")
        assert self.model_name is not None
        try:
            return LocalEmbeddingConfig(
                model_name=self.model_name,
                model_key=self.model_key,
                provider_id=self.provider_id or "local",
                dimension=self.dimension,
                normalized=bool(self.normalized),
                device=self.device,
                batch=self.batch or DEFAULT_BATCH,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid local embedding config: {error}") from error

    def metadata(self) -> dict[str, object]:
        if not self.configured:
            return {
                "enabled": False,
                "model_name": None,
                "model_id": None,
                "model_key": None,
                "provider_id": None,
                "dimension": None,
                "dtype": None,
                "normalized": None,
                "device": None,
                "batch": None,
            }
        return {
            "enabled": True,
            "model_name": self.model_name,
            "model_id": self.model_id,
            "model_key": self.model_key,
            "provider_id": self.provider_id,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "device": self.device,
            "batch": self.batch,
        }


def register_local_embedding_provider(
    registry: EmbeddingProviderRegistry,
    config: LocalEmbeddingProviderConfig,
    *,
    loader: Callable[..., Any] | None = None,
) -> LocalSentenceTransformerProvider | None:
    """Construct and register local provider, preserving lazy dimension load."""
    if not config.configured:
        return None
    if loader is not None and not callable(loader):
        raise ValueError("embedding_local_loader must be callable or None")
    local_config = config.to_local_config()
    try:
        provider = LocalSentenceTransformerProvider(
            local_config,
            model_loader=loader,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid local embedding provider: {error}") from error
    if local_config.dimension is None:
        placeholder = EmbeddingModelSpec(
            provider_id=local_config.provider_id,
            model_id=local_config.model_id or local_config.model_name,
            model_key=local_config.model_key
            or (f"{local_config.provider_id}@{local_config.model_id or local_config.model_name}"),
            modality=local_config.modality,
            dimension=1,
            dtype=local_config.dtype,
            normalized=local_config.normalized,
            max_tokens=local_config.max_tokens,
            batch=local_config.batch,
        )
        object.__setattr__(provider, "_spec", placeholder)
        try:
            registry.register(provider)
        except Exception as error:
            raise ValueError(f"invalid local embedding provider config: {error}") from error
        finally:
            object.__setattr__(provider, "_spec", None)
    else:
        try:
            registry.register(provider)
        except Exception as error:
            if isinstance(error, EmbeddingValidationError):
                raise ValueError(f"invalid local embedding provider config: {error}") from error
            raise ValueError(f"invalid local embedding provider config: {error}") from error
    return provider


def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _positive_int(value, name, 1)


__all__ = [
    "DEFAULT_PROVIDER_ID",
    "EmbeddingConfig",
    "LocalEmbeddingProviderConfig",
    "register_local_embedding_provider",
]
