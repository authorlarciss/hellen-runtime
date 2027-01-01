"""Runtime HTTP embedding provider configuration (env + explicit overrides)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hellen_harness.psi.contracts.alpha import (
    DEFAULT_BATCH,
    DEFAULT_HTTP_TIMEOUT_S,
    DEFAULT_MAX_TOKENS,
    EmbeddingModelSpec,
    EmbeddingProviderRegistry,
    EmbeddingValidationError,
    HttpEmbeddingConfig,
    HttpEmbeddingProvider,
    LocalEmbeddingConfig,
    LocalSentenceTransformerProvider,
    OnnxEmbeddingConfig,
    OnnxEmbeddingProvider,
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
        registration_spec = EmbeddingModelSpec(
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
        object.__setattr__(provider, "_spec", registration_spec)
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


@dataclass(frozen=True, slots=True)
class OnnxEmbeddingProviderConfig:
    """Resolved local ONNX Runtime embedding config."""

    model_path: str | None = None
    model_id: str | None = None
    model_key: str | None = None
    provider_id: str | None = None
    dimension: int | None = None
    dtype: str | None = None
    normalized: bool | None = None
    max_tokens: int | None = None
    batch: int | None = None
    input_names: dict[str, str] | None = None
    output_name: str | None = None
    pooling: str | None = None
    tokenizer_path: str | None = None
    modality: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.model_path)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        embedding_onnx_model_path: object = _UNSET,
        embedding_onnx_model_id: object = _UNSET,
        embedding_onnx_model_key: object = _UNSET,
        embedding_onnx_dimension: object = _UNSET,
        embedding_onnx_normalized: object = _UNSET,
        embedding_onnx_max_tokens: object = _UNSET,
        embedding_onnx_batch: object = _UNSET,
        embedding_onnx_input_names: object = _UNSET,
        embedding_onnx_output_name: object = _UNSET,
        embedding_onnx_pooling: object = _UNSET,
        embedding_onnx_tokenizer_path: object = _UNSET,
        embedding_onnx_session_loader: Callable[..., Any] | None = None,
        embedding_onnx_tokenizer_loader: Callable[..., Any] | None = None,
    ) -> OnnxEmbeddingProviderConfig:
        if embedding_onnx_session_loader is not None and not callable(
            embedding_onnx_session_loader
        ):
            raise ValueError("embedding_onnx_session_loader must be callable or None")
        if embedding_onnx_tokenizer_loader is not None and not callable(
            embedding_onnx_tokenizer_loader
        ):
            raise ValueError("embedding_onnx_tokenizer_loader must be callable or None")
        raw_model_path = _source(
            embedding_onnx_model_path,
            env,
            "HELLEN_EMBEDDING_ONNX_MODEL_PATH",
        )
        model_path = _onnx_path_text(raw_model_path, "embedding_onnx_model_path")
        if model_path is None:
            return cls(
                provider_id=None,
                dtype=None,
                normalized=None,
                max_tokens=None,
                batch=None,
                output_name=None,
                pooling=None,
                modality=None,
            )
        raw_model_id = _source(
            embedding_onnx_model_id,
            env,
            "HELLEN_EMBEDDING_ONNX_MODEL_ID",
        )
        model_id = _optional_trimmed_text(
            raw_model_id,
            "embedding_onnx_model_id",
            explicit=embedding_onnx_model_id is not _UNSET,
        )
        raw_model_key = _source(
            embedding_onnx_model_key,
            env,
            "HELLEN_EMBEDDING_ONNX_MODEL_KEY",
        )
        model_key = _optional_trimmed_text(
            raw_model_key,
            "embedding_onnx_model_key",
            explicit=embedding_onnx_model_key is not _UNSET,
        )
        raw_dimension = _source(
            embedding_onnx_dimension,
            env,
            "HELLEN_EMBEDDING_ONNX_DIMENSION",
        )
        dimension = _optional_positive_int(raw_dimension, "embedding ONNX dimension")
        raw_normalized = _source(
            embedding_onnx_normalized,
            env,
            "HELLEN_EMBEDDING_ONNX_NORMALIZED",
        )
        normalized = _parse_bool(raw_normalized, "embedding ONNX normalized", True)
        raw_max_tokens = _source(
            embedding_onnx_max_tokens,
            env,
            "HELLEN_EMBEDDING_ONNX_MAX_TOKENS",
        )
        max_tokens = _positive_int(
            raw_max_tokens,
            "embedding ONNX max_tokens",
            DEFAULT_MAX_TOKENS,
        )
        raw_batch = _source(
            embedding_onnx_batch,
            env,
            "HELLEN_EMBEDDING_ONNX_BATCH",
        )
        batch = _positive_int(raw_batch, "embedding ONNX batch", DEFAULT_BATCH)
        raw_input_names = _source(
            embedding_onnx_input_names,
            env,
            "HELLEN_EMBEDDING_ONNX_INPUT_NAMES",
        )
        input_names = _parse_onnx_input_names(
            raw_input_names,
            "embedding_onnx_input_names",
            explicit=embedding_onnx_input_names is not _UNSET,
        )
        raw_output_name = _source(
            embedding_onnx_output_name,
            env,
            "HELLEN_EMBEDDING_ONNX_OUTPUT_NAME",
        )
        output_name = _text_with_default(
            raw_output_name,
            "embedding_onnx_output_name",
            "last_hidden_state",
            explicit=embedding_onnx_output_name is not _UNSET,
        )
        raw_pooling = _source(
            embedding_onnx_pooling,
            env,
            "HELLEN_EMBEDDING_ONNX_POOLING",
        )
        pooling = _text_with_default(
            raw_pooling,
            "embedding_onnx_pooling",
            "mean",
            explicit=embedding_onnx_pooling is not _UNSET,
        )
        raw_tokenizer_path = _source(
            embedding_onnx_tokenizer_path,
            env,
            "HELLEN_EMBEDDING_ONNX_TOKENIZER_PATH",
        )
        tokenizer_path = _onnx_path_text(
            raw_tokenizer_path,
            "embedding_onnx_tokenizer_path",
        )
        try:
            onnx_config = OnnxEmbeddingConfig(
                model_path=model_path,
                model_id=model_id,
                model_key=model_key,
                provider_id="onnx",
                dimension=dimension,
                normalized=normalized,
                max_tokens=max_tokens,
                batch=batch,
                input_names=input_names,
                output_name=output_name,
                pooling=pooling,
                tokenizer_path=tokenizer_path,
                dtype="float32",
                modality="text",
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid ONNX embedding config: {error}") from error
        raw_names = onnx_config.input_names
        normalized_names = (
            {str(key): str(value) for key, value in raw_names.items()}
            if isinstance(raw_names, Mapping)
            else {}
        )
        return cls(
            model_path=onnx_config.model_path,
            model_id=onnx_config.model_id,
            model_key=onnx_config.model_key,
            provider_id=onnx_config.provider_id,
            dimension=onnx_config.dimension,
            dtype=onnx_config.dtype,
            normalized=onnx_config.normalized,
            max_tokens=onnx_config.max_tokens,
            batch=onnx_config.batch,
            input_names=normalized_names,
            output_name=onnx_config.output_name,
            pooling=onnx_config.pooling,
            tokenizer_path=onnx_config.tokenizer_path,
            modality=onnx_config.modality,
        )

    def to_onnx_config(self) -> OnnxEmbeddingConfig:
        if not self.configured:
            raise ValueError("ONNX embedding provider is not configured")
        assert self.model_path is not None
        try:
            return OnnxEmbeddingConfig(
                model_path=self.model_path,
                model_id=self.model_id,
                model_key=self.model_key,
                provider_id=self.provider_id or "onnx",
                dimension=self.dimension,
                normalized=bool(self.normalized),
                max_tokens=self.max_tokens or DEFAULT_MAX_TOKENS,
                batch=self.batch or DEFAULT_BATCH,
                input_names=self.input_names,
                output_name=self.output_name or "last_hidden_state",
                pooling=self.pooling or "mean",
                tokenizer_path=self.tokenizer_path,
                dtype=self.dtype or "float32",
                modality=self.modality or "text",
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid ONNX embedding config: {error}") from error

    def metadata(self) -> dict[str, object]:
        if not self.configured:
            return {
                "enabled": False,
                "model_path": None,
                "model_id": None,
                "model_key": None,
                "provider_id": None,
                "dimension": None,
                "dtype": None,
                "normalized": None,
                "max_tokens": None,
                "batch": None,
                "input_names": None,
                "output_name": None,
                "pooling": None,
                "tokenizer_path": None,
            }
        return {
            "enabled": True,
            "model_path": self.model_path,
            "model_id": self.model_id,
            "model_key": self.model_key,
            "provider_id": self.provider_id,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "max_tokens": self.max_tokens,
            "batch": self.batch,
            "input_names": (None if self.input_names is None else dict(self.input_names)),
            "output_name": self.output_name,
            "pooling": self.pooling,
            "tokenizer_path": self.tokenizer_path,
        }


def register_onnx_embedding_provider(
    registry: EmbeddingProviderRegistry,
    config: OnnxEmbeddingProviderConfig,
    *,
    session_loader: Callable[..., Any] | None = None,
    tokenizer_loader: Callable[..., Any] | None = None,
) -> OnnxEmbeddingProvider | None:
    """Construct and register ONNX provider while preserving lazy loading."""
    if not config.configured:
        return None
    if session_loader is not None and not callable(session_loader):
        raise ValueError("embedding_onnx_session_loader must be callable or None")
    if tokenizer_loader is not None and not callable(tokenizer_loader):
        raise ValueError("embedding_onnx_tokenizer_loader must be callable or None")
    onnx_config = config.to_onnx_config()
    try:
        provider = OnnxEmbeddingProvider(
            onnx_config,
            session_loader=session_loader,
            tokenizer_loader=tokenizer_loader,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid ONNX embedding provider: {error}") from error
    if onnx_config.dimension is None:
        registration_spec = EmbeddingModelSpec(
            provider_id=onnx_config.provider_id,
            model_id=onnx_config.model_id or onnx_config.model_path,
            model_key=onnx_config.model_key
            or f"{onnx_config.provider_id}@{onnx_config.model_id or onnx_config.model_path}",
            modality=onnx_config.modality,
            dimension=1,
            dtype=onnx_config.dtype,
            normalized=onnx_config.normalized,
            max_tokens=onnx_config.max_tokens,
            batch=onnx_config.batch,
        )
        object.__setattr__(provider, "_spec", registration_spec)
        try:
            registry.register(provider)
        except Exception as error:
            raise ValueError(f"invalid ONNX embedding provider config: {error}") from error
        finally:
            object.__setattr__(provider, "_spec", None)
    else:
        try:
            registry.register(provider)
        except Exception as error:
            raise ValueError(f"invalid ONNX embedding provider config: {error}") from error
    return provider


def _onnx_path_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValueError(f"{name} must be a non-empty path string")
    if (
        not text
        or text != text.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in text)
    ):
        raise ValueError(f"{name} must be a non-empty trimmed path")
    return text


def _optional_trimmed_text(
    value: object,
    name: str,
    *,
    explicit: bool,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    if not value.strip():
        if explicit:
            raise ValueError(f"{name} must be a non-empty string or None")
        return None
    return value.strip()


def _text_with_default(
    value: object,
    name: str,
    default: str,
    *,
    explicit: bool,
) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    text = value.strip()
    if not text:
        if explicit:
            raise ValueError(f"{name} must be a non-empty string")
        return default
    return text


def _parse_onnx_input_names(
    value: object,
    name: str,
    *,
    explicit: bool,
) -> Mapping[str, Any] | Sequence[Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (bytes, bytearray)):
        raise ValueError(f"{name} must be a JSON object/array or comma-separated names")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if explicit:
                raise ValueError(f"{name} must be a JSON object/array or comma-separated names")
            return None
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"{name} contains invalid JSON: {error}") from error
            if not isinstance(parsed, (dict, list)):
                raise ValueError(f"{name} must be a JSON object or array")
            return parsed
        names = [part for part in re.split(r"[,\s]+", text) if part]
        if not names:
            raise ValueError(f"{name} must be a JSON object/array or comma-separated names")
        return names
    if isinstance(value, Sequence):
        return list(value)
    raise ValueError(f"{name} must be a mapping or sequence of strings")


__all__ = [
    "DEFAULT_PROVIDER_ID",
    "EmbeddingConfig",
    "LocalEmbeddingProviderConfig",
    "OnnxEmbeddingProviderConfig",
    "register_local_embedding_provider",
    "register_onnx_embedding_provider",
]
