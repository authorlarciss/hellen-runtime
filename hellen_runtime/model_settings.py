"""Persisted model settings (model.json) and safe API metadata."""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from hellen_harness.psi.contracts.beta import DEFAULT_MAX_RESULT_TOKENS

from hellen_runtime.description_config import (
    DEFAULT_DESCRIPTION_MAX_CHARS,
    DEFAULT_DESCRIPTION_TIMEOUT,
)
from hellen_runtime.dyn_summary import (
    DEFAULT_DYN_SUMMARY_MAX_CHARS,
    DEFAULT_DYN_SUMMARY_TIMEOUT_S,
)
from hellen_runtime.model_config import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MAX_OUTPUT,
    DEFAULT_TIMEOUT,
    DEFAULT_TOKENIZER,
)

if TYPE_CHECKING:
    from hellen_runtime.model_config import ModelConfig

SETTINGS_FIELDS = frozenset(
    {
        "url",
        "model",
        "api_key",
        "timeout",
        "context_window",
        "max_output",
        "tokenizer",
        "tools",
        "description_model",
        "description_max_chars",
        "description_timeout",
        "dyn_summary_model",
        "dyn_summary_max_chars",
        "dyn_summary_timeout",
        "tool_max_result_tokens",
    }
)


class ModelSettingsError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """Persistent model configuration; repr never includes api_key."""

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

    @property
    def description_configured(self) -> bool:
        return bool(self.description_model)

    @property
    def dyn_summary_configured(self) -> bool:
        return bool(self.dyn_summary_model)

    def to_dict(self) -> dict[str, object]:
        return {
            "url": self.url,
            "model": self.model,
            "api_key": self.api_key,
            "timeout": self.timeout,
            "context_window": self.context_window,
            "max_output": self.max_output,
            "tokenizer": self.tokenizer,
            "tools": list(self.tools) if isinstance(self.tools, tuple) else self.tools,
            "description_model": self.description_model,
            "description_max_chars": self.description_max_chars,
            "description_timeout": self.description_timeout,
            "dyn_summary_model": self.dyn_summary_model,
            "dyn_summary_max_chars": self.dyn_summary_max_chars,
            "dyn_summary_timeout": self.dyn_summary_timeout,
            "tool_max_result_tokens": self.tool_max_result_tokens,
        }

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, object],
        *,
        base: ModelSettings | None = None,
        require_config_on_create: bool = False,
    ) -> ModelSettings:
        unknown = set(payload) - SETTINGS_FIELDS
        if unknown:
            raise ModelSettingsError(f"unknown model settings fields: {sorted(unknown)}")
        if require_config_on_create and base is None:
            raw_description_model = payload.get("description_model")
            has_description = (
                "description_model" in payload
                and raw_description_model is not None
                and not (
                    isinstance(raw_description_model, str) and not raw_description_model.strip()
                )
            )
            raw_dyn_model = payload.get("dyn_summary_model")
            has_dyn_summary = (
                "dyn_summary_model" in payload
                and raw_dyn_model is not None
                and not (isinstance(raw_dyn_model, str) and not raw_dyn_model.strip())
            )
            if not (
                ("url" in payload and "model" in payload)
                or has_description
                or has_dyn_summary
                or "tool_max_result_tokens" in payload
            ):
                raise ModelSettingsError(
                    "url and model are required, or description_model, "
                    "dyn_summary_model, or tool_max_result_tokens"
                )
        raw_url = payload.get("url", base.url if base is not None else None)
        raw_model = payload.get("model", base.model if base is not None else None)
        url = _optional_url(raw_url)
        model = _optional_model(raw_model)
        if (url is None) != (model is None):
            raise ModelSettingsError("url and model must both be set or both be empty")
        raw_key = payload.get("api_key", base.api_key if base is not None else None)
        api_key = _optional_secret(raw_key)
        raw_timeout = payload.get(
            "timeout",
            base.timeout if base is not None else DEFAULT_TIMEOUT,
        )
        timeout = _positive_finite(raw_timeout, "timeout")
        raw_context = payload.get(
            "context_window",
            base.context_window if base is not None else DEFAULT_CONTEXT_WINDOW,
        )
        context_window = _positive_int(raw_context, "context_window")
        raw_output = payload.get(
            "max_output",
            base.max_output if base is not None else DEFAULT_MAX_OUTPUT,
        )
        max_output = _positive_int(raw_output, "max_output")
        if max_output > context_window:
            raise ModelSettingsError("max_output cannot exceed context_window")
        raw_tokenizer = payload.get(
            "tokenizer",
            base.tokenizer if base is not None else DEFAULT_TOKENIZER,
        )
        tokenizer = _optional_text(raw_tokenizer, "tokenizer")
        raw_tools = payload.get("tools", base.tools if base is not None else ())
        tools = _parse_tools(raw_tools)
        raw_description_model = payload.get(
            "description_model",
            base.description_model if base is not None else None,
        )
        description_model = _optional_text(raw_description_model, "description_model")
        raw_description_chars = payload.get(
            "description_max_chars",
            base.description_max_chars if base is not None else DEFAULT_DESCRIPTION_MAX_CHARS,
        )
        description_max_chars = _positive_int(
            raw_description_chars,
            "description_max_chars",
        )
        raw_description_timeout = payload.get(
            "description_timeout",
            base.description_timeout if base is not None else DEFAULT_DESCRIPTION_TIMEOUT,
        )
        description_timeout = _positive_finite(
            raw_description_timeout,
            "description_timeout",
        )
        raw_dyn_model = payload.get(
            "dyn_summary_model",
            base.dyn_summary_model if base is not None else None,
        )
        dyn_summary_model = _optional_text(raw_dyn_model, "dyn_summary_model")
        raw_dyn_chars = payload.get(
            "dyn_summary_max_chars",
            base.dyn_summary_max_chars if base is not None else DEFAULT_DYN_SUMMARY_MAX_CHARS,
        )
        dyn_summary_max_chars = _positive_int(
            raw_dyn_chars,
            "dyn_summary_max_chars",
        )
        raw_dyn_timeout = payload.get(
            "dyn_summary_timeout",
            base.dyn_summary_timeout if base is not None else DEFAULT_DYN_SUMMARY_TIMEOUT_S,
        )
        dyn_summary_timeout = _positive_finite(
            raw_dyn_timeout,
            "dyn_summary_timeout",
        )
        raw_tool_max = payload.get(
            "tool_max_result_tokens",
            base.tool_max_result_tokens if base is not None else DEFAULT_MAX_RESULT_TOKENS,
        )
        tool_max_result_tokens = _parse_tool_max_result_tokens(raw_tool_max)
        return cls(
            url=url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            context_window=context_window,
            max_output=max_output,
            tokenizer=tokenizer,
            tools=tools,
            description_model=description_model,
            description_max_chars=description_max_chars,
            description_timeout=description_timeout,
            dyn_summary_model=dyn_summary_model,
            dyn_summary_max_chars=dyn_summary_max_chars,
            dyn_summary_timeout=dyn_summary_timeout,
            tool_max_result_tokens=tool_max_result_tokens,
        )


class ModelSettingsStore:
    """Read/write `model.json` with owner-only permissions (0600)."""

    def __init__(self, data_dir: Path) -> None:
        candidate = Path(data_dir).expanduser()
        self.path = candidate if candidate.suffix == ".json" else candidate / "model.json"

    def load(self) -> ModelSettings | None:
        if not self.path.exists():
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ModelSettingsError("invalid model settings file") from error
        if not isinstance(raw, dict):
            raise ModelSettingsError("model settings file must contain an object")
        return ModelSettings.from_payload(raw)

    def save(self, settings: ModelSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(settings.to_dict(), handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
            os.chmod(self.path, 0o600)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise


class ModelSettingsService:
    """Safe GET/PUT metadata over persisted store and effective ModelConfig."""

    def __init__(
        self,
        store: ModelSettingsStore,
        effective: ModelConfig,
        *,
        provider_id: str,
    ) -> None:
        self._store = store
        self._effective = effective
        self._provider_id = provider_id

    def get_safe(self) -> dict[str, object]:
        stored = self._store.load()
        display = stored if stored is not None else self._effective
        restart_required = stored is not None and not _same_settings(
            stored,
            self._effective,
        )
        return _safe_payload(
            display,
            effective=self._effective,
            provider_id=self._provider_id,
            saved=stored is not None,
            restart_required=restart_required,
        )

    def put(self, payload: Mapping[str, object]) -> dict[str, object]:
        existing = self._store.load()
        updated = ModelSettings.from_payload(
            payload,
            base=existing,
            require_config_on_create=True,
        )
        self._store.save(updated)
        return self.get_safe()


def _safe_payload(
    display: ModelSettings | ModelConfig,
    *,
    effective: ModelConfig,
    provider_id: str,
    saved: bool,
    restart_required: bool,
) -> dict[str, object]:
    configured = bool(display.url and display.model)
    tools = display.tools
    return {
        "configured": configured,
        "model": display.model,
        "provider": "http" if configured else provider_id,
        "url": _redact_url(display.url),
        "url_configured": bool(display.url),
        "api_key_set": bool(display.api_key),
        "timeout": display.timeout,
        "context_window": display.context_window,
        "max_output": display.max_output,
        "tokenizer": display.tokenizer,
        "tools": list(tools) if isinstance(tools, tuple) else tools,
        "description_model": display.description_model,
        "description_max_chars": display.description_max_chars,
        "description_timeout": display.description_timeout,
        "description_configured": bool(display.description_model),
        "dyn_summary_model": display.dyn_summary_model,
        "dyn_summary_max_chars": display.dyn_summary_max_chars,
        "dyn_summary_timeout": display.dyn_summary_timeout,
        "dyn_summary_configured": bool(display.dyn_summary_model),
        "tool_max_result_tokens": display.tool_max_result_tokens,
        "saved": saved,
        "applied": not restart_required,
        "restart_required": restart_required,
    }


def _same_settings(left: ModelSettings, right: ModelConfig) -> bool:
    return (
        left.url == right.url
        and left.model == right.model
        and left.api_key == right.api_key
        and left.timeout == right.timeout
        and left.context_window == right.context_window
        and left.max_output == right.max_output
        and left.tokenizer == right.tokenizer
        and left.tools == right.tools
        and left.description_model == right.description_model
        and left.description_max_chars == right.description_max_chars
        and left.description_timeout == right.description_timeout
        and left.dyn_summary_model == right.dyn_summary_model
        and left.dyn_summary_max_chars == right.dyn_summary_max_chars
        and left.dyn_summary_timeout == right.dyn_summary_timeout
        and left.tool_max_result_tokens == right.tool_max_result_tokens
    )


def _optional_url(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ModelSettingsError("url must be a string or null")
    text = value.strip()
    if not text:
        return None
    parsed = urlsplit(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ModelSettingsError("url must be an http(s) URL")
    return text


def _optional_model(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ModelSettingsError("model must be a string or null")
    text = value.strip()
    return text or None


def _optional_secret(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ModelSettingsError("api_key must be a string or null")
    return value if value.strip() else None


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ModelSettingsError(f"{name} must be a string or null")
    text = value.strip()
    return text or None


def _parse_tool_max_result_tokens(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "off", "none", "null"}:
            return None
        raise ModelSettingsError(
            "tool_max_result_tokens must be a positive integer, 'off', or null"
        )
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelSettingsError(
            "tool_max_result_tokens must be a positive integer, 'off', or null"
        )
    return value


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelSettingsError(f"{name} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ModelSettingsError(f"{name} must be a positive number")
    return number


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelSettingsError(f"{name} must be a positive integer")
    return value


def _parse_tools(value: object) -> tuple[str, ...] | bool:
    if isinstance(value, bool):
        return value
    if not isinstance(value, list | tuple):
        raise ModelSettingsError("tools must be a boolean or list of strings")
    tools: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ModelSettingsError("tools must contain non-empty strings")
        tools.append(item)
    return tuple(tools)


def _redact_url(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlsplit(url)
    host = parsed.hostname or "host"
    port = f":{parsed.port}" if parsed.port is not None else ""
    path = parsed.path if parsed.path and parsed.path != "/" else ""
    suffix = "/…" if path else ""
    return f"{parsed.scheme}://{host}{port}{suffix}"


__all__ = [
    "SETTINGS_FIELDS",
    "ModelSettings",
    "ModelSettingsError",
    "ModelSettingsService",
    "ModelSettingsStore",
]
