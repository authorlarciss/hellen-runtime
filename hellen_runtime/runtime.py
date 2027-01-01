"""Композиция agent + Agora + UI в один локальный sidecar."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import re
import secrets
import threading
import uuid
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

from hellen_agora.beta.public.archive_engine import ArchiveEngine
from hellen_agora.beta.public.archive_registry import ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_agora.psi.contracts.alpha import ArchiveValidationError, CommandContext
from hellen_agora.psi.contracts.beta import (
    ARCHIVE_CARD_KIND,
    DEFAULT_ARCHIVE_ID,
    ArchiveCatalog,
    ArchiveId,
    is_reserved_archive_id,
)
from hellen_axis.psi.contracts.alpha import DomainError, Entity
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.alpha.public.roles import RoleSpec
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    DynSummaryGenerator,
    EmbeddingProviderRegistry,
    EmbeddingValidationError,
    HashEmbeddingProvider,
    HttpEmbeddingProvider,
    ImageBackend,
    IModelProvider,
    LocalSentenceTransformerProvider,
    OnnxEmbeddingProvider,
    SessionId,
    Step,
    Turn,
    TurnId,
    UserInputStep,
)
from hellen_harness.psi.contracts.beta import (
    DEFAULT_MAX_RESULT_TOKENS,
    DEFAULT_RLIMITS,
    AgentStore,
    BrowserTool,
    BwrapSandbox,
    DesktopBackend,
    JobManager,
    LspQueryTool,
    LspServerConfig,
    McpOAuthConfig,
    McpServerConfig,
    McpToolAdapter,
    ModelRegistry,
    PlaywrightBrowserBackend,
    SandboxBackend,
    SandboxMode,
    SandboxRlimits,
    ToolAuditSink,
    ToolDescriptionGenerator,
    ToolDispatcher,
    ToolRegistry,
    WebFetchTool,
    coerce_sandbox_mode,
)
from hellen_harness.psi.contracts.delta import IResponder
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.delta.public.blob_store import FileBlobStore
from hellen_storage.psi.contracts.alpha import (
    IBlobStore,
    IStorageEngine,
    ITextSearchIndex,
    IVectorIndex,
)
from hellen_storage.psi.contracts.beta import (
    ArtifactVectorIndexBuilder,
    HnswUnavailableError,
    HnswVectorIndex,
    SqliteFtsIndex,
    TextSearchIndexBuilder,
)
from hellen_storage.psi.contracts.delta import StorageResolver
from hellen_ui.gamma.public.app import build_app
from hellen_ui.gamma.public.server import serve as serve_ui

from hellen_runtime.agents import wait_metadata
from hellen_runtime.api import API_VERSION, RuntimeApi
from hellen_runtime.archives import archive_catalog_metadata
from hellen_runtime.audit_log import (
    DEFAULT_MAX_AUDIT_BYTES,
    DEFAULT_MAX_AUDIT_FILES,
    JsonlToolAuditSink,
)
from hellen_runtime.blobs import MAX_BLOB_BYTES
from hellen_runtime.description_config import (
    DescriptionConfig,
    fallback_description_registry,
)
from hellen_runtime.dyn_summary import (
    DynSummaryConfig,
    DynSummaryConfigError,
    ModelDynSummaryGenerator,
    RuntimeDynSummaryGenerator,
    fallback_dyn_summary_registry,
)
from hellen_runtime.embedding_config import (
    EmbeddingConfig,
    LocalEmbeddingProviderConfig,
    OnnxEmbeddingProviderConfig,
    register_local_embedding_provider,
    register_onnx_embedding_provider,
)
from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.harness_lease import RuntimeLeaseBackend
from hellen_runtime.image_config import ImageConfig
from hellen_runtime.inbox import (
    InboxInputSource,
    InboxRunTracker,
    InboxStore,
)
from hellen_runtime.invocations import (
    DEFAULT_MAX_INVOCATION_HOPS,
    InvocationStore,
    ParticipantInvocationService,
)
from hellen_runtime.lease import SessionLease, SessionLeaseManager
from hellen_runtime.model_config import ModelConfig
from hellen_runtime.model_settings import ModelSettings, ModelSettingsStore
from hellen_runtime.shell_jobs import shell_jobs_api_metadata
from hellen_runtime.spill import RuntimeSpillSink, spill_metadata
from hellen_runtime.text_index_sync import TextIndexSyncStorage
from hellen_runtime.tokens import ClientToken, RuntimeTokenRegistry
from hellen_runtime.web_fetch import (
    DEFAULT_WEB_MAX_BYTES,
    DEFAULT_WEB_TIMEOUT,
    WebFetchConfig,
    WebFetchConfigError,
    parse_web_hosts,
    parse_web_max_bytes,
    parse_web_timeout,
)
from hellen_runtime.worker import RuntimeWorker

T = TypeVar("T")
DEFAULT_MAX_AGENT_DEPTH = 4


class _Unset:
    pass


_UNSET = _Unset()


def _resolve_max_agent_depth(value: object) -> int | None:
    if value is not _UNSET:
        resolved = value
    else:
        raw = os.environ.get("HELLEN_MAX_AGENT_DEPTH")
        if raw is None or not raw.strip():
            resolved = DEFAULT_MAX_AGENT_DEPTH
        elif raw.strip().lower() in {"none", "null", "unlimited"}:
            resolved = None
        else:
            try:
                resolved = int(raw)
            except ValueError as error:
                raise ValueError(
                    "max_agent_depth must be a non-negative integer or None"
                ) from error
    if resolved is not None and (
        isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 0
    ):
        raise ValueError("max_agent_depth must be a non-negative integer or None")
    return resolved


def _resolve_max_invocation_hops(value: object, fallback: int | None) -> int:
    if value is _UNSET or value is None:
        resolved: object = fallback if fallback is not None else DEFAULT_MAX_INVOCATION_HOPS
    else:
        resolved = value
    if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 0:
        raise ValueError("max_invocation_hops must be a non-negative integer")
    return resolved


def _resolve_max_result_tokens(
    value: object,
    *,
    env: Mapping[str, str] | None = None,
    settings: ModelSettings | None = None,
) -> int | None:
    if value is not _UNSET:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_result_tokens must be a positive integer or None")
        return value
    source_env = os.environ if env is None else env
    raw = source_env.get("HELLEN_TOOL_MAX_RESULT_TOKENS")
    if raw is not None and raw.strip():
        text = raw.strip()
        if text.lower() in {"none", "null", "off"}:
            return None
        try:
            parsed = int(text)
        except ValueError as error:
            raise ValueError("max_result_tokens must be a positive integer or None") from error
        if parsed < 1:
            raise ValueError("max_result_tokens must be a positive integer or None")
        return parsed
    if settings is not None:
        stored = settings.tool_max_result_tokens
        if stored is None:
            return None
        if isinstance(stored, bool) or not isinstance(stored, int) or stored < 1:
            raise ValueError("max_result_tokens must be a positive integer or None")
        return stored
    return DEFAULT_MAX_RESULT_TOKENS


class ShellConfigError(ValueError):
    """Invalid or unavailable opt-in shell sandbox configuration."""


def _parse_shell_env_bool(value: object, name: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        raise ShellConfigError(f"{name} must be a boolean")
    text = value.strip().lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ShellConfigError(f"{name} must be a boolean")


def _resolve_shell_mode(value: object, *, env: Mapping[str, str]) -> SandboxMode:
    if value is not _UNSET and value is not None:
        raw: object = value
    else:
        raw = env.get("HELLEN_SHELL_MODE")
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raw = SandboxMode.WORKSPACE_WRITE
    try:
        return coerce_sandbox_mode(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ShellConfigError(f"invalid shell_sandbox_mode: {error}") from error


def _resolve_shell_allow_danger(value: object, *, env: Mapping[str, str]) -> bool:
    if value is not _UNSET and value is not None:
        if not isinstance(value, bool):
            raise ShellConfigError("shell_allow_danger_full_access must be bool")
        return value
    return _parse_shell_env_bool(
        env.get("HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS"),
        "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
        default=False,
    )


def _parse_rlimit_env_value(name: str, raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    if text.lower() in {"none", "null", "off", "unlimited"}:
        return None
    try:
        value = int(text)
    except ValueError as error:
        raise ShellConfigError(f"{name} must be a positive integer or None") from error
    if value < 1:
        raise ShellConfigError(f"{name} must be a positive integer or None")
    return value


def _resolve_shell_rlimits(value: object, *, env: Mapping[str, str]) -> SandboxRlimits:
    try:
        if value is not _UNSET:
            if isinstance(value, str):
                return SandboxRlimits.coerce(
                    _parse_shell_rlimits_json(value, "shell_rlimits"),
                    default=DEFAULT_RLIMITS,
                )
            if value is None:
                return SandboxRlimits.coerce(None, default=DEFAULT_RLIMITS)
            if isinstance(value, SandboxRlimits):
                return value
            if isinstance(value, Mapping):
                return SandboxRlimits.coerce(value, default=DEFAULT_RLIMITS)
            raise ShellConfigError(
                "shell_rlimits must be SandboxRlimits, object, JSON string, or null"
            )
        raw_limits: SandboxRlimits | Mapping[str, Any] | None = None
        merged: dict[str, Any] = {}
        has_env_limits = False
        json_raw = env.get("HELLEN_SHELL_RLIMITS")
        if json_raw is not None and json_raw.strip():
            parsed = _parse_shell_rlimits_json(json_raw, "HELLEN_SHELL_RLIMITS")
            if parsed is not None:
                merged.update(parsed)
                has_env_limits = True
        for env_name, alias in (
            ("HELLEN_SHELL_RLIMIT_CPU", "cpu"),
            ("HELLEN_SHELL_RLIMIT_AS", "as"),
            ("HELLEN_SHELL_RLIMIT_NPROC", "nproc"),
            ("HELLEN_SHELL_RLIMIT_NOFILE", "nofile"),
            ("HELLEN_SHELL_RLIMITS_CPU", "cpu"),
            ("HELLEN_SHELL_RLIMITS_AS", "as"),
            ("HELLEN_SHELL_RLIMITS_NPROC", "nproc"),
            ("HELLEN_SHELL_RLIMITS_NOFILE", "nofile"),
            ("HELLEN_SHELL_CPU", "cpu"),
            ("HELLEN_SHELL_AS", "as"),
            ("HELLEN_SHELL_NPROC", "nproc"),
            ("HELLEN_SHELL_NOFILE", "nofile"),
        ):
            raw_text = env.get(env_name)
            if raw_text is not None and raw_text.strip():
                merged[alias] = _parse_rlimit_env_value(env_name, raw_text)
                has_env_limits = True
        if has_env_limits:
            raw_limits = merged
        return SandboxRlimits.coerce(raw_limits, default=DEFAULT_RLIMITS)
    except ShellConfigError:
        raise
    except (TypeError, ValueError) as error:
        raise ShellConfigError(f"invalid shell_rlimits: {error}") from error


def _parse_shell_rlimits_json(raw: str, label: str) -> dict[str, object] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ShellConfigError(f"{label} must be valid JSON object") from error
    if parsed is None:
        return None
    if not isinstance(parsed, Mapping):
        raise ShellConfigError(f"{label} must be a JSON object")
    return {str(key): item for key, item in parsed.items()}


def _make_bwrap_sandbox(
    mode: SandboxMode,
    allow_danger_full_access: bool,
    rlimits: SandboxRlimits,
) -> BwrapSandbox:
    kwargs: dict[str, object] = {
        "mode": mode,
        "allow_danger_full_access": allow_danger_full_access,
        "rlimits": rlimits,
    }
    try:
        signature = inspect.signature(BwrapSandbox)
    except (TypeError, ValueError):
        return BwrapSandbox()
    parameters = signature.parameters
    if not any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        kwargs = {key: val for key, val in kwargs.items() if key in parameters}
    return BwrapSandbox(**kwargs)  # type: ignore[arg-type]


def _resolve_shell_sandbox(
    value: object,
    *,
    env: Mapping[str, str],
    mode: SandboxMode = SandboxMode.WORKSPACE_WRITE,
    allow_danger_full_access: bool = False,
    rlimits: SandboxRlimits = DEFAULT_RLIMITS,
) -> tuple[SandboxBackend | None, str | None]:
    raw: object = value
    configured_mode: str | None = None
    if raw is _UNSET:
        env_raw = env.get("HELLEN_SHELL_SANDBOX")
        raw = env_raw if env_raw is not None else "off"
    if raw is None:
        return None, None
    if isinstance(raw, SandboxBackend):
        name = getattr(raw, "name", None)
        return raw, name if isinstance(name, str) and name.strip() else "custom"
    if not isinstance(raw, str):
        raise ShellConfigError("shell_sandbox must be 'off', 'bwrap', or a sandbox backend")
    configured_mode = raw.strip().lower() or "off"
    if configured_mode in {"off", "none", "false", "0"}:
        return None, None
    if configured_mode == "bwrap":
        return (
            _make_bwrap_sandbox(mode, allow_danger_full_access, rlimits),
            "bwrap",
        )
    raise ShellConfigError("HELLEN_SHELL_SANDBOX/shell_sandbox must be 'off' or 'bwrap'")


def _resolve_shell_root(
    value: object,
    *,
    env: Mapping[str, str],
) -> Path | None:
    raw: object = value
    if raw is None:
        raw = env.get("HELLEN_SHELL_ROOT")
    if raw is None:
        return None
    if isinstance(raw, Path):
        text = str(raw).strip()
        if not text:
            return None
        return Path(raw).expanduser().resolve()
    if not isinstance(raw, str):
        raise ShellConfigError("shell_root must be a path or null")
    text = raw.strip()
    if not text:
        return None
    return Path(text).expanduser().resolve()


def _resolve_tool_audit_log(
    value: object,
    alias: object,
    *,
    env: Mapping[str, str],
    data_dir: Path,
) -> Path | None:
    if value is not _UNSET:
        raw: object = value
    elif alias is not _UNSET:
        raw = alias
    elif "HELLEN_TOOL_AUDIT_LOG" in env:
        raw = env.get("HELLEN_TOOL_AUDIT_LOG")
    else:
        return None
    if raw is None:
        return None
    if isinstance(raw, bool):
        return (data_dir / "tool_audit.jsonl").resolve() if raw else None
    if isinstance(raw, Path):
        path = raw.expanduser()
        if not path.is_absolute():
            path = data_dir / path
        return path.resolve()
    if not isinstance(raw, str):
        raise ValueError("tool_audit_log must be a path, bool, or null")
    text = raw.strip()
    if not text or text.lower() in {"0", "false", "off", "none", "no"}:
        return None
    if text.lower() in {"1", "true", "on", "yes"}:
        return (data_dir / "tool_audit.jsonl").resolve()
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = data_dir / path
    return path.resolve()


def _resolve_audit_positive_int(
    value: int | None,
    env_name: str,
    default: int,
    *,
    env: Mapping[str, str],
    label: str,
) -> int:
    raw: object = value
    if raw is None:
        raw = env.get(env_name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a positive integer")
    if isinstance(raw, str):
        try:
            parsed = int(raw.strip())
        except ValueError as error:
            raise ValueError(f"{label} must be a positive integer") from error
    elif isinstance(raw, int):
        parsed = raw
    else:
        raise ValueError(f"{label} must be a positive integer")
    if parsed < 1:
        raise ValueError(f"{label} must be a positive integer")
    return parsed


class BrowserConfigError(ValueError):
    """Invalid browser runtime configuration."""


class McpConfigError(ValueError):
    """Invalid MCP servers runtime configuration."""


class LspConfigError(ValueError):
    """Invalid LSP server runtime configuration."""


_LSP_FIELDS = frozenset(
    {
        "server_id",
        "name",
        "id",
        "command",
        "args",
        "env",
        "cwd",
        "root",
        "timeout",
        "timeout_s",
        "language_id",
        "languageId",
        "initialization_options",
        "initializationOptions",
        "max_message_bytes",
    }
)


def _load_lsp_payload(raw: object) -> object:
    if isinstance(raw, (LspServerConfig, LspQueryTool, Mapping)):
        return raw
    if not isinstance(raw, str | Path):
        raise LspConfigError("LSP config must be an object, JSON, or a file path")
    if isinstance(raw, Path):
        path = raw.expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise LspConfigError(f"cannot read LSP config file: {error}") from error
    else:
        text = raw.strip()
        if not text:
            raise LspConfigError("LSP config must not be empty")
        if text.startswith("{"):
            pass
        else:
            path = Path(text).expanduser()
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                raise LspConfigError(
                    "LSP config must be valid JSON or an existing file path"
                ) from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise LspConfigError(f"invalid LSP config JSON at line {error.lineno}") from error


def _parse_lsp_server(item: object) -> LspServerConfig:
    if isinstance(item, LspServerConfig):
        return item
    if not isinstance(item, Mapping):
        raise LspConfigError("LSP server config must be an object or LspServerConfig")
    unknown = set(item) - _LSP_FIELDS
    if unknown:
        raise LspConfigError(f"unknown LSP server fields: {sorted(unknown)}")
    data = dict(item)
    if "timeout" in data and "timeout_s" in data and data.get("timeout") != data.get("timeout_s"):
        raise LspConfigError("LSP timeout and timeout_s differ")
    if "timeout" in data and "timeout_s" not in data:
        data["timeout_s"] = data.pop("timeout")
    if (
        "language_id" in data
        and "languageId" in data
        and data.get("language_id") != data.get("languageId")
    ):
        raise LspConfigError("LSP language_id and languageId differ")
    if "language_id" not in data and "languageId" in data:
        data["language_id"] = data.pop("languageId")
    if (
        "initialization_options" in data
        and "initializationOptions" in data
        and data.get("initialization_options") != data.get("initializationOptions")
    ):
        raise LspConfigError("LSP initialization_options and initializationOptions differ")
    if "initialization_options" not in data and "initializationOptions" in data:
        data["initialization_options"] = data.pop("initializationOptions")
    raw_id = data.get("server_id", data.get("name", data.get("id")))
    if raw_id is None:
        raw_id = "lsp"
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise LspConfigError("LSP server_id must be non-empty")
    if raw_id != raw_id.strip() or any(ch.isspace() for ch in raw_id):
        raise LspConfigError("LSP server_id must not contain whitespace")
    raw_command = data.get("command")
    if raw_command is None:
        raise LspConfigError("LSP command is required")
    if isinstance(raw_command, str):
        if not raw_command.strip():
            raise LspConfigError("LSP command must be a non-empty string or string list")
    elif isinstance(raw_command, Sequence) and not isinstance(raw_command, str | bytes | bytearray):
        if not raw_command or any(not isinstance(part, str) for part in raw_command):
            raise LspConfigError("LSP command must be a non-empty list of strings")
    else:
        raise LspConfigError("LSP command must be a non-empty string or string list")
    raw_args = data.get("args", ())
    if isinstance(raw_args, str | bytes | bytearray) or not isinstance(raw_args, Sequence):
        raise LspConfigError("LSP args must be a list of strings")
    if any(not isinstance(part, str) for part in raw_args):
        raise LspConfigError("LSP args must contain strings")
    if "env" in data and data["env"] is not None:
        raw_env = data["env"]
        if not isinstance(raw_env, Mapping):
            raise LspConfigError("LSP env must be an object")
        if any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in raw_env.items()
        ):
            raise LspConfigError("LSP env must contain string keys and values")
    for path_name in ("cwd", "root"):
        if path_name in data and data[path_name] is not None:
            raw_path = data[path_name]
            if not isinstance(raw_path, str | Path) or not str(raw_path).strip():
                raise LspConfigError(f"LSP {path_name} must be a non-empty path or null")
    if "timeout_s" in data:
        raw_timeout = data["timeout_s"]
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, int | float)
            or not math.isfinite(float(raw_timeout))
            or float(raw_timeout) <= 0
        ):
            raise LspConfigError("LSP timeout must be a positive finite number")
    if "language_id" in data and data["language_id"] is not None:
        raw_language = data["language_id"]
        if not isinstance(raw_language, str) or not raw_language.strip():
            raise LspConfigError("LSP language_id must be a non-empty string or null")
    if (
        "initialization_options" in data
        and data["initialization_options"] is not None
        and not isinstance(data["initialization_options"], Mapping)
    ):
        raise LspConfigError("LSP initialization_options must be an object")
    if "max_message_bytes" in data:
        raw_bytes = data["max_message_bytes"]
        if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes < 1:
            raise LspConfigError("LSP max_message_bytes must be a positive integer")
    try:
        return LspServerConfig(
            server_id=raw_id,
            command=raw_command,
            args=tuple(raw_args),
            env=data.get("env"),
            cwd=data.get("cwd"),
            root=data.get("root"),
            timeout_s=float(data.get("timeout_s", 30.0)),
            language_id=data.get("language_id"),
            initialization_options=data.get("initialization_options"),
            max_message_bytes=int(data.get("max_message_bytes", 8 * 1024 * 1024)),
        )
    except (TypeError, ValueError) as error:
        raise LspConfigError(f"invalid LSP server config: {error}") from error


def _resolve_lsp_config(
    lsp_server: object,
    lsp_config: object,
    *,
    env: Mapping[str, str],
) -> tuple[LspQueryTool | None, LspServerConfig | None, str | None]:
    if lsp_server is not _UNSET and lsp_config is not _UNSET:
        raise LspConfigError("pass lsp_server or lsp_config, not both")
    source: str | None = None
    raw: object
    if lsp_server is not _UNSET:
        raw = lsp_server
        source = "lsp_server"
    elif lsp_config is not _UNSET:
        raw = lsp_config
        source = "lsp_config"
    elif env.get("HELLEN_LSP_CONFIG") is not None:
        raw = env.get("HELLEN_LSP_CONFIG")
        source = "env"
    else:
        return None, None, None
    if raw is None:
        return None, None, None
    if isinstance(raw, LspQueryTool):
        return raw, raw.config, source
    if isinstance(raw, LspServerConfig):
        config = raw
    else:
        payload = _load_lsp_payload(raw)
        if isinstance(payload, LspQueryTool):
            return payload, payload.config, source
        if isinstance(payload, LspServerConfig):
            config = payload
        elif isinstance(payload, Mapping):
            config = _parse_lsp_server(payload)
        else:
            raise LspConfigError("LSP config must contain a single server object")
    return LspQueryTool(config), config, source


def _lsp_metadata(config: LspServerConfig | None, enabled: bool) -> dict[str, object]:
    server: dict[str, object] | None = None
    if config is not None:
        server = {
            "server_id": config.server_id,
            "language_id": config.language_id,
            "timeout_s": config.timeout_s,
            "root": str(config.root) if config.root is not None else None,
            "cwd": str(config.cwd) if config.cwd is not None else None,
        }
    return {
        "enabled": enabled and config is not None,
        "server": server,
        "servers": [server] if server is not None else [],
    }


_MCP_SERVER_FIELDS = frozenset(
    {
        "server_id",
        "name",
        "id",
        "command",
        "args",
        "env",
        "cwd",
        "allowed",
        "timeout",
        "timeout_s",
        "trusted",
        "protocol_version",
        "protocolVersion",
        "transport",
        "type",
        "url",
        "endpoint",
        "headers",
        "bearer_token",
        "bearer",
        "auth_token",
        "token",
        "oauth",
        "oauth_config",
        "ca_bundle",
        "caBundle",
        "ca_file",
        "cafile",
        "tls_verify",
        "tlsVerify",
        "verify_tls",
        "verifyTls",
        "proxy_url",
        "proxy",
        "http_proxy",
        "https_proxy",
        "max_redirects",
    }
)

_MCP_OAUTH_FIELDS = frozenset(
    {
        "client_id",
        "clientId",
        "client_secret",
        "clientSecret",
        "token_url",
        "tokenUrl",
        "token_endpoint",
        "tokenEndpoint",
        "scopes",
        "scope",
        "refresh_token",
        "refreshToken",
        "access_token",
        "accessToken",
        "expiry",
        "expires_at",
        "expiresAt",
        "leeway",
        "token_headers",
        "tokenHeaders",
        "grant_type",
        "grantType",
    }
)


def _validate_mcp_headers(raw_headers: object) -> None:
    if raw_headers is None:
        return
    if not isinstance(raw_headers, Mapping):
        raise McpConfigError("MCP headers must be an object")
    for key, value in raw_headers.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise McpConfigError("MCP headers must map strings to strings")
        if (
            not key.strip()
            or any(character.isspace() for character in key)
            or any(character in key for character in ":\r\n\x00")
        ):
            raise McpConfigError(f"MCP header name is invalid: {key!r}")
        if any(character in value for character in "\r\n\x00"):
            raise McpConfigError(f"MCP header value for {key!r} is invalid")


def _validate_mcp_bearer_token(data: Mapping[str, object]) -> None:
    token_keys = ("bearer_token", "bearer", "auth_token", "token")
    provided: list[str] = []
    for key in token_keys:
        if key not in data or data[key] is None:
            continue
        raw = data[key]
        if not isinstance(raw, str) or not raw.strip():
            raise McpConfigError(f"MCP {key} must be a non-empty string or null")
        if any(character in raw for character in "\r\n\x00"):
            raise McpConfigError(f"MCP {key} contains invalid characters")
        provided.append(raw)
    if len(set(provided)) > 1:
        raise McpConfigError("MCP bearer token fields conflict")


def _validate_mcp_oauth(data: Mapping[str, object]) -> McpOAuthConfig | None:
    has_oauth = "oauth" in data and data.get("oauth") is not None
    has_oauth_config = "oauth_config" in data and data.get("oauth_config") is not None
    if has_oauth and has_oauth_config and data.get("oauth") != data.get("oauth_config"):
        raise McpConfigError("MCP oauth and oauth_config differ")
    raw = data.get("oauth") if "oauth" in data else data.get("oauth_config")
    if raw is None and "oauth_config" in data and "oauth" in data:
        raw = data.get("oauth_config")
    if raw is None:
        return None
    if isinstance(raw, McpOAuthConfig):
        config = raw
    elif isinstance(raw, Mapping):
        unknown = set(raw) - _MCP_OAUTH_FIELDS
        if unknown:
            raise McpConfigError(f"unknown MCP OAuth fields: {sorted(unknown)}")
        groups = (
            (("client_id", "clientId"), "client_id"),
            (("client_secret", "clientSecret"), "client_secret"),
            (
                ("token_url", "tokenUrl", "token_endpoint", "tokenEndpoint"),
                "token_url",
            ),
            (("scopes", "scope"), "scopes"),
            (("refresh_token", "refreshToken"), "refresh_token"),
            (("access_token", "accessToken"), "access_token"),
            (("expiry", "expires_at", "expiresAt"), "expiry"),
            (("token_headers", "tokenHeaders"), "token_headers"),
            (("grant_type", "grantType"), "grant_type"),
        )
        for keys, label in groups:
            present = [key for key in keys if key in raw and raw[key] is not None]
            if len(present) > 1:
                first = raw[present[0]]
                if any(raw[key] != first for key in present[1:]):
                    raise McpConfigError(f"MCP OAuth {label} aliases conflict")
        client_id_raw = raw.get("client_id", raw.get("clientId"))
        if client_id_raw is not None and not isinstance(client_id_raw, str):
            raise McpConfigError("MCP OAuth client_id must be a string")
        token_url_raw = raw.get(
            "token_url",
            raw.get("tokenUrl", raw.get("token_endpoint", raw.get("tokenEndpoint"))),
        )
        if token_url_raw is not None and not isinstance(token_url_raw, str):
            raise McpConfigError("MCP OAuth token_url must be a string")
        token_headers_raw = raw.get("token_headers", raw.get("tokenHeaders"))
        if token_headers_raw is not None:
            if not isinstance(token_headers_raw, Mapping):
                raise McpConfigError("MCP OAuth token_headers must be an object")
            if any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in token_headers_raw.items()
            ):
                raise McpConfigError("MCP OAuth token_headers must map strings to strings")
            _validate_mcp_headers(token_headers_raw)
        try:
            config = McpOAuthConfig.from_mapping(raw)
        except (TypeError, ValueError) as error:
            raise McpConfigError(f"invalid MCP OAuth config: {error}") from error
    else:
        raise McpConfigError("MCP oauth must be an object or McpOAuthConfig")
    if any(data.get(key) is not None for key in ("bearer_token", "bearer", "auth_token", "token")):
        raise McpConfigError("MCP oauth is mutually exclusive with bearer_token")
    return config


def _normalize_mcp_ca_bundle(value: object) -> str:
    if not isinstance(value, str | Path):
        raise McpConfigError("MCP ca_bundle must be a filesystem path or None")
    raw = str(value)
    if not raw.strip() or any(ch in raw for ch in "\r\n\x00"):
        raise McpConfigError("MCP ca_bundle must be a non-empty valid path or None")
    return str(Path(raw).expanduser())


def _normalize_mcp_tls(data: dict[str, object]) -> tuple[bool, bool]:
    ca_keys = ("ca_bundle", "caBundle", "ca_file", "cafile")
    present_ca = [key for key in ca_keys if key in data and data[key] is not None]
    has_ca = bool(present_ca)
    ca_value: str | None = None
    if present_ca:
        normalized = [_normalize_mcp_ca_bundle(data[key]) for key in present_ca]
        if any(item != normalized[0] for item in normalized[1:]):
            raise McpConfigError("MCP ca_bundle aliases conflict")
        ca_value = normalized[0]
    for key in ca_keys:
        data.pop(key, None)
    if has_ca:
        data["ca_bundle"] = ca_value
    tls_keys = ("tls_verify", "tlsVerify", "verify_tls", "verifyTls")
    present_tls = [key for key in tls_keys if key in data]
    tls_verify = True
    if present_tls:
        values = [data[key] for key in present_tls]
        if any(not isinstance(value, bool) for value in values):
            raise McpConfigError("MCP tls_verify must be bool")
        if any(value != values[0] for value in values[1:]):
            raise McpConfigError("MCP tls_verify aliases conflict")
        tls_verify = bool(values[0])
    for key in tls_keys:
        data.pop(key, None)
    if present_tls:
        data["tls_verify"] = tls_verify
    return has_ca, tls_verify


def _normalize_mcp_proxy(data: dict[str, object]) -> str | None:
    keys = ("proxy_url", "proxy", "http_proxy", "https_proxy")
    values = [data[key] for key in keys if key in data and data[key] is not None]
    if len(values) > 1:
        raise McpConfigError("pass one of proxy_url/proxy/http_proxy/https_proxy, not multiple")
    proxy = values[0] if values else None
    if proxy is not None:
        if not isinstance(proxy, str) or not proxy.strip():
            raise McpConfigError("MCP proxy_url must be a non-empty URL or None")
        if any(ch in proxy for ch in "\r\n\x00") or any(ch.isspace() for ch in proxy):
            raise McpConfigError("MCP proxy_url must not contain whitespace/control characters")
        try:
            parsed = urlsplit(proxy)
        except ValueError as error:
            raise McpConfigError("invalid MCP proxy_url") from error
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise McpConfigError("MCP proxy_url must be absolute http(s) URL")
        try:
            port = parsed.port
        except ValueError as error:
            raise McpConfigError("invalid MCP proxy_url port") from error
        if port is not None and not 1 <= port <= 65535:
            raise McpConfigError("MCP proxy_url port must be between 1 and 65535")
    for key in keys:
        data.pop(key, None)
    if proxy is not None:
        data["proxy_url"] = proxy
    return proxy if isinstance(proxy, str) else None


def _parse_env_bool(env: Mapping[str, str], name: str, *, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    text = raw.strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise BrowserConfigError(f"{name} must be a boolean")


def _parse_domains(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        items = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise BrowserConfigError("browser_allowed_domains must contain non-empty strings")
            items.append(item.strip())
    else:
        raise BrowserConfigError("browser_allowed_domains must be a comma-list or string list")
    domains: list[str] = []
    for item in items:
        value = item.strip().lower().rstrip(".")
        if not value:
            continue
        domains.append(value)
    return tuple(domains)


def _resolve_browser_config(
    domains_value: object,
    allow_private_value: object,
    *,
    env: Mapping[str, str],
) -> tuple[bool, tuple[str, ...], bool]:
    domains: tuple[str, ...] = ()
    enabled = False
    if domains_value is not _UNSET:
        if domains_value is not None:
            domains = _parse_domains(domains_value)
            enabled = True
    elif "HELLEN_BROWSER_ALLOWED_DOMAINS" in env:
        domains = _parse_domains(env.get("HELLEN_BROWSER_ALLOWED_DOMAINS") or "")
        enabled = True
    if allow_private_value is None:
        allow_private = _parse_env_bool(env, "HELLEN_BROWSER_ALLOW_PRIVATE", default=False)
    elif isinstance(allow_private_value, bool):
        allow_private = allow_private_value
    else:
        raise BrowserConfigError("browser_allow_private must be bool or None")
    return enabled, domains, allow_private


def _resolve_web_fetch_config(
    *,
    web_allowed_hosts: object,
    web_fetch_allowed_hosts: object,
    web_blocked_hosts: object,
    web_fetch_blocked_hosts: object,
    web_max_bytes: int | None,
    web_fetch_max_bytes: int | None,
    web_timeout: float | None,
    web_fetch_timeout: float | None,
    env: Mapping[str, str],
) -> WebFetchConfig:
    def _alias_hosts(
        left: object,
        right: object,
        *,
        name: str,
    ) -> object:
        if left is not _UNSET and right is not _UNSET:
            if left is None or right is None:
                if left is not right:
                    raise WebFetchConfigError(f"web {name} aliases conflict")
                return None
            parsed_left = parse_web_hosts(left, name=name)
            parsed_right = parse_web_hosts(right, name=name)
            if parsed_left != parsed_right:
                raise WebFetchConfigError(f"web {name} aliases conflict")
            return left
        if left is not _UNSET:
            return left
        if right is not _UNSET:
            return right
        return _UNSET

    allowed_raw = _alias_hosts(
        web_allowed_hosts,
        web_fetch_allowed_hosts,
        name="allowed_hosts",
    )
    if allowed_raw is _UNSET:
        if "HELLEN_WEB_ALLOWED_HOSTS" in env:
            enabled = True
            allowed_hosts = parse_web_hosts(
                env.get("HELLEN_WEB_ALLOWED_HOSTS") or "",
                name="allowed_hosts",
            )
        else:
            enabled = False
            allowed_hosts = ()
    elif allowed_raw is None:
        enabled = False
        allowed_hosts = ()
    else:
        enabled = True
        allowed_hosts = parse_web_hosts(allowed_raw, name="allowed_hosts")

    blocked_raw = _alias_hosts(
        web_blocked_hosts,
        web_fetch_blocked_hosts,
        name="blocked_hosts",
    )
    if blocked_raw is _UNSET:
        if "HELLEN_WEB_BLOCKED_HOSTS" in env:
            blocked_hosts = parse_web_hosts(
                env.get("HELLEN_WEB_BLOCKED_HOSTS") or "",
                name="blocked_hosts",
            )
        else:
            blocked_hosts = ()
    elif blocked_raw is None:
        blocked_hosts = ()
    else:
        blocked_hosts = parse_web_hosts(blocked_raw, name="blocked_hosts")

    max_values = [value for value in (web_max_bytes, web_fetch_max_bytes) if value is not None]
    if len(max_values) == 2:
        if parse_web_max_bytes(max_values[0]) != parse_web_max_bytes(max_values[1]):
            raise WebFetchConfigError("web max_bytes aliases conflict")
        max_bytes = parse_web_max_bytes(max_values[0])
    elif max_values:
        max_bytes = parse_web_max_bytes(max_values[0])
    else:
        raw_max = env.get("HELLEN_WEB_MAX_BYTES")
        if raw_max is None or not raw_max.strip():
            max_bytes = DEFAULT_WEB_MAX_BYTES
        else:
            max_bytes = parse_web_max_bytes(raw_max, name="web max_bytes")

    timeout_values = [value for value in (web_timeout, web_fetch_timeout) if value is not None]
    if len(timeout_values) == 2:
        if parse_web_timeout(timeout_values[0]) != parse_web_timeout(timeout_values[1]):
            raise WebFetchConfigError("web timeout aliases conflict")
        timeout = parse_web_timeout(timeout_values[0])
    elif timeout_values:
        timeout = parse_web_timeout(timeout_values[0])
    else:
        raw_timeout = env.get("HELLEN_WEB_TIMEOUT")
        if raw_timeout is None or not raw_timeout.strip():
            timeout = DEFAULT_WEB_TIMEOUT
        else:
            timeout = parse_web_timeout(raw_timeout, name="web timeout")

    return WebFetchConfig(
        enabled=enabled,
        allowed_hosts=allowed_hosts,
        blocked_hosts=blocked_hosts,
        max_bytes=max_bytes,
        timeout=timeout,
    )


def _load_mcp_payload(raw: object) -> object:
    if isinstance(raw, McpServerConfig):
        return [raw]
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        return list(raw)
    if not isinstance(raw, str | Path):
        raise McpConfigError("MCP config must be JSON, a file path, or a list of servers")
    if isinstance(raw, Path):
        path = raw.expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise McpConfigError(f"cannot read MCP config file: {error}") from error
    else:
        text = raw.strip()
        if not text:
            return []
        if text.startswith("[") or text.startswith("{"):
            pass
        else:
            path = Path(text).expanduser()
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                # A non-JSON string is treated as a path; report config error, not JSON.
                raise McpConfigError(
                    "MCP config must be valid JSON or an existing file path"
                ) from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise McpConfigError(f"invalid MCP config JSON at line {error.lineno}") from error


def _parse_mcp_server(item: object) -> McpServerConfig:
    if isinstance(item, McpServerConfig):
        return item
    if not isinstance(item, Mapping):
        raise McpConfigError("MCP server entry must be an object or McpServerConfig")
    unknown = set(item) - _MCP_SERVER_FIELDS
    if unknown:
        raise McpConfigError(f"unknown MCP server fields: {sorted(unknown)}")
    data = dict(item)
    if "timeout" in data and "timeout_s" not in data:
        data["timeout_s"] = data.pop("timeout")
    if "args" in data:
        raw_args = data["args"]
        if isinstance(raw_args, str | bytes | bytearray) or not isinstance(raw_args, Sequence):
            raise McpConfigError("MCP args must be a list of strings")
        if any(not isinstance(part, str) for part in raw_args):
            raise McpConfigError("MCP args must contain strings")
    if "allowed" in data and data["allowed"] is not None and not isinstance(data["allowed"], bool):
        raise McpConfigError("MCP allowed must be bool or null")
    if "trusted" in data and not isinstance(data["trusted"], bool):
        raise McpConfigError("MCP trusted must be bool")
    if "env" in data and data["env"] is not None:
        raw_env = data["env"]
        if not isinstance(raw_env, Mapping):
            raise McpConfigError("MCP env must be an object")
        if any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in raw_env.items()
        ):
            raise McpConfigError("MCP env must contain string keys and values")
    if "timeout_s" in data:
        timeout = data["timeout_s"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise McpConfigError("MCP timeout_s must be a positive finite number")
    if "transport" in data and "type" in data and data.get("transport") != data.get("type"):
        raise McpConfigError("MCP transport and type differ")
    if "url" in data and "endpoint" in data and data.get("url") != data.get("endpoint"):
        raise McpConfigError("MCP url and endpoint differ")
    if "headers" in data:
        _validate_mcp_headers(data.get("headers"))
    _validate_mcp_bearer_token(data)
    oauth_config = _validate_mcp_oauth(data)
    has_tls, tls_verify = _normalize_mcp_tls(data)
    proxy_url = _normalize_mcp_proxy(data)
    if "max_redirects" in data:
        raw_redirects = data["max_redirects"]
        if (
            isinstance(raw_redirects, bool)
            or not isinstance(raw_redirects, int)
            or raw_redirects < 0
            or raw_redirects > 20
        ):
            raise McpConfigError("MCP max_redirects must be an integer between 0 and 20")
    try:
        config = McpServerConfig.from_mapping(data)
    except (TypeError, ValueError) as error:
        raise McpConfigError(f"invalid MCP server config: {error}") from error
    has_url = data.get("url") is not None or data.get("endpoint") is not None
    has_headers = bool(data.get("headers"))
    has_token = any(
        data.get(key) is not None for key in ("bearer_token", "bearer", "auth_token", "token")
    )
    if config.is_stdio:
        if oauth_config is not None:
            raise McpConfigError("MCP oauth requires http(s) transport")
        if has_tls or tls_verify is False:
            raise McpConfigError("MCP TLS options require http(s) transport")
        if proxy_url is not None:
            raise McpConfigError("MCP proxy options require http(s) transport")
        if has_url or has_headers or has_token or "max_redirects" in data:
            raise McpConfigError("MCP HTTP fields are not allowed for stdio transport")
        if config.is_http:  # pragma: no cover - defensive
            raise McpConfigError("invalid MCP transport")
    else:
        if config.url is None:
            raise McpConfigError("MCP HTTP server url is required")
        if data.get("command") is not None or "args" in data:
            raise McpConfigError("MCP HTTP server must not specify command or args")
    return config


def _resolve_mcp_servers(value: object, *, env: Mapping[str, str]) -> tuple[McpServerConfig, ...]:
    raw: object = value
    if raw is _UNSET:
        raw = None
        for name in ("HELLEN_MCP_SERVERS", "HELLEN_MCP_CONFIG", "HELLEN_MCP_SERVERS_FILE"):
            if name in env:
                raw = env.get(name)
                break
    if raw is None:
        return ()
    payload = _load_mcp_payload(raw)
    if isinstance(payload, Mapping):
        if "servers" in payload:
            items = payload["servers"]
        elif "mcp_servers" in payload:
            items = payload["mcp_servers"]
        elif "mcpServers" in payload:
            items = payload["mcpServers"]
        elif any(key in payload for key in ("command", "server_id", "id", "name")):
            items = [payload]
        else:
            raise McpConfigError("MCP config object must contain servers or a server entry")
    elif isinstance(payload, Sequence) and not isinstance(payload, str | bytes | bytearray):
        items = list(payload)
    else:
        raise McpConfigError("MCP config must be a list of servers")
    if not isinstance(items, Sequence) or isinstance(items, str | bytes | bytearray):
        raise McpConfigError("MCP servers must be a list")
    configs: list[McpServerConfig] = []
    seen: set[str] = set()
    for item in items:
        config = _parse_mcp_server(item)
        if config.server_id in seen:
            raise McpConfigError(f"duplicate MCP server_id: {config.server_id!r}")
        seen.add(config.server_id)
        configs.append(config)
    return tuple(configs)


def _mcp_metadata(configs: Sequence[McpServerConfig], enabled: bool) -> dict[str, object]:
    servers: list[dict[str, object]] = []
    for config in configs:
        entry: dict[str, object] = {
            "server_id": config.server_id,
            "allowed": config.allowed is True,
            "timeout_s": config.timeout_s,
        }
        if config.is_http:
            entry.update(
                {
                    "transport": config.transport,
                    "url": config.safe_url,
                    "max_redirects": config.max_redirects,
                    "ca_bundle": (str(config.ca_bundle) if config.ca_bundle is not None else None),
                    "tls_verify": config.tls_verify,
                    "tls_insecure": not config.tls_verify,
                    "proxy_url": config.safe_proxy_url,
                }
            )
        if config.oauth is not None:
            oauth = config.oauth
            entry["oauth"] = {
                "enabled": True,
                "client_id": oauth.client_id,
                "token_url": oauth.safe_token_url,
                "scopes": list(oauth.scopes),
                "grant_type": oauth.grant_type
                or ("refresh_token" if oauth.refresh_token else "client_credentials"),
                "client_auth": oauth.client_secret is not None,
                "refreshable": oauth.refresh_token is not None,
                "cached_access": oauth.access_token is not None,
                "custom_headers": bool(oauth.token_headers),
                "expiry": oauth.expiry_timestamp,
                "leeway": oauth.leeway,
            }
        servers.append(entry)
    return {"enabled": enabled, "servers": servers}


def _resolve_desktop_backend(
    desktop_backend: DesktopBackend | None,
) -> DesktopBackend | None:
    if desktop_backend is None:
        return None
    if not callable(getattr(desktop_backend, "list_windows", None)) or not callable(
        getattr(desktop_backend, "screenshot", None)
    ):
        raise ValueError("desktop_backend must implement DesktopBackend protocol")
    return desktop_backend


def _desktop_metadata(backend: DesktopBackend | None) -> dict[str, object]:
    return {
        "enabled": backend is not None,
        "backend": type(backend).__name__ if backend is not None else None,
        "tools": [],
    }


class _SessionArchiveEngine(ArchiveEngine):
    """ArchiveEngine for configured session scope.

    Harness session/agent entities are constructed with the default archive id;
    normalize them to the configured session scope before validation/storage.
    """

    def _normalize_entity(self, entity: Entity) -> Entity:
        if entity.archive_id != self.archive_id:
            return replace(entity, archive_id=self.archive_id)
        return entity

    def _check_entity_archive(self, entity: Entity) -> Entity:
        return super()._check_entity_archive(self._normalize_entity(entity))

    async def put(
        self,
        entity: Entity,
        context: CommandContext,
        *,
        expected_rev: int | None = None,
    ) -> list[DomainError]:
        return await super().put(
            self._normalize_entity(entity),
            context,
            expected_rev=expected_rev,
        )

    async def append(
        self,
        entity: Entity,
        context: CommandContext,
    ) -> list[DomainError]:
        return await super().append(self._normalize_entity(entity), context)


async def _migrate_catalog_non_card_entities(
    storage: IStorageEngine,
    *,
    session_engine: ArchiveEngine,
    catalog_engine: ArchiveEngine,
) -> tuple[int, int]:
    """Idempotent safe move of non-archive-card entities from catalog to legacy.

    Runtime regression versions created sessions/agent-store entities under
    the reserved ``hellen.catalog`` archive scope. Copy them to the session
    archive scope in one atomic batch (preserving references), then remove the
    source copies. Existing legacy entities are never overwritten; on content
    conflict the legacy entity wins and the catalog copy is left untouched.
    Returns ``(migrated, skipped)``.
    """
    catalog_scope = catalog_engine.archive_id
    session_scope = session_engine.archive_id
    if catalog_scope == session_scope:
        return 0, 0
    catalog_entities = await storage.list_entities(
        include_deleted=True,
        archive_id=catalog_scope,
    )
    non_cards = [
        entity for entity in catalog_entities if str(entity.kind) != str(ARCHIVE_CARD_KIND)
    ]
    if not non_cards:
        return 0, 0
    legacy_entities = await storage.list_entities(
        include_deleted=True,
        archive_id=session_scope,
    )
    legacy_by_id = {str(entity.id): entity for entity in legacy_entities}
    to_write: list[Entity] = []
    source_ids: list[Entity] = []
    skipped = 0
    for entity in non_cards:
        candidate = replace(entity, archive_id=session_scope, rev=0)
        existing = legacy_by_id.get(str(entity.id))
        if existing is None:
            to_write.append(candidate)
            source_ids.append(entity)
            continue
        existing_norm = replace(existing, archive_id=session_scope, rev=0)
        if existing_norm == candidate:
            source_ids.append(entity)
        else:
            skipped += 1
    migrated = 0
    if to_write:
        errors = await storage.bulk_upsert(to_write)
        if errors:
            return 0, skipped + len(to_write)
        migrated = len(to_write)
    for entity in source_ids:
        await storage.delete(entity.id, archive_id=catalog_scope)
    return migrated, skipped


def _resolve_vector_index_path(value: object, *, env: Mapping[str, str]) -> Path | None:
    if value is _UNSET:
        env_raw = env.get("HELLEN_VECTOR_INDEX_PATH")
        if env_raw is None or not env_raw.strip():
            return None
        raw: object = env_raw
    elif value is None:
        return None
    else:
        raw = value
    if isinstance(raw, Path):
        path = raw.expanduser()
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("vector_index_path must be a non-empty path or None")
        path = Path(text).expanduser()
    else:
        raise ValueError("vector_index_path must be a filesystem path or None")
    try:
        if path.exists() and path.is_dir():
            raise ValueError(f"vector_index_path {str(path)!r} must be a file, not a directory")
        if path.exists() and not path.is_file():
            raise ValueError(f"vector_index_path {str(path)!r} must be a regular file path")
        if path.parent.exists() and not path.parent.is_dir():
            raise ValueError(f"vector_index_path parent {str(path.parent)!r} is not a directory")
    except OSError as error:
        raise ValueError(f"vector_index_path is invalid: {error}") from error
    return path


def _resolve_hnsw_index_path(value: object, *, env: Mapping[str, str]) -> Path | None:
    if value is _UNSET:
        env_raw = env.get("HELLEN_HNSW_INDEX_PATH")
        if env_raw is None or not env_raw.strip():
            return None
        raw: object = env_raw
    elif value is None:
        return None
    else:
        raw = value
    if isinstance(raw, Path):
        path = raw.expanduser()
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("hnsw_index_path must be a non-empty path or None")
        path = Path(text).expanduser()
    else:
        raise ValueError("hnsw_index_path must be a filesystem path or None")
    try:
        if path.exists() and not path.is_dir():
            raise ValueError(f"hnsw_index_path {str(path)!r} must be a directory path")
        if path.parent.exists() and not path.parent.is_dir():
            raise ValueError(f"hnsw_index_path parent {str(path.parent)!r} is not a directory")
    except OSError as error:
        raise ValueError(f"hnsw_index_path is invalid: {error}") from error
    return path


def _resolve_hnsw_int_option(
    value: object,
    *,
    env: Mapping[str, str],
    env_name: str,
    arg_name: str,
    default: int,
    minimum: int,
) -> tuple[int, bool]:
    if value is not _UNSET:
        if value is None:
            return default, False
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{arg_name} must be an integer >= {minimum}")
        number = value
    else:
        env_raw = env.get(env_name)
        if env_raw is None or not env_raw.strip():
            return default, False
        try:
            number = int(env_raw.strip())
        except ValueError as error:
            raise ValueError(f"{arg_name} must be an integer >= {minimum}") from error
    if number < minimum:
        raise ValueError(f"{arg_name} must be an integer >= {minimum}")
    return number, True


def _resolve_text_index_path(value: object, *, env: Mapping[str, str]) -> Path | None:
    if value is _UNSET:
        env_raw = env.get("HELLEN_TEXT_INDEX_PATH")
        if env_raw is None or not env_raw.strip():
            return None
        raw: object = env_raw
    elif value is None:
        return None
    else:
        raw = value
    if isinstance(raw, Path):
        path = raw.expanduser()
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("text_index_path must be a non-empty path or None")
        path = Path(text).expanduser()
    else:
        raise ValueError("text_index_path must be a filesystem path or None")
    try:
        if path.exists() and path.is_dir():
            raise ValueError(f"text_index_path {str(path)!r} must be a file, not a directory")
        if path.exists() and not path.is_file():
            raise ValueError(f"text_index_path {str(path)!r} must be a regular file path")
        if path.parent.exists() and not path.parent.is_dir():
            raise ValueError(f"text_index_path parent {str(path.parent)!r} is not a directory")
    except OSError as error:
        raise ValueError(f"text_index_path is invalid: {error}") from error
    return path


def _resolve_archive_id(value: object, *, env: Mapping[str, str]) -> str:
    if value is not _UNSET and value is not None:
        raw: object = value
    else:
        env_raw = env.get("HELLEN_ARCHIVE_ID")
        raw = DEFAULT_ARCHIVE_ID if env_raw is None or not env_raw.strip() else env_raw
    try:
        if isinstance(raw, ArchiveId):
            resolved = raw
        elif isinstance(raw, str):
            resolved = ArchiveId.parse(raw)
        else:
            raise ValueError("archive_id must be a string")
    except (TypeError, ValueError) as error:
        raise ArchiveValidationError(f"archive_id is invalid: {error}") from error
    if is_reserved_archive_id(resolved):
        raise ArchiveValidationError(
            f"archive_id {str(resolved)!r} is reserved for the system catalog archive"
        )
    return str(resolved)


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    """Что shell должен знать о запущенном sidecar."""

    url: str
    token: str
    data_dir: Path
    api_url: str = ""
    instance_id: str = ""
    api_version: str = API_VERSION
    capabilities: tuple[str, ...] = ()
    models: tuple[dict[str, object], ...] = ()
    tools: tuple[dict[str, object], ...] = ()
    max_agent_depth: int | None = DEFAULT_MAX_AGENT_DEPTH
    max_invocation_hops: int = DEFAULT_MAX_INVOCATION_HOPS
    description_generator: dict[str, object] = field(default_factory=dict)
    dyn_generator: dict[str, object] = field(default_factory=dict)
    dyn_summary_generator: dict[str, object] = field(default_factory=dict)
    dyn_summary: dict[str, object] = field(default_factory=dict)
    agents_wait: dict[str, object] = field(default_factory=dict)
    agents: dict[str, object] = field(default_factory=dict)
    blobs: dict[str, object] = field(default_factory=dict)
    max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS
    shell_sandbox: str | None = None
    shell_root: str | None = None
    shell_mode: str = "workspace-write"
    shell_sandbox_mode: str = "workspace-write"
    shell_allow_danger_full_access: bool = False
    shell_rlimits: dict[str, int | None] = field(default_factory=dict)
    shell_jobs: dict[str, object] = field(default_factory=dict)
    shell_tools: tuple[str, ...] = ()
    shell_jobs_api: dict[str, object] = field(default_factory=dict)
    shell: dict[str, object] = field(default_factory=dict)
    browser: dict[str, object] = field(default_factory=dict)
    desktop: dict[str, object] = field(default_factory=dict)
    desktop_enabled: bool = False
    desktop_backend: str | None = None
    web_fetch: dict[str, object] = field(default_factory=dict)
    web_fetch_enabled: bool = False
    web_fetch_allowed_hosts: tuple[str, ...] = ()
    web_fetch_blocked_hosts: tuple[str, ...] = ()
    spill: dict[str, object] = field(default_factory=dict)
    spill_enabled: bool = False
    mcp: dict[str, object] = field(default_factory=dict)
    browser_enabled: bool = False
    browser_allowed_domains: tuple[str, ...] = ()
    browser_allow_private: bool = False
    mcp_enabled: bool = False
    mcp_servers: tuple[dict[str, object], ...] = ()
    lsp: dict[str, object] = field(default_factory=dict)
    lsp_enabled: bool = False
    lsp_server: dict[str, object] | None = None
    archives: dict[str, object] = field(default_factory=dict)
    archive_catalog: dict[str, object] = field(default_factory=dict)
    vector_index: dict[str, object] = field(default_factory=dict)
    text_index: dict[str, object] = field(default_factory=dict)
    embedding: dict[str, object] = field(default_factory=dict)
    tool_audit: dict[str, object] = field(default_factory=dict)
    audit: dict[str, object] = field(default_factory=dict)
    tool_audit_log: str | None = None
    tool_audit_enabled: bool = False
    tool_plugins: dict[str, object] = field(default_factory=dict)
    available_archive_types: dict[str, str] = field(default_factory=dict)


class Runtime:
    """Один процесс: агент, Агора и UI на свободных loopback-портах."""

    def __init__(
        self,
        data_dir: Path,
        host: str = "127.0.0.1",
        *,
        archive_id: str | ArchiveId | None | _Unset = _UNSET,
        vector_index_path: Path | str | None | _Unset = _UNSET,
        hnsw_index_path: Path | str | None | _Unset = _UNSET,
        hnsw_m: int | None | _Unset = _UNSET,
        hnsw_ef_construction: int | None | _Unset = _UNSET,
        hnsw_ef_search: int | None | _Unset = _UNSET,
        hnsw_exact_scan_threshold: int | None | _Unset = _UNSET,
        text_index_path: Path | str | None | _Unset = _UNSET,
        embedding_registry: EmbeddingProviderRegistry | None = None,
        embedding_url: str | None | _Unset = _UNSET,
        embedding_model: str | None | _Unset = _UNSET,
        embedding_model_key: str | None | _Unset = _UNSET,
        embedding_provider_id: str | None | _Unset = _UNSET,
        embedding_api_key: str | None | _Unset = _UNSET,
        embedding_dimension: int | None | _Unset = _UNSET,
        embedding_timeout: float | None | _Unset = _UNSET,
        embedding_normalized: bool | None | _Unset = _UNSET,
        embedding_batch: int | None | _Unset = _UNSET,
        embedding_local_model: str | None | _Unset = _UNSET,
        embedding_local_model_key: str | None | _Unset = _UNSET,
        embedding_local_dimension: int | None | _Unset = _UNSET,
        embedding_local_normalized: bool | None | _Unset = _UNSET,
        embedding_local_device: str | None | _Unset = _UNSET,
        embedding_local_batch: int | None | _Unset = _UNSET,
        embedding_local_loader: Callable[..., Any] | None = None,
        embedding_onnx_model_path: Path | str | None | _Unset = _UNSET,
        embedding_onnx_model_id: str | None | _Unset = _UNSET,
        embedding_onnx_model_key: str | None | _Unset = _UNSET,
        embedding_onnx_dimension: int | None | _Unset = _UNSET,
        embedding_onnx_normalized: bool | None | _Unset = _UNSET,
        embedding_onnx_max_tokens: int | None | _Unset = _UNSET,
        embedding_onnx_batch: int | None | _Unset = _UNSET,
        embedding_onnx_input_names: (
            Mapping[str, str] | Sequence[str] | str | None | _Unset
        ) = _UNSET,
        embedding_onnx_output_name: str | None | _Unset = _UNSET,
        embedding_onnx_pooling: str | None | _Unset = _UNSET,
        embedding_onnx_tokenizer_path: Path | str | None | _Unset = _UNSET,
        embedding_onnx_session_loader: Callable[..., Any] | None = None,
        embedding_onnx_tokenizer_loader: Callable[..., Any] | None = None,
        responder: IResponder | None = None,
        model_provider: IModelProvider | None = None,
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
        blob_store: IBlobStore | None = None,
        blob_max_bytes: int | None = None,
        image_backend: ImageBackend | None = None,
        image_url: str | None = None,
        image_api_key: str | None = None,
        image_timeout: float | None = None,
        max_agent_depth: int | None | _Unset = _UNSET,
        max_invocation_hops: int | None | _Unset = _UNSET,
        max_result_tokens: int | None | _Unset = _UNSET,
        shell_sandbox: str | SandboxBackend | None | _Unset = _UNSET,
        shell_root: Path | str | None = None,
        shell_sandbox_mode: SandboxMode | str | None | _Unset = _UNSET,
        shell_allow_danger_full_access: bool | None | _Unset = _UNSET,
        shell_rlimits: SandboxRlimits | Mapping[str, object] | str | None | _Unset = _UNSET,
        browser_allowed_domains: Sequence[str] | str | None | _Unset = _UNSET,
        browser_allow_private: bool | None = None,
        browser_tool: BrowserTool | None = None,
        desktop_backend: DesktopBackend | None = None,
        web_allowed_hosts: Sequence[str] | str | None | _Unset = _UNSET,
        web_fetch_allowed_hosts: Sequence[str] | str | None | _Unset = _UNSET,
        web_blocked_hosts: Sequence[str] | str | None | _Unset = _UNSET,
        web_fetch_blocked_hosts: Sequence[str] | str | None | _Unset = _UNSET,
        web_max_bytes: int | None = None,
        web_fetch_max_bytes: int | None = None,
        web_timeout: float | None = None,
        web_fetch_timeout: float | None = None,
        mcp_servers: (
            Sequence[McpServerConfig | Mapping[str, object]] | str | Path | None | _Unset
        ) = _UNSET,
        lsp_server: (
            LspServerConfig | LspQueryTool | Mapping[str, object] | str | Path | None | _Unset
        ) = _UNSET,
        lsp_config: (
            LspServerConfig | LspQueryTool | Mapping[str, object] | str | Path | None | _Unset
        ) = _UNSET,
        tool_audit_log: Path | str | bool | None | _Unset = _UNSET,
        audit_log: Path | str | bool | None | _Unset = _UNSET,
        tool_audit_max_bytes: int | None = None,
        tool_audit_max_files: int | None = None,
        audit_sink: ToolAuditSink | None = None,
        description_model: str | None = None,
        description_max_chars: int | None = None,
        description_timeout: float | None = None,
        description_generator: ToolDescriptionGenerator | None = None,
        dyn_summary_model: str | None = None,
        dyn_summary_max_chars: int | None = None,
        dyn_summary_timeout: float | None = None,
        dyn_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
        dyn_summary_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
        dyn_generator_timeout_s: float | None = None,
        tool_dispatcher: ToolDispatcher | ToolRegistry | None = None,
        token_registry: RuntimeTokenRegistry | None = None,
        client_tokens: Mapping[str, ClientToken | Mapping[str, Any]] | None = None,
        sse_heartbeat_s: float = 15.0,
        chat_stream_timeout_s: float = 60.0,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.host = host
        self._archive_id = _resolve_archive_id(archive_id, env=os.environ)
        self._vector_index_path = _resolve_vector_index_path(
            vector_index_path,
            env=os.environ,
        )
        self._hnsw_index_path = _resolve_hnsw_index_path(
            hnsw_index_path,
            env=os.environ,
        )
        if self._vector_index_path is not None and self._hnsw_index_path is not None:
            raise ValueError("vector_index_path and hnsw_index_path are mutually exclusive")
        active_vector_path = (
            self._hnsw_index_path if self._hnsw_index_path is not None else self._vector_index_path
        )
        self._vector_index_backend: str | None = (
            "hnsw"
            if self._hnsw_index_path is not None
            else "sqlite"
            if self._vector_index_path is not None
            else None
        )
        hnsw_m_value, hnsw_m_set = _resolve_hnsw_int_option(
            hnsw_m,
            env=os.environ,
            env_name="HELLEN_HNSW_M",
            arg_name="hnsw_m",
            default=16,
            minimum=2,
        )
        hnsw_ef_construction_value, hnsw_ef_construction_set = _resolve_hnsw_int_option(
            hnsw_ef_construction,
            env=os.environ,
            env_name="HELLEN_HNSW_EF_CONSTRUCTION",
            arg_name="hnsw_ef_construction",
            default=200,
            minimum=1,
        )
        hnsw_ef_search_value, hnsw_ef_search_set = _resolve_hnsw_int_option(
            hnsw_ef_search,
            env=os.environ,
            env_name="HELLEN_HNSW_EF_SEARCH",
            arg_name="hnsw_ef_search",
            default=50,
            minimum=1,
        )
        hnsw_exact_scan_threshold_value, hnsw_exact_scan_threshold_set = _resolve_hnsw_int_option(
            hnsw_exact_scan_threshold,
            env=os.environ,
            env_name="HELLEN_HNSW_EXACT_SCAN_THRESHOLD",
            arg_name="hnsw_exact_scan_threshold",
            default=256,
            minimum=0,
        )
        if (
            hnsw_m_set
            or hnsw_ef_construction_set
            or hnsw_ef_search_set
            or hnsw_exact_scan_threshold_set
        ) and self._hnsw_index_path is None:
            raise ValueError("HNSW tuning options require hnsw_index_path")
        self._hnsw_tuning: dict[str, int] = {
            "m": hnsw_m_value,
            "ef_construction": hnsw_ef_construction_value,
            "ef_search": hnsw_ef_search_value,
            "exact_scan_threshold": hnsw_exact_scan_threshold_value,
        }
        self._vector_index: IVectorIndex | None = None
        self._vector_index_metadata: dict[str, object] = {
            "enabled": False,
            "path": None if active_vector_path is None else str(active_vector_path),
            "entries": 0,
        }
        self._text_index_path = _resolve_text_index_path(
            text_index_path,
            env=os.environ,
        )
        self._text_index: ITextSearchIndex | None = None
        self._text_index_metadata: dict[str, object] = {
            "enabled": False,
            "path": None if self._text_index_path is None else str(self._text_index_path),
            "entries": 0,
        }
        embedding_kwargs: dict[str, object] = {}
        for embedding_arg_name, embedding_arg_value in (
            ("embedding_url", embedding_url),
            ("embedding_model", embedding_model),
            ("embedding_model_key", embedding_model_key),
            ("embedding_provider_id", embedding_provider_id),
            ("embedding_api_key", embedding_api_key),
            ("embedding_dimension", embedding_dimension),
            ("embedding_timeout", embedding_timeout),
            ("embedding_normalized", embedding_normalized),
            ("embedding_batch", embedding_batch),
        ):
            if embedding_arg_value is not _UNSET:
                embedding_kwargs[embedding_arg_name] = embedding_arg_value
        self._embedding_config = EmbeddingConfig.from_sources(
            os.environ,
            **embedding_kwargs,
        )
        self._embedding_registry = (
            embedding_registry if embedding_registry is not None else EmbeddingProviderRegistry()
        )
        http_embedding_provider = self._embedding_config.make_provider()
        if http_embedding_provider is not None:
            try:
                self._embedding_registry.register(http_embedding_provider)
            except EmbeddingValidationError as error:
                raise ValueError(f"invalid HTTP embedding provider config: {error}") from error
        local_embedding_kwargs: dict[str, object] = {}
        for embedding_arg_name, embedding_arg_value in (
            ("embedding_local_model", embedding_local_model),
            ("embedding_local_model_key", embedding_local_model_key),
            ("embedding_local_dimension", embedding_local_dimension),
            ("embedding_local_normalized", embedding_local_normalized),
            ("embedding_local_device", embedding_local_device),
            ("embedding_local_batch", embedding_local_batch),
        ):
            if embedding_arg_value is not _UNSET:
                local_embedding_kwargs[embedding_arg_name] = embedding_arg_value
        self._local_embedding_config = LocalEmbeddingProviderConfig.from_sources(
            os.environ,
            embedding_local_loader=embedding_local_loader,
            **local_embedding_kwargs,
        )
        register_local_embedding_provider(
            self._embedding_registry,
            self._local_embedding_config,
            loader=embedding_local_loader,
        )
        onnx_embedding_kwargs: dict[str, object] = {}
        for onnx_arg_name, onnx_arg_value in (
            ("embedding_onnx_model_path", embedding_onnx_model_path),
            ("embedding_onnx_model_id", embedding_onnx_model_id),
            ("embedding_onnx_model_key", embedding_onnx_model_key),
            ("embedding_onnx_dimension", embedding_onnx_dimension),
            ("embedding_onnx_normalized", embedding_onnx_normalized),
            ("embedding_onnx_max_tokens", embedding_onnx_max_tokens),
            ("embedding_onnx_batch", embedding_onnx_batch),
            ("embedding_onnx_input_names", embedding_onnx_input_names),
            ("embedding_onnx_output_name", embedding_onnx_output_name),
            ("embedding_onnx_pooling", embedding_onnx_pooling),
            ("embedding_onnx_tokenizer_path", embedding_onnx_tokenizer_path),
        ):
            if onnx_arg_value is not _UNSET:
                onnx_embedding_kwargs[onnx_arg_name] = onnx_arg_value
        self._onnx_embedding_config = OnnxEmbeddingProviderConfig.from_sources(
            os.environ,
            embedding_onnx_session_loader=embedding_onnx_session_loader,
            embedding_onnx_tokenizer_loader=embedding_onnx_tokenizer_loader,
            **onnx_embedding_kwargs,
        )
        register_onnx_embedding_provider(
            self._embedding_registry,
            self._onnx_embedding_config,
            session_loader=embedding_onnx_session_loader,
            tokenizer_loader=embedding_onnx_tokenizer_loader,
        )
        http_embedding_metadata = self._embedding_config.metadata()
        local_embedding_metadata = self._local_embedding_config.metadata()
        onnx_embedding_metadata = self._onnx_embedding_config.metadata()
        provider_ids: list[str] = []
        provider_details: list[dict[str, object]] = []
        for provider in self._embedding_registry.providers:
            if isinstance(provider, LocalSentenceTransformerProvider):
                local_config_meta = provider.config
                provider_id = local_config_meta.provider_id
                model_key_text = local_config_meta.model_key
                model_id_text = local_config_meta.model_id or local_config_meta.model_name
                dimension_value = local_config_meta.dimension
                dtype_value = local_config_meta.dtype
                normalized_value = local_config_meta.normalized
                kind = "local"
            elif isinstance(provider, HttpEmbeddingProvider):
                http_config_meta = provider.config
                provider_id = http_config_meta.provider_id
                model_key_text = http_config_meta.model_key
                model_id_text = http_config_meta.model
                dimension_value = http_config_meta.dimension
                dtype_value = http_config_meta.dtype
                normalized_value = http_config_meta.normalized
                kind = "http"
            elif isinstance(provider, OnnxEmbeddingProvider):
                onnx_config_meta = provider.config
                provider_id = onnx_config_meta.provider_id
                model_key_text = onnx_config_meta.model_key
                model_id_text = onnx_config_meta.model_id or onnx_config_meta.model_path
                dimension_value = onnx_config_meta.dimension
                dtype_value = onnx_config_meta.dtype
                normalized_value = onnx_config_meta.normalized
                kind = "onnx"
            elif isinstance(provider, HashEmbeddingProvider):
                spec = provider.spec
                provider_id = spec.provider_id
                model_key_text = spec.model_key
                model_id_text = spec.model_id
                dimension_value = spec.dimension
                dtype_value = spec.dtype
                normalized_value = spec.normalized
                kind = "hash"
            else:
                try:
                    spec = provider.spec
                except Exception:
                    continue
                provider_id = spec.provider_id
                model_key_text = spec.model_key
                model_id_text = spec.model_id
                dimension_value = spec.dimension
                dtype_value = spec.dtype
                normalized_value = spec.normalized
                kind = "custom"
            if provider_id not in provider_ids:
                provider_ids.append(provider_id)
            provider_details.append(
                {
                    "provider_id": provider_id,
                    "model_key": model_key_text,
                    "model_id": model_id_text,
                    "dimension": dimension_value,
                    "dtype": dtype_value,
                    "normalized": normalized_value,
                    "kind": kind,
                }
            )
        self._embedding_metadata = {
            **http_embedding_metadata,
            "enabled": bool(
                http_embedding_metadata["enabled"]
                or local_embedding_metadata["enabled"]
                or onnx_embedding_metadata["enabled"]
            ),
            "http": dict(http_embedding_metadata),
            "local": dict(local_embedding_metadata),
            "onnx": dict(onnx_embedding_metadata),
            "providers": sorted(provider_ids),
            "provider_details": provider_details,
            "model_keys": list(self._embedding_registry.model_keys),
            "local_model": local_embedding_metadata["model_name"],
            "local_model_key": local_embedding_metadata["model_key"],
            "local_dimension": local_embedding_metadata["dimension"],
            "local_normalized": local_embedding_metadata["normalized"],
            "local_device": local_embedding_metadata["device"],
            "local_batch": local_embedding_metadata["batch"],
            "onnx_model_path": onnx_embedding_metadata["model_path"],
            "onnx_model_id": onnx_embedding_metadata["model_id"],
            "onnx_model_key": onnx_embedding_metadata["model_key"],
            "onnx_dimension": onnx_embedding_metadata["dimension"],
            "onnx_normalized": onnx_embedding_metadata["normalized"],
            "onnx_max_tokens": onnx_embedding_metadata["max_tokens"],
            "onnx_batch": onnx_embedding_metadata["batch"],
            "onnx_input_names": onnx_embedding_metadata["input_names"],
            "onnx_output_name": onnx_embedding_metadata["output_name"],
            "onnx_pooling": onnx_embedding_metadata["pooling"],
            "onnx_tokenizer_path": onnx_embedding_metadata["tokenizer_path"],
        }
        self._responder = responder
        self._tool_dispatcher = tool_dispatcher
        self._max_agent_depth = _resolve_max_agent_depth(max_agent_depth)
        self._max_invocation_hops = _resolve_max_invocation_hops(
            max_invocation_hops,
            self._max_agent_depth,
        )
        self._shell_mode = _resolve_shell_mode(shell_sandbox_mode, env=os.environ)
        self._shell_allow_danger_full_access = _resolve_shell_allow_danger(
            shell_allow_danger_full_access,
            env=os.environ,
        )
        self._shell_rlimits = _resolve_shell_rlimits(shell_rlimits, env=os.environ)
        self._shell_rlimits_metadata: dict[str, int | None] = self._shell_rlimits.to_dict()
        self._shell_sandbox_backend, self._shell_sandbox_name = _resolve_shell_sandbox(
            shell_sandbox,
            env=os.environ,
            mode=self._shell_mode,
            allow_danger_full_access=self._shell_allow_danger_full_access,
            rlimits=self._shell_rlimits,
        )
        self._shell_root = _resolve_shell_root(shell_root, env=os.environ)
        self._shell_job_manager: JobManager | None = None
        if self._shell_sandbox_backend is not None:
            self._shell_job_manager = JobManager(
                self._shell_root,
                sandbox=self._shell_sandbox_backend,
                mode=self._shell_mode,
                allow_danger_full_access=self._shell_allow_danger_full_access,
                rlimits=self._shell_rlimits,
            )
        self._shell_jobs_metadata: dict[str, object] = {
            "enabled": self._shell_job_manager is not None,
            "manifest": "shell.jobs",
            "tools": [],
            "cleanup_on_stop": True,
        }
        self._shell_tools_metadata: tuple[str, ...] = ()
        self._blob_max_bytes = blob_max_bytes if blob_max_bytes is not None else MAX_BLOB_BYTES
        if self._blob_max_bytes < 1:
            raise ValueError("blob_max_bytes must be positive")
        self._blob_store: IBlobStore = (
            blob_store
            if blob_store is not None
            else FileBlobStore(self.data_dir, max_blob_size=self._blob_max_bytes)
        )
        browser_configured, browser_domains, resolved_browser_private = _resolve_browser_config(
            browser_allowed_domains,
            browser_allow_private,
            env=os.environ,
        )
        if browser_tool is not None:
            self._browser_tool: BrowserTool | None = browser_tool
            if not browser_configured:
                raw_domains = getattr(browser_tool, "_allowed_domains", ())
                if isinstance(raw_domains, Sequence) and not isinstance(raw_domains, str):
                    browser_domains = tuple(str(item) for item in raw_domains)
                raw_private = getattr(browser_tool, "_allow_private", resolved_browser_private)
                if isinstance(raw_private, bool):
                    resolved_browser_private = raw_private
        elif browser_configured:
            browser_backend = PlaywrightBrowserBackend(
                allowed_domains=browser_domains,
                allow_private=resolved_browser_private,
            )
            self._browser_tool = BrowserTool(
                backend=browser_backend,
                blob_store=self._blob_store,
                allowed_domains=browser_domains,
                allow_private=resolved_browser_private,
            )
        else:
            self._browser_tool = None
        self._browser_metadata: dict[str, object] = {
            "enabled": self._browser_tool is not None,
            "allowed_domains": list(browser_domains),
            "allow_private": resolved_browser_private,
        }
        self._desktop_backend = _resolve_desktop_backend(desktop_backend)
        self._desktop_metadata: dict[str, object] = _desktop_metadata(self._desktop_backend)
        self._web_fetch_config = _resolve_web_fetch_config(
            web_allowed_hosts=web_allowed_hosts,
            web_fetch_allowed_hosts=web_fetch_allowed_hosts,
            web_blocked_hosts=web_blocked_hosts,
            web_fetch_blocked_hosts=web_fetch_blocked_hosts,
            web_max_bytes=web_max_bytes,
            web_fetch_max_bytes=web_fetch_max_bytes,
            web_timeout=web_timeout,
            web_fetch_timeout=web_fetch_timeout,
            env=os.environ,
        )
        self._web_fetch_tool: WebFetchTool | None = None
        if self._web_fetch_config.enabled:
            self._web_fetch_tool = WebFetchTool(
                timeout_s=self._web_fetch_config.timeout,
                max_bytes=self._web_fetch_config.max_bytes,
                allowed_hosts=self._web_fetch_config.allowed_hosts or None,
                blocked_hosts=self._web_fetch_config.blocked_hosts or None,
            )
        self._web_fetch_metadata = self._web_fetch_config.metadata()
        self._mcp_configs = _resolve_mcp_servers(mcp_servers, env=os.environ)
        if self._mcp_configs:
            try:
                self._mcp_adapters: tuple[McpToolAdapter, ...] = (
                    McpToolAdapter(self._mcp_configs, allowed_servers=set()),
                )
            except Exception as error:  # noqa: BLE001 - surface config errors
                raise McpConfigError(f"invalid MCP adapter config: {error}") from error
        else:
            self._mcp_adapters = ()
        self._mcp_metadata: dict[str, object] = _mcp_metadata(
            self._mcp_configs,
            bool(self._mcp_adapters),
        )
        self._lsp_tool, self._lsp_config, self._lsp_source = _resolve_lsp_config(
            lsp_server,
            lsp_config,
            env=os.environ,
        )
        self._lsp_metadata: dict[str, object] = _lsp_metadata(
            self._lsp_config,
            self._lsp_tool is not None,
        )
        self._audit_max_bytes = _resolve_audit_positive_int(
            tool_audit_max_bytes,
            "HELLEN_TOOL_AUDIT_MAX_BYTES",
            DEFAULT_MAX_AUDIT_BYTES,
            env=os.environ,
            label="tool_audit_max_bytes",
        )
        self._audit_max_files = _resolve_audit_positive_int(
            tool_audit_max_files,
            "HELLEN_TOOL_AUDIT_MAX_FILES",
            DEFAULT_MAX_AUDIT_FILES,
            env=os.environ,
            label="tool_audit_max_files",
        )
        resolved_audit_path = _resolve_tool_audit_log(
            tool_audit_log,
            audit_log,
            env=os.environ,
            data_dir=self.data_dir,
        )
        if audit_sink is not None:
            self._tool_audit_sink: ToolAuditSink | None = audit_sink
            self._audit_source: str | None = "custom"
        elif resolved_audit_path is not None:
            self._tool_audit_sink = JsonlToolAuditSink(
                resolved_audit_path,
                max_bytes=self._audit_max_bytes,
                max_files=self._audit_max_files,
            )
            self._audit_source = "jsonl"
        else:
            self._tool_audit_sink = None
            self._audit_source = None
        self._tool_audit_log_path = (
            resolved_audit_path if self._tool_audit_sink is not None else None
        )
        self._tool_audit_metadata: dict[str, object] = {
            "enabled": self._tool_audit_sink is not None,
            "path": (
                str(self._tool_audit_log_path) if self._tool_audit_log_path is not None else None
            ),
            "source": self._audit_source,
            "max_bytes": self._audit_max_bytes,
            "max_files": self._audit_max_files,
        }
        self._image_backend: ImageBackend | None = image_backend
        self._image_config: ImageConfig | None = None
        if self._image_backend is None:
            self._image_config = ImageConfig.from_sources(
                os.environ,
                image_url=image_url,
                image_api_key=image_api_key,
                image_timeout=image_timeout,
            )
            if self._image_config.configured:
                self._image_backend = self._image_config.make_backend()
        self._model_settings_store = ModelSettingsStore(self.data_dir)
        file_model_settings = self._model_settings_store.load()
        self._max_result_tokens = _resolve_max_result_tokens(
            max_result_tokens,
            env=os.environ,
            settings=file_model_settings,
        )
        self._model_config = ModelConfig.from_sources(
            os.environ,
            settings=file_model_settings,
            model_url=model_url,
            model=model,
            api_key=api_key,
            model_timeout=model_timeout,
            timeout=timeout,
            model_context_window=model_context_window,
            context_window=context_window,
            model_max_output=model_max_output,
            max_output=max_output,
            model_tokenizer=model_tokenizer,
            tokenizer=tokenizer,
            description_model=description_model,
            description_max_chars=description_max_chars,
            description_timeout=description_timeout,
            dyn_summary_model=dyn_summary_model,
            dyn_summary_max_chars=dyn_summary_max_chars,
            dyn_summary_timeout=dyn_summary_timeout,
            dyn_summary_timeout_s=dyn_generator_timeout_s,
            tool_max_result_tokens=self._max_result_tokens,
        )
        self._model_provider: IModelProvider | None = model_provider
        if self._model_provider is None and self._model_config.configured:
            self._model_provider = self._model_config.make_provider(blob_store=self._blob_store)
        self._model_registry: ModelRegistry | None = (
            ModelRegistry(builtins=[self._model_provider])
            if self._model_provider is not None
            else None
        )
        self._model_provider_id = (
            self._model_provider.manifest.provider_id
            if self._model_provider is not None
            else "echo"
        )
        self._description_config = DescriptionConfig(
            model=self._model_config.description_model,
            max_chars=self._model_config.description_max_chars,
            timeout=self._model_config.description_timeout,
        )
        self._description_generator: ToolDescriptionGenerator | None = description_generator
        if self._description_generator is None and self._description_config.enabled:
            if self._model_registry is None:
                self._model_registry = fallback_description_registry(
                    discover=self._responder is None,
                )
            self._description_generator = self._description_config.make_generator(
                self._model_registry,
            )
        self._description_metadata = self._description_config.metadata(
            self._description_generator,
        )
        if (
            dyn_generator is not None
            and dyn_summary_generator is not None
            and dyn_generator is not dyn_summary_generator
        ):
            raise ValueError("pass dyn_generator or dyn_summary_generator, not both")
        custom_dyn_generator = dyn_generator if dyn_generator is not None else dyn_summary_generator
        self._dyn_summary_config = DynSummaryConfig(
            model=self._model_config.dyn_summary_model,
            max_chars=self._model_config.dyn_summary_max_chars,
            timeout_s=self._model_config.dyn_summary_timeout,
        )
        self._dyn_generator: DynSummaryGenerator | Callable[..., Any] | None = custom_dyn_generator
        if self._dyn_generator is None and self._dyn_summary_config.enabled:
            if self._model_registry is None:
                self._model_registry = fallback_dyn_summary_registry(
                    discover=self._responder is None,
                )
            self._dyn_generator = self._dyn_summary_config.make_generator(
                self._model_registry,
                provider=self._model_provider,
                history_loader=self._load_dyn_history,
                steps_loader=self._load_dyn_steps,
            )
        self._dyn_summary_metadata = self._dyn_summary_config.metadata(
            self._dyn_generator,
        )
        self._sse_heartbeat_s = sse_heartbeat_s
        self._chat_stream_timeout_s = chat_stream_timeout_s
        self._models: tuple[dict[str, object], ...] = ()
        self._tools: tuple[dict[str, object], ...] = ()
        self._events = RuntimeEventBus()
        self._inbox_store = InboxStore(self.data_dir)
        self._inbox_tracker = InboxRunTracker()
        self._inbox_input_source = InboxInputSource(
            self._inbox_store,
            tracker=self._inbox_tracker,
        )
        self._invocation_store = InvocationStore(self.data_dir)
        self._participant_invoker = ParticipantInvocationService(
            self._invocation_store,
            tracker=self._inbox_tracker,
            events=self._events,
            max_hops=self._max_invocation_hops,
        )
        if token_registry is not None and client_tokens is not None:
            raise ValueError("pass token_registry or client_tokens, not both")
        self.token = (
            token_registry.master_token if token_registry is not None else secrets.token_urlsafe(32)
        )
        self._token_registry = token_registry or RuntimeTokenRegistry(
            self.token,
            clients=client_tokens,
        )
        self._spill_sink: RuntimeSpillSink | None = None
        if (
            self._max_result_tokens is not None
            and self._blob_store is not None
            and self._runtime_blob_store_available()
        ):
            self._spill_sink = RuntimeSpillSink(self._blob_store)
        self._spill_metadata = spill_metadata(
            enabled=self._spill_sink is not None,
            max_result_tokens=self._max_result_tokens,
        )
        self.instance_id = uuid.uuid4().hex
        self.api_version = API_VERSION
        capabilities = [
            "health",
            "capabilities",
            "sessions",
            "sessions.lease",
            "sessions.stream",
            "sessions.line",
            "sessions.range_summaries",
            "roles",
            "agents",
            "agents.wait",
            "agents.wait_interruptible",
            "approvals",
            "models",
            "model.settings",
            "profiles",
            "description.generator",
            "dyn_summary.generator",
            "tools",
            "tool_plugins",
            "blobs",
            "blobs.stats",
            "blobs.gc",
            "archive",
            "archive.entities",
            "archives.catalog",
            "archives.entities",
            "archives.similarity",
            "archives.export",
            "archives.import",
            "archives.query",
        ]
        if self._shell_sandbox_backend is not None:
            capabilities.extend(
                [
                    "shell.exec",
                    "shell.jobs",
                    "shell.jobs.http",
                    "shell.jobs.api",
                    "shell.job_start",
                    "shell.job_status",
                    "shell.job_input",
                    "shell.job_resize",
                    "shell.job_termios",
                    "shell.job_output",
                    "shell.job_kill",
                    "shell.job_list",
                ]
            )
        if self._browser_tool is not None:
            capabilities.append("browser")
        if self._desktop_backend is not None:
            capabilities.append("desktop")
        if self._web_fetch_tool is not None:
            capabilities.append("web.fetch")
        if self._mcp_adapters:
            capabilities.append("mcp")
            if any(config.is_http for config in self._mcp_configs):
                capabilities.append("mcp.tls")
            if any(config.oauth is not None for config in self._mcp_configs):
                capabilities.append("mcp.oauth")
            if any(config.proxy_url is not None for config in self._mcp_configs):
                capabilities.append("mcp.proxy")
        if self._lsp_tool is not None:
            capabilities.append("lsp")
            capabilities.append("lsp.query")
        if self._dyn_generator is not None:
            capabilities.append("dyn_summary")
            capabilities.append("dyn_generator")
        if self._spill_sink is not None:
            capabilities.append("spill")
            capabilities.append("tool.spill")
            capabilities.append("tool_result.spill")
        if self._tool_audit_sink is not None:
            capabilities.append("tool.audit")
        capabilities.append("sessions.inbox")
        capabilities.append("sessions.participants")
        capabilities.append("sessions.participant_invoke")
        capabilities.append("sessions.compactions")
        capabilities.append("sessions.notes")
        capabilities.append("notes")
        capabilities.append("workspace")
        capabilities.append("workspace.read")
        capabilities.append("workspace.write")
        if self._vector_index_backend is not None:
            capabilities.append("vector_index")
            capabilities.append("archives.vector_index")
        if self._vector_index_backend == "hnsw":
            capabilities.append("vector_index.hnsw")
        if self._text_index_path is not None:
            capabilities.append("text_index")
            capabilities.append("archives.text_index")
        if (
            self._embedding_config.configured
            or self._local_embedding_config.configured
            or self._onnx_embedding_config.configured
        ):
            capabilities.append("embedding")
        if self._embedding_config.configured:
            capabilities.append("embedding.http")
        if self._local_embedding_config.configured:
            capabilities.append("embedding.local")
        if self._onnx_embedding_config.configured:
            capabilities.append("embedding.onnx")
        self.capabilities: tuple[str, ...] = tuple(capabilities)
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self._agent: AgentRuntime | None = None
        self._worker: RuntimeWorker | None = None
        self._leases: SessionLeaseManager | None = None
        self._api: RuntimeApi | None = None
        self._archive_engine: ArchiveEngine | None = None
        self._archive_storage: IStorageEngine | None = None
        self._session_engine: ArchiveEngine | None = None
        self._catalog_engine: ArchiveEngine | None = None
        self._archive_catalog: ArchiveCatalog | None = None
        self._archives_metadata: dict[str, object] = archive_catalog_metadata(self._archive_id)
        self._available_archive_types: dict[str, str] = {}
        self._tool_plugins_metadata: dict[str, object] = {
            "available": [],
            "rejected": [],
            "available_names": [],
            "rejected_names": [],
            "available_archive_types": {},
            "counts": {"available": 0, "rejected": 0},
        }
        self.info: RuntimeInfo | None = None

    def _runtime_blob_store_available(self) -> bool:
        return (
            self._responder is None
            or self._image_backend is not None
            or self._model_provider is not None
            or self._description_generator is not None
            or self._tool_dispatcher is not None
            or self._browser_tool is not None
            or self._desktop_backend is not None
            or bool(self._mcp_adapters)
        )

    async def _init_vector_index(self, storage: IStorageEngine) -> None:
        hnsw_path = self._hnsw_index_path
        sqlite_path = self._vector_index_path
        path = hnsw_path if hnsw_path is not None else sqlite_path
        if path is None:
            return
        backend = "hnsw" if hnsw_path is not None else "sqlite"
        resolver = StorageResolver()
        index: IVectorIndex | None = None
        try:
            if hnsw_path is not None:
                index = HnswVectorIndex(
                    hnsw_path,
                    M=self._hnsw_tuning["m"],
                    ef_construction=self._hnsw_tuning["ef_construction"],
                    ef_search=self._hnsw_tuning["ef_search"],
                    exact_scan_threshold=self._hnsw_tuning["exact_scan_threshold"],
                )
            else:
                assert sqlite_path is not None
                index = resolver.make_sqlite_vector_index(sqlite_path)
            result = await ArtifactVectorIndexBuilder(
                storage,
                on_error="skip",
            ).build_into(
                index,
                archive_id=None,
            )
            stats = result.stats
        except HnswUnavailableError as error:
            raise ValueError(
                f"cannot initialize HNSW vector index at {str(path)!r}: {error}"
            ) from error
        except Exception as error:
            if index is not None:
                close = getattr(index, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
            raise ValueError(f"cannot initialize vector index at {str(path)!r}: {error}") from error
        self._vector_index = index
        metadata_update: dict[str, object] = {
            "enabled": True,
            "path": str(path),
            "entries": int(stats.count),
            "models": int(stats.models),
            "model_keys": list(stats.model_keys),
            "archives": list(stats.archives),
            "backend": backend,
        }
        if backend == "hnsw":
            tuning = dict(self._hnsw_tuning)
            metadata_update["hnsw"] = tuning
            metadata_update["hnsw_m"] = tuning["m"]
            metadata_update["hnsw_ef_construction"] = tuning["ef_construction"]
            metadata_update["hnsw_ef_search"] = tuning["ef_search"]
            metadata_update["hnsw_exact_scan_threshold"] = tuning["exact_scan_threshold"]
        self._vector_index_metadata.clear()
        self._vector_index_metadata.update(metadata_update)

    async def _close_vector_index(self) -> None:
        index = self._vector_index
        self._vector_index = None
        if index is not None:
            close = getattr(index, "close", None)
            if callable(close):
                close()

    async def _init_text_index(self, storage: IStorageEngine) -> None:
        path = self._text_index_path
        if path is None:
            return
        index: SqliteFtsIndex | None = None
        try:
            schema = await storage.get_schema()
            searchable_axes = tuple(axis.name for axis in schema.axes if axis.searchable)
            index = SqliteFtsIndex(path)
            await TextSearchIndexBuilder(storage).build_into(
                index,
                archive_id=None,
                axes=searchable_axes,
            )
            stats = index.stats(archive_id=None)
        except Exception as error:
            if index is not None:
                close = getattr(index, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
            raise ValueError(f"cannot initialize text index at {str(path)!r}: {error}") from error
        self._text_index = index
        self._text_index_metadata.clear()
        self._text_index_metadata.update(
            {
                "enabled": True,
                "path": str(path),
                "entries": int(stats.count),
                "entities": int(stats.entities),
                "archives": list(stats.archives),
                "axes": list(stats.axes),
                "backend": "sqlite",
            }
        )

    async def _close_text_index(self) -> None:
        index = self._text_index
        self._text_index = None
        if index is not None:
            close = getattr(index, "close", None)
            if callable(close):
                close()

    async def _bootstrap(
        self,
        ledger_root: Path,
        model_root: Path,
        worker: RuntimeWorker,
    ) -> tuple[AgentRuntime, SessionLeaseManager, ArchiveEngine, AgentStore]:
        leases = SessionLeaseManager()
        lease_backend = RuntimeLeaseBackend(leases, worker)
        raw_session_storage = StorageResolver().make_json_storage(ledger_root)
        session_storage = TextIndexSyncStorage(
            raw_session_storage,
            text_index=lambda: self._text_index,
            metadata=self._text_index_metadata,
            vector_index=lambda: self._vector_index,
            vector_metadata=self._vector_index_metadata,
            run_on_loop=worker.run,
        )
        archive_registry = ArchiveTypeRegistry(builtins=[manifest()])
        available_archive_types = {
            item.canonical_type: item.version for item in archive_registry.available
        }
        self._available_archive_types = dict(available_archive_types)
        axis_storage = StorageAdapter(session_storage)
        archive_engine_base = ArchiveEngine(archive_registry, axis_storage)
        archive_catalog = ArchiveCatalog(archive_engine_base)
        catalog_engine = archive_catalog.engine
        session_engine = _SessionArchiveEngine(
            catalog_engine.registry,
            catalog_engine.storage,
            clock=catalog_engine.clock,
            archive_id=self._archive_id,
        )
        await session_engine.sync_manifests()
        await _migrate_catalog_non_card_entities(
            session_storage,
            session_engine=session_engine,
            catalog_engine=catalog_engine,
        )
        self._archive_catalog = archive_catalog
        self._archive_storage = session_storage
        self._session_engine = session_engine
        self._catalog_engine = catalog_engine
        await self._init_vector_index(session_storage)
        await self._init_text_index(session_storage)
        archive_engine = session_engine
        runtime_blob_store = self._blob_store if self._runtime_blob_store_available() else None
        active_spill_sink = (
            self._spill_sink
            if runtime_blob_store is not None and self._max_result_tokens is not None
            else None
        )
        plugin_mode_without_invoker = (
            self._responder is None
            or self._model_provider is not None
            or self._model_registry is not None
            or runtime_blob_store is not None
            or self._tool_dispatcher is not None
            or self._description_generator is not None
            or self._shell_sandbox_backend is not None
            or bool(self._mcp_adapters)
            or self._lsp_tool is not None
            or self._browser_tool is not None
            or self._desktop_backend is not None
            or self._tool_audit_sink is not None
        )
        pass_available_archive_types = (
            plugin_mode_without_invoker
            or self._web_fetch_tool is not None
            or self._image_backend is not None
            or self._shell_job_manager is not None
        )
        shell_config_kwargs: dict[str, Any] = {}
        if self._shell_sandbox_backend is not None:
            shell_config_kwargs = {
                "shell_sandbox_mode": self._shell_mode,
                "shell_allow_danger_full_access": self._shell_allow_danger_full_access,
                "shell_rlimits": self._shell_rlimits,
            }
        lsp_kwargs: dict[str, Any] = {}
        if self._lsp_tool is not None:
            if self._lsp_source == "lsp_server":
                lsp_kwargs["lsp_server"] = self._lsp_tool
            else:
                lsp_kwargs["lsp_config"] = self._lsp_tool
        agent = await build_runtime(
            ledger_root,
            model_root,
            lease_backend=lease_backend,
            archive_engine=archive_engine,
            responder=self._responder,
            model_provider=self._model_provider,
            model_registry=self._model_registry,
            blob_store=runtime_blob_store,
            image_backend=self._image_backend,
            max_agent_depth=self._max_agent_depth,
            max_result_tokens=self._max_result_tokens,
            spill_sink=active_spill_sink,
            shell_sandbox=self._shell_sandbox_backend,
            shell_root=self._shell_root,
            job_manager=self._shell_job_manager,
            mcp_adapters=self._mcp_adapters,
            browser_tool=self._browser_tool,
            desktop_backend=self._desktop_backend,
            web_fetch_tool=self._web_fetch_tool,
            web_fetch_allowed_hosts=(
                self._web_fetch_config.allowed_hosts if self._web_fetch_config.enabled else None
            ),
            web_fetch_blocked_hosts=(
                self._web_fetch_config.blocked_hosts if self._web_fetch_config.enabled else None
            ),
            description_generator=self._description_generator,
            dyn_generator=self._dyn_generator,
            dyn_generator_timeout_s=self._dyn_summary_config.timeout_s,
            tool_dispatcher=self._tool_dispatcher,
            audit_sink=self._tool_audit_sink,
            participant_invoker=(
                self._participant_invoker if plugin_mode_without_invoker else None
            ),
            participant_invoke_requires_approval=False,
            discover_plugins=self._responder is None,
            available_archive_types=(
                dict(available_archive_types) if pass_available_archive_types else None
            ),
            **shell_config_kwargs,
            **lsp_kwargs,
        )
        if agent.tool_loop is not None:
            # ToolLoop accepts input_source/pending_inputs on run/stream; the
            # runtime attaches the durable inbox provider for all active runs.
            agent.tool_loop._input_source = self._inbox_input_source
        self._tool_plugins_metadata = _tool_plugins_payload(
            agent,
            available_archive_types,
        )
        if not await agent.list_roles():
            await agent.put_role(
                RoleSpec(
                    id="role-assistant",
                    model="echo",
                    persona="Hellen assistant",
                )
            )
        if not await agent.list_sessions():
            await agent.create_session("role-assistant", cwd=str(Path.home()))
        agent_store = AgentStore(archive_engine)
        await agent_store.ensure_schema()
        self._participant_invoker.attach(agent)
        await self._participant_invoker.start()
        return agent, leases, archive_engine, agent_store

    async def _load_dyn_history(self, session_id: SessionId) -> tuple[Turn, ...]:
        agent = self._agent
        if agent is None:
            return ()
        return await agent.history(session_id)

    async def _load_dyn_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
    ) -> tuple[Step, ...]:
        agent = self._agent
        if agent is None:
            return ()
        return await agent.steps(session_id, turn_id=turn_id)

    async def _check_shell_sandbox_ready(self) -> None:
        backend = self._shell_sandbox_backend
        if backend is None:
            return
        name = self._shell_sandbox_name or "shell"
        try:
            probe = getattr(backend, "probe", None)
            if callable(probe):
                raw = probe()
                if inspect.isawaitable(raw):
                    raw = await raw
                ready = bool(raw)
            else:
                available = getattr(backend, "available", None)
                if callable(available):
                    raw = available()
                    if inspect.isawaitable(raw):
                        raw = await raw
                    ready = bool(raw)
                else:
                    ready = callable(getattr(backend, "run", None)) or callable(
                        getattr(backend, "execute", None)
                    )
        except ShellConfigError:
            raise
        except Exception as error:
            raise ShellConfigError(
                f"shell sandbox {name!r} unavailable (sandbox_unavailable): {error}"
            ) from error
        if not ready:
            detail = getattr(backend, "last_probe_error", None) or "readiness probe failed"
            raise ShellConfigError(
                f"shell sandbox {name!r} unavailable (sandbox_unavailable): {detail}"
            )

    async def start(self) -> RuntimeInfo:
        await self._check_shell_sandbox_ready()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ledger_root = self.data_dir / "ledger"
        model_root = self.data_dir / "model"
        ledger_root.mkdir(parents=True, exist_ok=True)
        model_root.mkdir(parents=True, exist_ok=True)

        self._worker = RuntimeWorker()
        self._worker.start()
        try:
            (
                self._agent,
                self._leases,
                self._archive_engine,
                agent_store,
            ) = await self._worker.run(self._bootstrap(ledger_root, model_root, self._worker))
            assert self._leases is not None
            assert self._archive_engine is not None
            assert self._agent is not None
            self._models = _models_payload(self._agent)
            self._tools = _tools_payload(self._agent)
            if self._browser_tool is not None:
                self._browser_metadata["tools"] = [
                    str(item.get("name"))
                    for item in self._tools
                    if str(item.get("name", "")).startswith("browser.")
                ]
            if self._desktop_backend is not None:
                self._desktop_metadata["tools"] = [
                    str(item.get("name"))
                    for item in self._tools
                    if str(item.get("name", "")).startswith("desktop.")
                ]
            if self._mcp_adapters:
                self._mcp_metadata["tools"] = [
                    str(item.get("name"))
                    for item in self._tools
                    if str(item.get("name", "")).startswith("mcp.")
                ]
            if self._lsp_tool is not None:
                self._lsp_metadata["tools"] = [
                    str(item.get("name"))
                    for item in self._tools
                    if str(item.get("name", "")).startswith("lsp.")
                ]
            if self._shell_job_manager is not None:
                shell_tool_names = [
                    str(item.get("name"))
                    for item in self._tools
                    if str(item.get("name", "")).startswith("shell.")
                ]
                self._shell_tools_metadata = tuple(shell_tool_names)
                self._shell_jobs_metadata["tools"] = [
                    name for name in shell_tool_names if name.startswith("shell.job_")
                ]
            self._api = RuntimeApi(
                self._leases,
                token=self.token,
                instance_id=self.instance_id,
                capabilities=self.capabilities,
                agent_runtime=self._agent,
                agent_store=agent_store,
                models=self._models,
                tools=self._tools,
                tool_plugins=self._tool_plugins_metadata,
                available_archive_types=self._available_archive_types,
                token_registry=self._token_registry,
                model_settings_store=self._model_settings_store,
                model_config=self._model_config,
                model_provider_id=self._model_provider_id,
                max_agent_depth=self._max_agent_depth,
                max_invocation_hops=self._max_invocation_hops,
                max_result_tokens=self._max_result_tokens,
                shell_sandbox=self._shell_sandbox_name,
                shell_root=str(self._shell_root) if self._shell_root is not None else None,
                shell_jobs=self._shell_jobs_metadata,
                shell_tools=self._shell_tools_metadata,
                shell_mode=self._shell_mode.value,
                shell_allow_danger_full_access=self._shell_allow_danger_full_access,
                shell_rlimits=self._shell_rlimits_metadata,
                shell_jobs_api=shell_jobs_api_metadata(
                    enabled=self._shell_job_manager is not None,
                ),
                job_manager=self._shell_job_manager,
                browser=self._browser_metadata,
                desktop=self._desktop_metadata,
                web_fetch=self._web_fetch_metadata,
                spill=self._spill_metadata,
                mcp=self._mcp_metadata,
                lsp=self._lsp_metadata,
                tool_audit=self._tool_audit_metadata,
                inbox_store=self._inbox_store,
                inbox_source=self._inbox_input_source,
                inbox_tracker=self._inbox_tracker,
                participant_invoker=self._participant_invoker,
                description_generator=self._description_metadata,
                dyn_generator=self._dyn_summary_metadata,
                blob_store=self._blob_store,
                blob_max_bytes=self._blob_max_bytes,
                archive_engine=self._archive_engine,
                archive_catalog=self._archive_catalog,
                archive_storage=self._archive_storage,
                vector_index=self._vector_index,
                vector_index_metadata=self._vector_index_metadata,
                text_index=self._text_index,
                text_index_metadata=self._text_index_metadata,
                embedding_registry=self._embedding_registry,
                embedding_metadata=self._embedding_metadata,
                archives=self._archives_metadata,
                events=self._events,
                sse_heartbeat_s=self._sse_heartbeat_s,
                chat_stream_timeout_s=self._chat_stream_timeout_s,
            )
            api_port = await self._worker.run(self._api.start(self.host))
        except Exception:
            if self._vector_index is not None:
                with contextlib.suppress(Exception):
                    self._worker.submit(self._close_vector_index()).result(timeout=5)
                if self._vector_index is not None:
                    close = getattr(self._vector_index, "close", None)
                    if callable(close):
                        with contextlib.suppress(Exception):
                            close()
                    self._vector_index = None
            if self._text_index is not None:
                with contextlib.suppress(Exception):
                    self._worker.submit(self._close_text_index()).result(timeout=5)
                if self._text_index is not None:
                    close = getattr(self._text_index, "close", None)
                    if callable(close):
                        with contextlib.suppress(Exception):
                            close()
                    self._text_index = None
            self._worker.stop()
            self._worker = None
            self._leases = None
            self._api = None
            self._archive_engine = None
            self._archive_storage = None
            self._session_engine = None
            self._catalog_engine = None
            self._archive_catalog = None
            raise
        api_url = f"http://{self.host}:{api_port}"

        ui_app = build_app(
            runtime_url=api_url,
            agent_token=self.token,
        )
        ui_server = serve_ui(ui_app, host=self.host, port=0)
        ui_port = int(ui_server.server_address[1])
        thread = threading.Thread(target=ui_server.serve_forever, daemon=True)
        thread.start()
        self._servers.append(ui_server)
        self._threads.append(thread)

        raw_browser_domains = self._browser_metadata.get("allowed_domains", [])
        browser_domains_meta = raw_browser_domains if isinstance(raw_browser_domains, list) else []
        raw_mcp_servers = self._mcp_metadata.get("servers", [])
        mcp_servers_meta = (
            [dict(item) for item in raw_mcp_servers if isinstance(item, Mapping)]
            if isinstance(raw_mcp_servers, list)
            else []
        )
        raw_lsp_server = self._lsp_metadata.get("server")
        lsp_server_meta = dict(raw_lsp_server) if isinstance(raw_lsp_server, Mapping) else None
        self.info = RuntimeInfo(
            url=f"http://{self.host}:{ui_port}/",
            token=self.token,
            data_dir=self.data_dir,
            api_url=api_url,
            instance_id=self.instance_id,
            api_version=self.api_version,
            capabilities=self.capabilities,
            models=self._models,
            tools=self._tools,
            tool_plugins=dict(self._tool_plugins_metadata),
            available_archive_types=dict(self._available_archive_types),
            max_agent_depth=self._max_agent_depth,
            max_invocation_hops=self._max_invocation_hops,
            description_generator=self._description_metadata,
            dyn_generator=dict(self._dyn_summary_metadata),
            dyn_summary_generator=dict(self._dyn_summary_metadata),
            dyn_summary=dict(self._dyn_summary_metadata),
            agents_wait=wait_metadata(),
            agents={"wait": wait_metadata()},
            blobs={
                "enabled": True,
                "max_blob_bytes": self._blob_max_bytes,
                "stats": True,
                "gc": True,
                "gc_default_dry_run": True,
                "gc_requires_scope": "blobs.write",
                "gc_admin_scope": "blobs.admin",
            },
            max_result_tokens=self._max_result_tokens,
            shell_sandbox=self._shell_sandbox_name,
            shell_root=str(self._shell_root) if self._shell_root is not None else None,
            shell_mode=self._shell_mode.value,
            shell_sandbox_mode=self._shell_mode.value,
            shell_allow_danger_full_access=self._shell_allow_danger_full_access,
            shell_rlimits=dict(self._shell_rlimits_metadata),
            shell_jobs=dict(self._shell_jobs_metadata),
            shell_tools=self._shell_tools_metadata,
            shell_jobs_api=shell_jobs_api_metadata(
                enabled=self._shell_job_manager is not None,
            ),
            shell={
                "enabled": self._shell_sandbox_name is not None,
                "sandbox": self._shell_sandbox_name,
                "root": (str(self._shell_root) if self._shell_root is not None else None),
                "mode": self._shell_mode.value,
                "allow_danger_full_access": self._shell_allow_danger_full_access,
                "rlimits": dict(self._shell_rlimits_metadata),
                "jobs": dict(self._shell_jobs_metadata),
                "tools": list(self._shell_tools_metadata),
            },
            browser=dict(self._browser_metadata),
            desktop=dict(self._desktop_metadata),
            desktop_enabled=bool(self._desktop_metadata.get("enabled", False)),
            desktop_backend=(
                str(self._desktop_metadata.get("backend"))
                if self._desktop_metadata.get("backend") is not None
                else None
            ),
            web_fetch=dict(self._web_fetch_metadata),
            web_fetch_enabled=self._web_fetch_tool is not None,
            web_fetch_allowed_hosts=self._web_fetch_config.allowed_hosts,
            web_fetch_blocked_hosts=self._web_fetch_config.blocked_hosts,
            spill=dict(self._spill_metadata),
            spill_enabled=self._spill_sink is not None,
            mcp=dict(self._mcp_metadata),
            browser_enabled=bool(self._browser_metadata.get("enabled", False)),
            browser_allowed_domains=tuple(str(item) for item in browser_domains_meta),
            browser_allow_private=bool(self._browser_metadata.get("allow_private", False)),
            mcp_enabled=bool(self._mcp_metadata.get("enabled", False)),
            mcp_servers=tuple(mcp_servers_meta),
            lsp=dict(self._lsp_metadata),
            lsp_enabled=bool(self._lsp_metadata.get("enabled", False)),
            lsp_server=lsp_server_meta,
            archives=dict(self._archives_metadata),
            archive_catalog=dict(self._archives_metadata),
            vector_index=self._vector_index_metadata,
            text_index=dict(self._text_index_metadata),
            embedding=dict(self._embedding_metadata),
            tool_audit=dict(self._tool_audit_metadata),
            audit=dict(self._tool_audit_metadata),
            tool_audit_log=(
                str(self._tool_audit_log_path) if self._tool_audit_log_path is not None else None
            ),
            tool_audit_enabled=self._tool_audit_sink is not None,
        )
        return self.info

    async def _call_on_loop(self, coro: Coroutine[Any, Any, T]) -> T:
        worker = self._worker
        if worker is None or self._leases is None:
            coro.close()
            raise RuntimeError("runtime is not running")
        return await worker.run(coro)

    async def acquire_session_lease(
        self,
        session_id: str,
        owner_id: str,
        *,
        owner: str = "runtime",
        ttl_seconds: float | None = None,
        participant_id: str | None = None,
    ) -> SessionLease:
        async def call() -> SessionLease:
            assert self._leases is not None
            return await self._leases.acquire(
                session_id,
                owner_id,
                owner=owner,
                ttl_seconds=ttl_seconds,
                participant_id=participant_id,
            )

        return await self._call_on_loop(call())

    async def heartbeat_session_lease(
        self,
        session_id: str,
        lease_id: str,
        *,
        ttl_seconds: float | None = None,
        participant_id: str | None = None,
    ) -> SessionLease:
        async def call() -> SessionLease:
            assert self._leases is not None
            return await self._leases.heartbeat(
                session_id,
                lease_id,
                ttl_seconds=ttl_seconds,
                participant_id=participant_id,
            )

        return await self._call_on_loop(call())

    async def release_session_lease(
        self,
        session_id: str,
        lease_id: str,
        *,
        require_active: bool = True,
        participant_id: str | None = None,
    ) -> bool:
        async def call() -> bool:
            assert self._leases is not None
            return await self._leases.release(
                session_id,
                lease_id,
                require_active=require_active,
                participant_id=participant_id,
            )

        return await self._call_on_loop(call())

    async def session_lease(
        self,
        session_id: str,
        *,
        participant_id: str | None = None,
    ) -> SessionLease | None:
        async def call() -> SessionLease | None:
            assert self._leases is not None
            return await self._leases.status(session_id, participant_id)

        return await self._call_on_loop(call())

    @property
    def max_agent_depth(self) -> int | None:
        return self._max_agent_depth

    @property
    def max_invocation_hops(self) -> int:
        return self._max_invocation_hops

    @property
    def description_generator(self) -> ToolDescriptionGenerator | None:
        return self._description_generator

    @property
    def dyn_generator(
        self,
    ) -> DynSummaryGenerator | Callable[..., Any] | None:
        return self._dyn_generator

    @property
    def dyn_summary_generator(
        self,
    ) -> DynSummaryGenerator | Callable[..., Any] | None:
        return self._dyn_generator

    @property
    def dyn_summary_config(self) -> DynSummaryConfig:
        return self._dyn_summary_config

    @property
    def max_result_tokens(self) -> int | None:
        return self._max_result_tokens

    @property
    def spill_sink(self) -> RuntimeSpillSink | None:
        return self._spill_sink

    @property
    def shell_sandbox(self) -> str | None:
        return self._shell_sandbox_name

    @property
    def shell_root(self) -> Path | None:
        return self._shell_root

    @property
    def shell_mode(self) -> str:
        return self._shell_mode.value

    @property
    def shell_sandbox_mode(self) -> str:
        return self._shell_mode.value

    @property
    def shell_allow_danger_full_access(self) -> bool:
        return self._shell_allow_danger_full_access

    @property
    def shell_rlimits(self) -> SandboxRlimits:
        return self._shell_rlimits

    @property
    def shell_job_manager(self) -> JobManager | None:
        return self._shell_job_manager

    @property
    def job_manager(self) -> JobManager | None:
        return self._shell_job_manager

    @property
    def browser_tool(self) -> BrowserTool | None:
        return self._browser_tool

    @property
    def desktop_backend(self) -> DesktopBackend | None:
        return self._desktop_backend

    @property
    def archive_catalog(self) -> ArchiveCatalog | None:
        return self._archive_catalog

    @property
    def archive_id(self) -> str:
        return self._archive_id

    @property
    def vector_index(self) -> IVectorIndex | None:
        return self._vector_index

    @property
    def vector_index_path(self) -> Path | None:
        return self._vector_index_path

    @property
    def hnsw_index_path(self) -> Path | None:
        return self._hnsw_index_path

    @property
    def vector_index_backend(self) -> str | None:
        return self._vector_index_backend

    @property
    def hnsw_tuning(self) -> dict[str, int]:
        return dict(self._hnsw_tuning)

    @property
    def vector_index_metadata(self) -> dict[str, object]:
        return dict(self._vector_index_metadata)

    @property
    def text_index(self) -> ITextSearchIndex | None:
        return self._text_index

    @property
    def text_index_path(self) -> Path | None:
        return self._text_index_path

    @property
    def text_index_metadata(self) -> dict[str, object]:
        return dict(self._text_index_metadata)

    @property
    def embedding_registry(self) -> EmbeddingProviderRegistry:
        return self._embedding_registry

    @property
    def embedding_config(self) -> EmbeddingConfig:
        return self._embedding_config

    @property
    def local_embedding_config(self) -> LocalEmbeddingProviderConfig:
        return self._local_embedding_config

    @property
    def onnx_embedding_config(self) -> OnnxEmbeddingProviderConfig:
        return self._onnx_embedding_config

    @property
    def embedding_metadata(self) -> dict[str, object]:
        return dict(self._embedding_metadata)

    @property
    def archive_storage(self) -> IStorageEngine | None:
        return self._archive_storage

    @property
    def available_archive_types(self) -> dict[str, str]:
        return dict(self._available_archive_types)

    @property
    def tool_plugins_metadata(self) -> dict[str, object]:
        return dict(self._tool_plugins_metadata)

    @property
    def archive_engine(self) -> ArchiveEngine | None:
        return self._session_engine

    @property
    def session_engine(self) -> ArchiveEngine | None:
        return self._session_engine

    @property
    def catalog_engine(self) -> ArchiveEngine | None:
        return self._catalog_engine

    @property
    def web_fetch_tool(self) -> WebFetchTool | None:
        return self._web_fetch_tool

    @property
    def web_fetch_config(self) -> WebFetchConfig:
        return self._web_fetch_config

    @property
    def mcp_adapters(self) -> tuple[McpToolAdapter, ...]:
        return self._mcp_adapters

    @property
    def lsp_tool(self) -> LspQueryTool | None:
        return self._lsp_tool

    @property
    def lsp_config(self) -> LspServerConfig | None:
        return self._lsp_config

    async def append_user_input(
        self,
        session_id: str | SessionId,
        turn_id: str | TurnId,
        step: UserInputStep,
        *,
        exchange_id: str | None = None,
    ) -> UserInputStep:
        async def call() -> UserInputStep:
            assert self._agent is not None
            return await self._agent.append_user_input(
                SessionId(str(session_id)),
                TurnId(str(turn_id)),
                step,
                exchange_id=exchange_id,
            )

        return await self._call_on_loop(call())

    async def user_inputs(
        self,
        session_id: str | SessionId,
        *,
        turn_id: str | TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        async def call() -> tuple[UserInputStep, ...]:
            assert self._agent is not None
            return await self._agent.user_inputs(
                SessionId(str(session_id)),
                turn_id=TurnId(str(turn_id)) if turn_id is not None else None,
            )

        return await self._call_on_loop(call())

    @property
    def inbox_store(self) -> InboxStore:
        return self._inbox_store

    @property
    def invocation_store(self) -> InvocationStore:
        return self._invocation_store

    @property
    def participant_invoker(self) -> ParticipantInvocationService:
        return self._participant_invoker

    @property
    def tool_audit_sink(self) -> ToolAuditSink | None:
        return self._tool_audit_sink

    @property
    def audit_sink(self) -> ToolAuditSink | None:
        return self._tool_audit_sink

    @property
    def tool_audit_log(self) -> Path | None:
        return self._tool_audit_log_path

    @property
    def blob_store(self) -> IBlobStore:
        return self._blob_store

    @property
    def events(self) -> RuntimeEventBus:
        return self._events

    async def publish_event(self, event_type: str, data: dict[str, object]) -> object:
        return await self._call_on_loop(self._events.publish(event_type, data))

    def stop(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        for thread in self._threads:
            thread.join(timeout=2)
        self._servers.clear()
        self._threads.clear()
        if self._worker is not None:
            with contextlib.suppress(Exception):
                self._worker.submit(self._participant_invoker.stop()).result(timeout=5)
        if self._worker is not None and self._api is not None:
            self._worker.submit(self._api.stop()).result(timeout=5)
        if self._worker is not None and self._lsp_tool is not None:
            with contextlib.suppress(Exception):
                self._worker.submit(self._lsp_tool.close()).result(timeout=5)
        if self._worker is not None and self._shell_job_manager is not None:
            with contextlib.suppress(Exception):
                self._worker.submit(self._shell_job_manager.close()).result(timeout=5)
        if self._worker is not None and self._agent is not None:
            registry = self._agent.tool_registry
            if registry is not None:
                with contextlib.suppress(Exception):
                    self._worker.submit(registry.aclose()).result(timeout=5)
        if self._vector_index is not None:
            if self._worker is not None:
                with contextlib.suppress(Exception):
                    self._worker.submit(self._close_vector_index()).result(timeout=5)
            if self._vector_index is not None:
                close = getattr(self._vector_index, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
                self._vector_index = None
        if self._text_index is not None:
            if self._worker is not None:
                with contextlib.suppress(Exception):
                    self._worker.submit(self._close_text_index()).result(timeout=5)
            if self._text_index is not None:
                close = getattr(self._text_index, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
                self._text_index = None
        self._api = None
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self._participant_invoker.detach()
        self._leases = None
        self._archive_engine = None
        self._archive_storage = None
        self._session_engine = None
        self._catalog_engine = None
        self._archive_catalog = None
        self._agent = None


def _safe_tool_plugin_reason(reason: object) -> str:
    text = " ".join(str(reason).split())
    if text == "invalid manifest" or text.startswith("invalid manifest:"):
        return "invalid manifest"
    for prefix in ("import failed", "factory failed"):
        if text == prefix:
            return prefix
        if text.startswith(f"{prefix}:"):
            detail = text[len(prefix) + 1 :].strip()
            match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", detail)
            return f"{prefix}: {match.group(1)}" if match else prefix
    return text[:240]


def _tool_plugins_payload(
    agent: AgentRuntime,
    available_archive_types: Mapping[str, str],
) -> dict[str, object]:
    registry = agent.tool_registry
    if registry is None and agent.tool_loop is not None:
        registry = agent.tool_loop.dispatcher.registry
    available_types = {str(key): str(value) for key, value in available_archive_types.items()}
    if registry is None:
        return {
            "available": [],
            "rejected": [],
            "available_names": [],
            "rejected_names": [],
            "available_archive_types": available_types,
            "counts": {"available": 0, "rejected": 0},
        }
    tools_by_plugin: dict[str, list[str]] = {}
    for registration in registry.available:
        tools_by_plugin.setdefault(str(registration.plugin_name), []).append(
            str(registration.spec.name)
        )
    available = [
        {"name": name, "tools": sorted(tool_names)}
        for name, tool_names in sorted(tools_by_plugin.items())
    ]
    rejected = [
        {
            "name": str(item.name),
            "reason": _safe_tool_plugin_reason(item.reason),
        }
        for item in registry.rejected
    ]
    return {
        "available": available,
        "rejected": rejected,
        "available_names": [item["name"] for item in available],
        "rejected_names": [item["name"] for item in rejected],
        "available_archive_types": available_types,
        "counts": {"available": len(available), "rejected": len(rejected)},
    }


def _models_payload(agent: AgentRuntime) -> tuple[dict[str, object], ...]:
    registry = agent.model_registry
    if registry is None:
        return ()
    return tuple(
        {
            "key": manifest.key,
            "provider_id": manifest.provider_id,
            "model": manifest.model,
            "capabilities": list(manifest.capabilities),
            "context_window": manifest.context_window,
            "max_output": manifest.max_output,
            "tools": manifest.tools,
            "vision": manifest.vision,
            "usage": manifest.usage,
            "tokenizer": manifest.tokenizer,
            "version": manifest.version,
            "description": manifest.description,
        }
        for manifest in registry.models
    )


def _tools_payload(agent: AgentRuntime) -> tuple[dict[str, object], ...]:
    registry = agent.tool_registry
    if registry is None:
        return ()
    return tuple(
        {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.input_schema,
            "risk": spec.risk.value,
            "requires_approval": spec.requires_approval,
            "scopes": list(spec.scopes),
            "timeout_s": spec.timeout_s,
            "idempotent": spec.idempotent,
        }
        for spec in registry.tools
    )


__all__ = [
    "BrowserConfigError",
    "DynSummaryConfig",
    "DynSummaryConfigError",
    "RuntimeSpillSink",
    "WebFetchConfig",
    "WebFetchConfigError",
    "JsonlToolAuditSink",
    "LspConfigError",
    "LspQueryTool",
    "LspServerConfig",
    "McpConfigError",
    "McpOAuthConfig",
    "McpServerConfig",
    "ModelDynSummaryGenerator",
    "Runtime",
    "RuntimeDynSummaryGenerator",
    "RuntimeInfo",
    "ShellConfigError",
]
