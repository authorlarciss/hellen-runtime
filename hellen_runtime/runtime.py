"""Композиция agent + Agora + UI в один локальный sidecar."""

from __future__ import annotations

import inspect
import os
import secrets
import threading
import uuid
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar

from hellen_agora.beta.public.archive_engine import ArchiveEngine
from hellen_agora.beta.public.archive_registry import ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.alpha.public.roles import RoleSpec
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import ImageBackend, IModelProvider
from hellen_harness.psi.contracts.beta import (
    DEFAULT_MAX_RESULT_TOKENS,
    AgentStore,
    BwrapSandbox,
    ModelRegistry,
    SandboxBackend,
    ToolDescriptionGenerator,
    ToolDispatcher,
    ToolRegistry,
)
from hellen_harness.psi.contracts.delta import IResponder
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.delta.public.blob_store import FileBlobStore
from hellen_storage.psi.contracts.alpha import IBlobStore
from hellen_storage.psi.contracts.delta import StorageResolver
from hellen_ui.gamma.public.app import build_app
from hellen_ui.gamma.public.server import serve as serve_ui

from hellen_runtime.api import API_VERSION, RuntimeApi
from hellen_runtime.blobs import MAX_BLOB_BYTES
from hellen_runtime.description_config import (
    DescriptionConfig,
    fallback_description_registry,
)
from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.harness_lease import RuntimeLeaseBackend
from hellen_runtime.image_config import ImageConfig
from hellen_runtime.lease import SessionLease, SessionLeaseManager
from hellen_runtime.model_config import ModelConfig
from hellen_runtime.model_settings import ModelSettingsStore
from hellen_runtime.tokens import ClientToken, RuntimeTokenRegistry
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


def _resolve_max_result_tokens(value: object) -> int | None:
    if value is not _UNSET:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_result_tokens must be a positive integer or None")
        return value
    raw = os.environ.get("HELLEN_TOOL_MAX_RESULT_TOKENS")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_RESULT_TOKENS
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


class ShellConfigError(ValueError):
    """Invalid or unavailable opt-in shell sandbox configuration."""


def _resolve_shell_sandbox(
    value: object,
    *,
    env: Mapping[str, str],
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
        return BwrapSandbox(), "bwrap"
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
    description_generator: dict[str, object] = field(default_factory=dict)
    max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS
    shell_sandbox: str | None = None
    shell_root: str | None = None


class Runtime:
    """Один процесс: агент, Агора и UI на свободных loopback-портах."""

    def __init__(
        self,
        data_dir: Path,
        host: str = "127.0.0.1",
        *,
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
        max_result_tokens: int | None | _Unset = _UNSET,
        shell_sandbox: str | SandboxBackend | None | _Unset = _UNSET,
        shell_root: Path | str | None = None,
        description_model: str | None = None,
        description_max_chars: int | None = None,
        description_timeout: float | None = None,
        description_generator: ToolDescriptionGenerator | None = None,
        tool_dispatcher: ToolDispatcher | ToolRegistry | None = None,
        token_registry: RuntimeTokenRegistry | None = None,
        client_tokens: Mapping[str, ClientToken] | None = None,
        sse_heartbeat_s: float = 15.0,
        chat_stream_timeout_s: float = 60.0,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.host = host
        self._responder = responder
        self._tool_dispatcher = tool_dispatcher
        self._max_agent_depth = _resolve_max_agent_depth(max_agent_depth)
        self._max_result_tokens = _resolve_max_result_tokens(max_result_tokens)
        self._shell_sandbox_backend, self._shell_sandbox_name = _resolve_shell_sandbox(
            shell_sandbox,
            env=os.environ,
        )
        self._shell_root = _resolve_shell_root(shell_root, env=os.environ)
        self._blob_max_bytes = blob_max_bytes if blob_max_bytes is not None else MAX_BLOB_BYTES
        if self._blob_max_bytes < 1:
            raise ValueError("blob_max_bytes must be positive")
        self._blob_store: IBlobStore = (
            blob_store
            if blob_store is not None
            else FileBlobStore(self.data_dir, max_blob_size=self._blob_max_bytes)
        )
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
        self._sse_heartbeat_s = sse_heartbeat_s
        self._chat_stream_timeout_s = chat_stream_timeout_s
        self._models: tuple[dict[str, object], ...] = ()
        self._tools: tuple[dict[str, object], ...] = ()
        self._events = RuntimeEventBus()
        if token_registry is not None and client_tokens is not None:
            raise ValueError("pass token_registry or client_tokens, not both")
        self.token = (
            token_registry.master_token if token_registry is not None else secrets.token_urlsafe(32)
        )
        self._token_registry = token_registry or RuntimeTokenRegistry(
            self.token,
            clients=client_tokens,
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
            "approvals",
            "models",
            "model.settings",
            "profiles",
            "description.generator",
            "tools",
            "blobs",
            "archive",
            "archive.entities",
        ]
        if self._shell_sandbox_backend is not None:
            capabilities.append("shell.exec")
        self.capabilities: tuple[str, ...] = tuple(capabilities)
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self._agent: AgentRuntime | None = None
        self._worker: RuntimeWorker | None = None
        self._leases: SessionLeaseManager | None = None
        self._api: RuntimeApi | None = None
        self._archive_engine: ArchiveEngine | None = None
        self.info: RuntimeInfo | None = None

    async def _bootstrap(
        self,
        ledger_root: Path,
        model_root: Path,
        worker: RuntimeWorker,
    ) -> tuple[AgentRuntime, SessionLeaseManager, ArchiveEngine, AgentStore]:
        leases = SessionLeaseManager()
        lease_backend = RuntimeLeaseBackend(leases, worker)
        session_storage = StorageResolver().make_json_storage(ledger_root)
        archive_registry = ArchiveTypeRegistry(builtins=[manifest()])
        archive_engine = ArchiveEngine(archive_registry, StorageAdapter(session_storage))
        runtime_blob_store = (
            self._blob_store
            if (
                self._responder is None
                or self._image_backend is not None
                or self._model_provider is not None
                or self._description_generator is not None
                or self._tool_dispatcher is not None
            )
            else None
        )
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
            shell_sandbox=self._shell_sandbox_backend,
            shell_root=self._shell_root,
            description_generator=self._description_generator,
            tool_dispatcher=self._tool_dispatcher,
            discover_plugins=self._responder is None,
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
        return agent, leases, archive_engine, agent_store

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
            self._api = RuntimeApi(
                self._leases,
                token=self.token,
                instance_id=self.instance_id,
                capabilities=self.capabilities,
                agent_runtime=self._agent,
                agent_store=agent_store,
                models=self._models,
                tools=self._tools,
                token_registry=self._token_registry,
                model_settings_store=self._model_settings_store,
                model_config=self._model_config,
                model_provider_id=self._model_provider_id,
                max_agent_depth=self._max_agent_depth,
                max_result_tokens=self._max_result_tokens,
                shell_sandbox=self._shell_sandbox_name,
                shell_root=str(self._shell_root) if self._shell_root is not None else None,
                description_generator=self._description_metadata,
                blob_store=self._blob_store,
                blob_max_bytes=self._blob_max_bytes,
                archive_engine=self._archive_engine,
                events=self._events,
                sse_heartbeat_s=self._sse_heartbeat_s,
                chat_stream_timeout_s=self._chat_stream_timeout_s,
            )
            api_port = await self._worker.run(self._api.start(self.host))
        except Exception:
            self._worker.stop()
            self._worker = None
            self._leases = None
            self._api = None
            self._archive_engine = None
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
            max_agent_depth=self._max_agent_depth,
            description_generator=self._description_metadata,
            max_result_tokens=self._max_result_tokens,
            shell_sandbox=self._shell_sandbox_name,
            shell_root=str(self._shell_root) if self._shell_root is not None else None,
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
    ) -> SessionLease:
        async def call() -> SessionLease:
            assert self._leases is not None
            return await self._leases.acquire(
                session_id,
                owner_id,
                owner=owner,
                ttl_seconds=ttl_seconds,
            )

        return await self._call_on_loop(call())

    async def heartbeat_session_lease(
        self,
        session_id: str,
        lease_id: str,
        *,
        ttl_seconds: float | None = None,
    ) -> SessionLease:
        async def call() -> SessionLease:
            assert self._leases is not None
            return await self._leases.heartbeat(
                session_id,
                lease_id,
                ttl_seconds=ttl_seconds,
            )

        return await self._call_on_loop(call())

    async def release_session_lease(
        self,
        session_id: str,
        lease_id: str,
        *,
        require_active: bool = True,
    ) -> bool:
        async def call() -> bool:
            assert self._leases is not None
            return await self._leases.release(
                session_id,
                lease_id,
                require_active=require_active,
            )

        return await self._call_on_loop(call())

    async def session_lease(self, session_id: str) -> SessionLease | None:
        async def call() -> SessionLease | None:
            assert self._leases is not None
            return await self._leases.status(session_id)

        return await self._call_on_loop(call())

    @property
    def max_agent_depth(self) -> int | None:
        return self._max_agent_depth

    @property
    def description_generator(self) -> ToolDescriptionGenerator | None:
        return self._description_generator

    @property
    def max_result_tokens(self) -> int | None:
        return self._max_result_tokens

    @property
    def shell_sandbox(self) -> str | None:
        return self._shell_sandbox_name

    @property
    def shell_root(self) -> Path | None:
        return self._shell_root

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
        if self._worker is not None and self._api is not None:
            self._worker.submit(self._api.stop()).result(timeout=5)
        self._api = None
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self._leases = None
        self._archive_engine = None
        self._agent = None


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


__all__ = ["Runtime", "RuntimeInfo", "ShellConfigError"]
