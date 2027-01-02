"""Минимальный runtime HTTP API на runtime event loop."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import asdict
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from hellen_agora.beta.public.archive_engine import ArchiveEngine
from hellen_agora.gamma.public.archive_api import ArchiveApi
from hellen_agora.psi.contracts.beta import (
    ArchiveCatalog,
    ArchiveId,
    ArtifactGarbageCollector,
    ArtifactGCError,
)
from hellen_harness.psi.contracts.alpha import (
    AgentError,
    ApprovalRequiredError,
    BudgetExceededError,
    EmbeddingProviderRegistry,
    LeaseMismatchError,
    ParticipantDisabledError,
    ParticipantNotAgentError,
    ParticipantNotFoundError,
    PolicyDeniedError,
    ResponderError,
    RoleNotFoundError,
    RoleStoreError,
    SessionBusyError,
    SessionExistsError,
    SessionNotFoundError,
    StreamEvent,
    UnknownSessionError,
)
from hellen_harness.psi.contracts.beta import (
    DEFAULT_MAX_RESULT_TOKENS,
    AgentStore,
    JobManager,
)
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.psi.contracts.alpha import (
    IBlobStore,
    IStorageEngine,
    ITextSearchIndex,
    IVectorIndex,
)

from hellen_runtime.agents import (
    AgentApiError,
    AgentService,
    wait_metadata,
)
from hellen_runtime.approvals import ApprovalApiError, ApprovalService
from hellen_runtime.archives import (
    ArchiveCatalogApiError,
    ArchiveCatalogService,
    archive_catalog_metadata,
    canonical_entity_ref,
)
from hellen_runtime.blobs import MAX_BLOB_BYTES, BlobApiError, BlobService
from hellen_runtime.events import RuntimeEvent, RuntimeEventBus
from hellen_runtime.inbox import InboxInputSource, InboxRunTracker, InboxStore
from hellen_runtime.invocations import ParticipantInvocationService
from hellen_runtime.lease import LeaseError, SessionLease, SessionLeaseManager
from hellen_runtime.model_config import ModelConfig
from hellen_runtime.model_settings import (
    ModelSettingsError,
    ModelSettingsService,
    ModelSettingsStore,
)
from hellen_runtime.roles import RoleApiError, RoleServiceApi
from hellen_runtime.sessions import (
    SessionApiError,
    SessionServiceApi,
    UserInputStreamEvent,
    parse_attachments,
    parse_blocks,
    parse_message_exchange_id,
    parse_message_participant_selection,
)
from hellen_runtime.shell_jobs import (
    MAX_SHELL_JOB_INPUT_BYTES,
    ShellJobApiError,
    ShellJobService,
)
from hellen_runtime.tokens import (
    SCOPE_AGENTS_READ,
    SCOPE_AGENTS_WRITE,
    SCOPE_APPROVAL,
    SCOPE_APPROVAL_READ,
    SCOPE_APPROVAL_WRITE,
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_BLOBS_ADMIN,
    SCOPE_BLOBS_READ,
    SCOPE_BLOBS_WRITE,
    SCOPE_EVENTS_READ,
    SCOPE_MODEL_READ,
    SCOPE_MODEL_WRITE,
    SCOPE_ROLES_READ,
    SCOPE_ROLES_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    SCOPE_SETTINGS_READ,
    SCOPE_SETTINGS_WRITE,
    SCOPE_WORKSPACE_READ,
    SCOPE_WORKSPACE_WRITE,
    ClientToken,
    RuntimeTokenRegistry,
)
from hellen_runtime.workspace import MAX_WORKSPACE_FILE_BYTES

API_VERSION = "1"
API_HEADER = "X-Hellen-Api"
_UNSET = object()
MAX_REQUEST_BYTES = 64 * 1024
MAX_ARCHIVE_IMPORT_BYTES = 16 * 1024 * 1024


class _RequestTooLarge(Exception):
    pass


class RuntimeApi:
    """HTTP API runtime: health, capabilities и session lease."""

    def __init__(
        self,
        leases: SessionLeaseManager,
        *,
        token: str,
        instance_id: str,
        capabilities: tuple[str, ...],
        agent_runtime: AgentRuntime | None = None,
        agent_store: AgentStore | None = None,
        archive_engine: ArchiveEngine | None = None,
        archive_catalog: ArchiveCatalog | None = None,
        archive_storage: IStorageEngine | None = None,
        vector_index: IVectorIndex | None = None,
        vector_index_metadata: Mapping[str, object] | None = None,
        text_index: ITextSearchIndex | None = None,
        text_index_metadata: Mapping[str, object] | None = None,
        embedding_registry: EmbeddingProviderRegistry | None = None,
        embedding_metadata: Mapping[str, object] | None = None,
        archives: Mapping[str, object] | None = None,
        token_registry: RuntimeTokenRegistry | None = None,
        model_settings_store: ModelSettingsStore | None = None,
        model_config: ModelConfig | None = None,
        model_provider_id: str = "echo",
        max_agent_depth: int | None = 4,
        max_invocation_hops: int | None = None,
        max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS,
        shell_sandbox: str | None = None,
        shell_root: str | None = None,
        shell_mode: str = "workspace-write",
        shell_allow_danger_full_access: bool = False,
        shell_rlimits: Mapping[str, object] | None = None,
        shell_jobs: Mapping[str, object] | None = None,
        shell_tools: Sequence[str] | None = None,
        shell_jobs_api: Mapping[str, object] | None = None,
        job_manager: JobManager | None = None,
        browser: Mapping[str, object] | None = None,
        desktop: Mapping[str, object] | None = None,
        web_fetch: Mapping[str, object] | None = None,
        spill: Mapping[str, object] | None = None,
        mcp: Mapping[str, object] | None = None,
        lsp: Mapping[str, object] | None = None,
        tool_audit: Mapping[str, object] | None = None,
        inbox_store: InboxStore | None = None,
        inbox_source: InboxInputSource | None = None,
        inbox_tracker: InboxRunTracker | None = None,
        participant_invoker: ParticipantInvocationService | None = None,
        description_generator: dict[str, object] | None = None,
        dyn_generator: Mapping[str, object] | None = None,
        blob_store: IBlobStore | None = None,
        blob_max_bytes: int = MAX_BLOB_BYTES,
        models: tuple[dict[str, object], ...] = (),
        tools: tuple[dict[str, object], ...] = (),
        tool_plugins: Mapping[str, object] | None = None,
        available_archive_types: Mapping[str, str] | None = None,
        events: RuntimeEventBus | None = None,
        sse_heartbeat_s: float = 15.0,
        chat_stream_timeout_s: float = 60.0,
    ) -> None:
        self._leases = leases
        self._tokens = token_registry or RuntimeTokenRegistry(token)
        self._instance_id = instance_id
        self._capabilities = capabilities
        self._max_agent_depth = max_agent_depth
        self._max_invocation_hops = max_invocation_hops
        self._max_result_tokens = max_result_tokens
        self._shell_sandbox = shell_sandbox
        self._shell_root = shell_root
        self._shell_mode = shell_mode
        self._shell_allow_danger_full_access = shell_allow_danger_full_access
        self._shell_rlimits = dict(shell_rlimits or {})
        self._shell_jobs = dict(shell_jobs or {})
        self._shell_tools = tuple(shell_tools or ())
        self._shell_jobs_api = dict(shell_jobs_api or {})
        self._shell_job_service = ShellJobService(job_manager) if job_manager is not None else None
        self._browser = dict(browser or {})
        self._desktop = dict(desktop or {})
        self._web_fetch = dict(web_fetch or {})
        self._spill = dict(spill or {})
        self._mcp = dict(mcp or {})
        self._lsp = dict(lsp or {})
        self._tool_audit = dict(tool_audit or {})
        self._description_generator = dict(description_generator or {})
        self._dyn_generator = dict(dyn_generator or {})
        self._models = models
        self._tools = tools
        self._tool_plugins = dict(tool_plugins or {})
        self._available_archive_types = {
            str(key): str(value) for key, value in (available_archive_types or {}).items()
        }
        self._events = events or RuntimeEventBus()
        self._participant_invoker = participant_invoker
        self._sse_heartbeat_s = sse_heartbeat_s
        if chat_stream_timeout_s <= 0:
            raise ValueError("chat_stream_timeout_s must be positive")
        self._chat_stream_timeout_s = chat_stream_timeout_s
        self._sse_tasks: set[asyncio.Task[None]] = set()
        self._connections: set[asyncio.StreamWriter] = set()
        self._connection_tasks: set[asyncio.Task[None]] = set()
        self._agents = (
            AgentService(
                agent_runtime,
                self._events,
                store=agent_store,
                inbox_store=inbox_store,
            )
            if agent_runtime is not None
            else None
        )
        self._approvals = (
            ApprovalService(agent_runtime, self._events) if agent_runtime is not None else None
        )
        self._sessions = (
            SessionServiceApi(
                agent_runtime,
                self._events,
                blob_store=blob_store,
                inbox_store=inbox_store,
                inbox_source=inbox_source,
                inbox_tracker=inbox_tracker,
            )
            if agent_runtime is not None
            else None
        )
        self._roles = RoleServiceApi(agent_runtime) if agent_runtime is not None else None
        self._model_settings = (
            ModelSettingsService(
                model_settings_store,
                model_config or ModelConfig(),
                provider_id=model_provider_id,
            )
            if model_settings_store is not None
            else None
        )
        self._blobs = (
            BlobService(blob_store, max_bytes=blob_max_bytes) if blob_store is not None else None
        )
        self._blob_max_bytes = blob_max_bytes
        self._blob_request_limit = max(
            MAX_REQUEST_BYTES,
            (blob_max_bytes * 4 // 3) + 8192,
        )
        self._archive_engine = archive_engine
        self._archive = ArchiveApi(archive_engine) if archive_engine is not None else None
        self._archive_catalog = archive_catalog
        vector_metadata = (
            vector_index_metadata
            if isinstance(vector_index_metadata, dict)
            else dict(vector_index_metadata or {})
        )
        text_metadata = (
            text_index_metadata
            if isinstance(text_index_metadata, dict)
            else dict(text_index_metadata or {})
        )
        self._archives_service = (
            ArchiveCatalogService(
                archive_catalog,
                self._events,
                storage=archive_storage,
                vector_index=vector_index,
                text_index=text_index,
                embedding_registry=embedding_registry,
                vector_index_metadata=vector_metadata,
                text_index_metadata=text_metadata,
            )
            if archive_catalog is not None
            else None
        )
        self._archives = dict(
            archives
            if archives is not None
            else archive_catalog_metadata()
            if archive_catalog is not None
            else {}
        )
        self._vector_index = vector_index
        self._vector_index_metadata = vector_metadata
        self._text_index = text_index
        self._text_index_metadata = text_metadata
        self._embedding_metadata = (
            embedding_metadata
            if isinstance(embedding_metadata, dict)
            else dict(embedding_metadata or {})
        )
        self._archive_storage = archive_storage
        self._server: asyncio.Server | None = None
        self.port: int | None = None

    async def start(self, host: str) -> int:
        if self._agents is not None:
            await self._agents.load()
        self._server = await asyncio.start_server(self._handle, host, 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        server = self._server
        self._server = None
        self.port = None
        if server is not None:
            server.close()
        for writer in tuple(self._connections):
            writer.close()
        tasks = set(self._sse_tasks) | set(self._connection_tasks)
        current = asyncio.current_task()
        tasks.discard(current)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if server is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(server.wait_closed(), timeout=1.0)
        await self._events.close()

    # --- HTTP plumbing -------------------------------------------------
    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self._connections.add(writer)
        task = asyncio.current_task()
        if task is not None:
            self._connection_tasks.add(task)
        try:
            try:
                request = await self._read_request(reader)
            except _RequestTooLarge:
                await self._write_json(
                    writer,
                    413,
                    {"code": "payload_too_large", "message": "request body too large"},
                )
                return
            if request is None:
                await self._write_json(writer, 400, {"code": "bad_request"})
                return
            method, path, query, headers, body = request
            if method == "GET" and path == "/api/v1/events":
                auth = self._authenticate(headers)
                if isinstance(auth, tuple):
                    await self._write_json(writer, auth[0], auth[1])
                    return
                version_error = self._check_version(headers)
                if version_error is not None:
                    await self._write_json(writer, version_error[0], version_error[1])
                    return
                scope_error = self._require_scope(auth, SCOPE_EVENTS_READ)
                if scope_error is not None:
                    await self._write_json(writer, scope_error[0], scope_error[1])
                    return
                await self._serve_events(reader, writer)
                return
            if path == "/api/v1/blobs" or path.startswith("/api/v1/blobs/"):
                await self._serve_blob_request(writer, method, path, headers, body)
                return
            if path == "/api/v1/entities" or path.startswith("/api/v1/entities/"):
                await self._serve_archive_request(writer, method, path, query, headers)
                return
            stream_parts = [part for part in path.split("/") if part]
            if (
                method == "POST"
                and len(stream_parts) == 6
                and stream_parts[:3] == ["api", "v1", "sessions"]
                and stream_parts[4:] == ["messages", "stream"]
            ):
                auth = self._authenticate(headers)
                if isinstance(auth, tuple):
                    await self._write_json(writer, auth[0], auth[1])
                    return
                version_error = self._check_version(headers)
                if version_error is not None:
                    await self._write_json(writer, version_error[0], version_error[1])
                    return
                scope_error = self._require_scope(auth, SCOPE_SESSIONS_WRITE)
                if scope_error is not None:
                    await self._write_json(writer, scope_error[0], scope_error[1])
                    return
                if self._archive_engine is not None:
                    archive_error = self._forbidden_archive(
                        auth,
                        self._archive_engine.archive_id,
                    )
                    if archive_error is not None:
                        await self._write_json(writer, archive_error[0], archive_error[1])
                        return
                await self._serve_chat_stream(reader, writer, stream_parts[3], body)
                return
            status, payload = await self._route(method, path, query, headers, body)
        except Exception:
            status, payload = 500, {"code": "internal_error"}
        try:
            await self._write_json(writer, status, payload)
        except (ConnectionError, BrokenPipeError):
            pass
        finally:
            self._connections.discard(writer)
            if task is not None:
                self._connection_tasks.discard(task)
            writer.close()
            with contextlib.suppress(ConnectionError, BrokenPipeError):
                await writer.wait_closed()

    async def _read_request(
        self,
        reader: asyncio.StreamReader,
    ) -> tuple[str, str, dict[str, list[str]], dict[str, str], bytes] | None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            return None
        lines = head.decode("latin-1").split("\r\n")
        if not lines or len(lines[0].split()) < 2:
            return None
        parts = lines[0].split()
        method, target = parts[0], parts[1]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            if ":" not in line:
                return None
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length", "0"))
        parsed = urlparse(target)
        if parsed.path == "/api/v1/blobs":
            limit = self._blob_request_limit
        elif parsed.path.startswith("/api/v1/sessions/") and parsed.path.endswith(
            "/workspace/file"
        ):
            limit = max(
                MAX_REQUEST_BYTES,
                MAX_WORKSPACE_FILE_BYTES * 6 + 16384,
            )
        elif parsed.path == "/api/v1/archives/import":
            limit = max(MAX_REQUEST_BYTES, MAX_ARCHIVE_IMPORT_BYTES)
        elif "/shell-jobs/" in parsed.path and parsed.path.endswith("/input"):
            limit = max(
                MAX_REQUEST_BYTES,
                MAX_SHELL_JOB_INPUT_BYTES * 6 + 16384,
            )
        else:
            limit = MAX_REQUEST_BYTES
        if length < 0:
            return None
        if length > limit:
            raise _RequestTooLarge
        body = await reader.readexactly(length) if length else b""
        query = parse_qs(
            parsed.query,
            keep_blank_values=(
                "/shell-jobs" in parsed.path
                or parsed.path == "/api/v1/sessions"
                or parsed.path == "/api/v1/session-topics"
                or parsed.path.startswith("/api/v1/session-topics/")
                or (
                    parsed.path.startswith("/api/v1/archives/")
                    and parsed.path.endswith("/entities")
                )
                or (
                    parsed.path.startswith("/api/v1/sessions/")
                    and (parsed.path.endswith("/lease") or parsed.path.endswith("/lease/heartbeat"))
                )
            ),
        )
        return method, parsed.path, query, headers, body

    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, object],
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        extra = "".join(f"{key}: {value}\r\n" for key, value in (headers or {}).items())
        if status == 304:
            head = (
                "HTTP/1.1 304 Not Modified\r\n"
                f"{API_HEADER}: {API_VERSION}\r\n"
                f"{extra}"
                "Connection: close\r\n"
                "\r\n"
            ).encode("latin-1")
            writer.write(head)
            await writer.drain()
            return
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        reason = {
            200: "OK",
            201: "Created",
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
            409: "Conflict",
            413: "Payload Too Large",
            500: "Internal Server Error",
        }.get(status, "Error")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"{API_HEADER}: {API_VERSION}\r\n"
            f"{extra}"
            "Connection: close\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(head + body)
        await writer.drain()

    # --- routing -------------------------------------------------------
    async def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, dict[str, object]]:
        if path == "/health":
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            return 200, {
                "status": "ok",
                "instance_id": self._instance_id,
                "api_version": API_VERSION,
                "ready": True,
            }

        if not path.startswith("/api/v1/"):
            return 404, {"code": "not_found"}
        auth = self._authenticate(headers)
        if isinstance(auth, tuple):
            return auth
        version_error = self._check_version(headers)
        if version_error is not None:
            return version_error

        if path == "/api/v1/capabilities":
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            browser_domains_raw = self._browser.get("allowed_domains", [])
            browser_domains = (
                list(browser_domains_raw) if isinstance(browser_domains_raw, list) else []
            )
            web_allowed_raw = self._web_fetch.get("allowed_hosts", [])
            web_allowed_hosts = list(web_allowed_raw) if isinstance(web_allowed_raw, list) else []
            web_blocked_raw = self._web_fetch.get("blocked_hosts", [])
            web_blocked_hosts = list(web_blocked_raw) if isinstance(web_blocked_raw, list) else []
            mcp_servers_raw = self._mcp.get("servers", [])
            mcp_servers = list(mcp_servers_raw) if isinstance(mcp_servers_raw, list) else []
            lsp_server_raw = self._lsp.get("server")
            lsp_server_payload = (
                dict(lsp_server_raw) if isinstance(lsp_server_raw, Mapping) else None
            )
            return 200, {
                "api_version": API_VERSION,
                "instance_id": self._instance_id,
                "capabilities": list(self._capabilities),
                "models": list(self._models),
                "tools": list(self._tools),
                "tool_plugins": dict(self._tool_plugins),
                "available_archive_types": dict(self._available_archive_types),
                "client_id": auth.client_id,
                "principal": auth.principal,
                "scopes": sorted(auth.scopes),
                "archive_ids": (None if auth.archive_ids is None else sorted(auth.archive_ids)),
                "max_agent_depth": self._max_agent_depth,
                "max_invocation_hops": self._max_invocation_hops,
                "max_result_tokens": self._max_result_tokens,
                "shell_sandbox": self._shell_sandbox,
                "shell_root": self._shell_root,
                "shell_mode": self._shell_mode,
                "shell_sandbox_mode": self._shell_mode,
                "shell_allow_danger_full_access": self._shell_allow_danger_full_access,
                "shell_rlimits": dict(self._shell_rlimits),
                "shell_jobs": dict(self._shell_jobs),
                "shell_tools": list(self._shell_tools),
                "shell_jobs_api": dict(self._shell_jobs_api),
                "shell": {
                    "enabled": self._shell_sandbox is not None,
                    "sandbox": self._shell_sandbox,
                    "root": self._shell_root,
                    "mode": self._shell_mode,
                    "allow_danger_full_access": self._shell_allow_danger_full_access,
                    "rlimits": dict(self._shell_rlimits),
                },
                "browser": dict(self._browser),
                "browser_enabled": bool(self._browser.get("enabled", False)),
                "desktop": dict(self._desktop),
                "desktop_enabled": bool(self._desktop.get("enabled", False)),
                "desktop_backend": self._desktop.get("backend"),
                "browser_allowed_domains": browser_domains,
                "browser_allow_private": bool(self._browser.get("allow_private", False)),
                "web_fetch": dict(self._web_fetch),
                "web_fetch_enabled": bool(self._web_fetch.get("enabled", False)),
                "web_fetch_allowed_hosts": web_allowed_hosts,
                "web_fetch_blocked_hosts": web_blocked_hosts,
                "web_fetch_max_bytes": self._web_fetch.get("max_bytes"),
                "web_fetch_timeout": self._web_fetch.get("timeout"),
                "spill": dict(self._spill),
                "spill_enabled": bool(self._spill.get("enabled", False)),
                "mcp": dict(self._mcp),
                "mcp_enabled": bool(self._mcp.get("enabled", False)),
                "lsp": dict(self._lsp),
                "lsp_enabled": bool(self._lsp.get("enabled", False)),
                "lsp_server": lsp_server_payload,
                "archives": dict(self._archives),
                "archive_catalog": dict(self._archives),
                "vector_index": dict(self._vector_index_metadata),
                "text_index": dict(self._text_index_metadata),
                "embedding": dict(self._embedding_metadata),
                "mcp_servers": mcp_servers,
                "tool_audit": dict(self._tool_audit),
                "audit": dict(self._tool_audit),
                "tool_audit_log": self._tool_audit.get("path"),
                "tool_audit_enabled": bool(self._tool_audit.get("enabled", False)),
                "description_generator": dict(self._description_generator),
                "dyn_generator": dict(self._dyn_generator),
                "dyn_summary_generator": dict(self._dyn_generator),
                "dyn_summary": dict(self._dyn_generator),
                "agents_wait": wait_metadata(),
                "agents": {"wait": wait_metadata()},
                "blobs": _blob_metadata(
                    enabled=self._blobs is not None,
                    max_blob_bytes=self._blob_max_bytes,
                ),
                "config": {
                    "max_agent_depth": self._max_agent_depth,
                    "max_invocation_hops": self._max_invocation_hops,
                    "max_result_tokens": self._max_result_tokens,
                    "shell_sandbox": self._shell_sandbox,
                    "shell_root": self._shell_root,
                    "shell_mode": self._shell_mode,
                    "shell_sandbox_mode": self._shell_mode,
                    "shell_allow_danger_full_access": self._shell_allow_danger_full_access,
                    "shell_rlimits": dict(self._shell_rlimits),
                    "shell": {
                        "enabled": self._shell_sandbox is not None,
                        "sandbox": self._shell_sandbox,
                        "root": self._shell_root,
                        "mode": self._shell_mode,
                        "allow_danger_full_access": self._shell_allow_danger_full_access,
                        "rlimits": dict(self._shell_rlimits),
                    },
                    "shell_jobs": dict(self._shell_jobs),
                    "shell_tools": list(self._shell_tools),
                    "shell_jobs_api": dict(self._shell_jobs_api),
                    "browser": dict(self._browser),
                    "desktop": dict(self._desktop),
                    "web_fetch": dict(self._web_fetch),
                    "spill": dict(self._spill),
                    "mcp": dict(self._mcp),
                    "lsp": dict(self._lsp),
                    "archives": dict(self._archives),
                    "archive_catalog": dict(self._archives),
                    "tool_plugins": dict(self._tool_plugins),
                    "available_archive_types": dict(self._available_archive_types),
                    "vector_index": dict(self._vector_index_metadata),
                    "text_index": dict(self._text_index_metadata),
                    "embedding": dict(self._embedding_metadata),
                    "tool_audit": dict(self._tool_audit),
                    "audit": dict(self._tool_audit),
                    "description_generator": dict(self._description_generator),
                    "dyn_generator": dict(self._dyn_generator),
                    "dyn_summary_generator": dict(self._dyn_generator),
                    "dyn_summary": dict(self._dyn_generator),
                    "agents_wait": wait_metadata(),
                    "blobs": _blob_metadata(
                        enabled=self._blobs is not None,
                        max_blob_bytes=self._blob_max_bytes,
                    ),
                },
            }

        if path == "/api/v1/archive/gc":
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_SETTINGS_WRITE)
            if scope_error is not None:
                return scope_error
            archive_service = self._archives_service
            if archive_service is None:
                return 503, {
                    "code": "archives_unavailable",
                    "message": "archive catalog is not configured",
                }
            dry_run_values = query.get("dry_run")
            if dry_run_values and len(set(dry_run_values)) > 1:
                return 400, {
                    "code": "bad_request",
                    "message": "conflicting dry_run query parameters",
                }
            dry_run_query = dry_run_values[0] if dry_run_values else None
            try:
                payload = _json_body(body) if body else {}
                return 200, await archive_service.batch_purge_tombstones(
                    payload,
                    allowed_archive_ids=auth.archive_ids,
                    dry_run_query=dry_run_query,
                )
            except ArchiveCatalogApiError as error:
                return error.http_status, error.to_problem()
            except (TypeError, ValueError) as error:
                return 400, {"code": "bad_request", "message": str(error)}

        if path in {"/api/v1/artifacts/gc", "/api/v1/archive/artifacts/gc"}:
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_SETTINGS_WRITE)
            if scope_error is not None:
                return scope_error
            storage = self._archive_storage
            if storage is None:
                return 503, {
                    "code": "archives_unavailable",
                    "message": "archive storage is not configured",
                }
            try:
                payload = _json_body(body) if body else {}
                if not isinstance(payload, Mapping):
                    raise ValueError("request body must be a JSON object")
                unknown = set(payload) - {"dry_run", "min_age"}
                if unknown:
                    raise ValueError(f"unknown artifact gc fields: {sorted(unknown)}")

                query_values: dict[str, str] = {}
                for key in ("dry_run", "min_age"):
                    values = query.get(key)
                    if values:
                        if len(set(values)) > 1:
                            raise ValueError(f"conflicting {key} query parameters")
                        query_values[key] = values[0]

                def parse_bool_text(value: str) -> bool:
                    text = value.strip().lower()
                    if text in {"1", "true", "yes", "on"}:
                        return True
                    if text in {"0", "false", "no", "off"}:
                        return False
                    raise ValueError("dry_run must be a boolean")

                dry_run: bool = True
                if "dry_run" in payload:
                    raw_dry = payload["dry_run"]
                    if not isinstance(raw_dry, bool):
                        raise ValueError("dry_run must be a boolean")
                    dry_run = raw_dry
                if "dry_run" in query_values:
                    parsed_query_dry = parse_bool_text(query_values["dry_run"])
                    if "dry_run" in payload and parsed_query_dry != dry_run:
                        raise ValueError("conflicting dry_run values")
                    dry_run = parsed_query_dry

                def parse_min_age(value: object) -> float:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError("min_age must be a non-negative finite number")
                    numeric = float(value)
                    if not math.isfinite(numeric) or numeric < 0:
                        raise ValueError("min_age must be a non-negative finite number")
                    return numeric

                parsed_age_body: float | None = None
                if "min_age" in payload:
                    parsed_age_body = parse_min_age(payload["min_age"])
                parsed_age_query: float | None = None
                if "min_age" in query_values:
                    try:
                        parsed_age_query = parse_min_age(float(query_values["min_age"]))
                    except ValueError as error:
                        raise ValueError("min_age must be a non-negative finite number") from error
                if (
                    parsed_age_body is not None
                    and parsed_age_query is not None
                    and parsed_age_body != parsed_age_query
                ):
                    raise ValueError("conflicting min_age values")
                min_age = parsed_age_body if parsed_age_body is not None else parsed_age_query
            except (TypeError, ValueError) as error:
                return 400, {"code": "bad_request", "message": str(error)}
            try:
                collector = ArtifactGarbageCollector(storage, min_age=min_age)
                report = await collector.collect(dry_run=dry_run)
            except ArtifactGCError as error:
                return 503, {
                    "code": "artifact_gc_unavailable",
                    "message": str(error),
                }
            except Exception as error:
                return 503, {
                    "code": "artifact_gc_unavailable",
                    "message": f"artifact gc failed: {type(error).__name__}",
                }
            return 200, {
                "dry_run": bool(report.dry_run),
                "scanned": int(report.scanned),
                "referenced": int(report.referenced),
                "unreferenced": int(report.unreferenced),
                "deleted": int(report.deleted),
                "kept": int(report.kept),
                "failed": int(report.failed),
                "entities_scanned": int(report.entities_scanned),
                "missing": int(report.missing_references),
                "missing_references": int(report.missing_references),
                "age_unavailable": bool(report.age_unavailable),
                "deleted_hashes": list(report.deleted_hashes),
                "kept_hashes": list(report.kept_hashes),
            }

        if path == "/api/v1/vector-index/rebuild":
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_SETTINGS_WRITE)
            if scope_error is not None:
                return scope_error
            if self._vector_index is None:
                return 409, {
                    "code": "vector_index_disabled",
                    "message": "vector index is not enabled",
                }
            archive_service = self._archives_service
            if archive_service is None:
                return 503, {
                    "code": "archives_unavailable",
                    "message": "archive catalog is not configured",
                }
            try:
                metadata, counters = await archive_service.rebuild_vector_index()
            except ArchiveCatalogApiError as error:
                return error.http_status, error.to_problem()
            previous_metadata = dict(self._vector_index_metadata)
            metadata["path"] = previous_metadata.get("path")
            for tuning_key in (
                "hnsw",
                "hnsw_m",
                "hnsw_ef_construction",
                "hnsw_ef_search",
                "hnsw_exact_scan_threshold",
            ):
                if tuning_key in previous_metadata:
                    metadata[tuning_key] = previous_metadata[tuning_key]
            self._vector_index_metadata.clear()
            self._vector_index_metadata.update(metadata)
            response: dict[str, object] = {
                **metadata,
                **counters,
                "rebuild": dict(counters),
            }
            return 200, response

        if path == "/api/v1/text-index/rebuild":
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_SETTINGS_WRITE)
            if scope_error is not None:
                return scope_error
            if self._text_index is None:
                return 409, {
                    "code": "text_index_disabled",
                    "message": "text index is not enabled",
                }
            archive_service = self._archives_service
            if archive_service is None:
                return 503, {
                    "code": "archives_unavailable",
                    "message": "archive catalog is not configured",
                }
            try:
                metadata, counters = await archive_service.rebuild_text_index()
            except ArchiveCatalogApiError as error:
                return error.http_status, error.to_problem()
            metadata["path"] = self._text_index_metadata.get("path")
            self._text_index_metadata.clear()
            self._text_index_metadata.update(metadata)
            text_response: dict[str, object] = {
                **metadata,
                **counters,
                "rebuild": dict(counters),
            }
            return 200, text_response

        if path == "/api/v1/invocations":
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_SESSIONS_READ)
            if scope_error is not None:
                return scope_error
            service = self._participant_invoker
            if service is None:
                return 503, {
                    "code": "participant_invocations_unavailable",
                    "message": "participant invocations are not configured",
                }
            session_values = query.get("session_id")
            status_values = query.get("status")
            try:
                return 200, await service.list_invocations(
                    session_id=session_values[0] if session_values else None,
                    status=status_values[0] if status_values else None,
                )
            except ValueError as error:
                return 400, {"code": "bad_request", "message": str(error)}

        if path == "/api/v1/model-settings":
            return await self._route_model_settings(method, body, auth)

        if path == "/api/v1/roles" or path.startswith("/api/v1/roles/"):
            return await self._route_roles(method, path, body, auth)

        if path == "/api/v1/approvals" or path.startswith("/api/v1/approvals/"):
            return await self._route_approvals(method, path, query, body, auth)

        if path == "/api/v1/agents" or path.startswith("/api/v1/agents/"):
            return await self._route_agents(method, path, query, body, auth)

        if path == "/api/v1/notes" or path.startswith("/api/v1/notes/"):
            return await self._route_notes(method, path, query, body, auth)

        if path == "/api/v1/query":
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            scope_error = self._require_scope(auth, SCOPE_ARCHIVE_READ)
            if scope_error is not None:
                return scope_error
            archive_service = self._archives_service
            if archive_service is None:
                return 503, {
                    "code": "archives_unavailable",
                    "message": "archive catalog is not configured",
                }
            try:
                return 200, await archive_service.cross_archive_query(
                    _json_body(body),
                    allowed_archive_ids=auth.archive_ids,
                )
            except ArchiveCatalogApiError as error:
                return error.http_status, error.to_problem()
            except (TypeError, ValueError) as error:
                return 400, {"code": "bad_request", "message": str(error)}
        if path == "/api/v1/archives" or path.startswith("/api/v1/archives/"):
            return await self._route_archives(method, path, query, body, auth)

        if path == "/api/v1/session-topics" or path.startswith("/api/v1/session-topics/"):
            return await self._route_session_topics(method, path, body, auth)

        if path == "/api/v1/sessions" or path.startswith("/api/v1/sessions/"):
            return await self._route_sessions(method, path, query, body, auth)

        if path.startswith("/api/v1/shell/jobs/"):
            return await self._route_shell_job_input_global(
                method,
                path,
                query,
                body,
                auth,
            )

        return 404, {"code": "not_found"}

    def _authenticate(
        self,
        headers: dict[str, str],
    ) -> ClientToken | tuple[int, dict[str, object]]:
        value = headers.get("authorization", "")
        if not value.startswith("Bearer "):
            return 401, {"code": "unauthorized", "message": "Bearer token required"}
        token = value[7:]
        client = self._tokens.resolve(token)
        if client is None:
            return 401, {"code": "unauthorized", "message": "invalid token"}
        return client

    def _check_version(
        self,
        headers: dict[str, str],
    ) -> tuple[int, dict[str, object]] | None:
        value = headers.get(API_HEADER.lower())
        if value != API_VERSION:
            return 400, {
                "code": "unsupported_api_version",
                "message": f"{API_HEADER}: {API_VERSION} required",
            }
        return None

    async def _serve_blob_request(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        auth = self._authenticate(headers)
        if isinstance(auth, tuple):
            await self._write_json(writer, auth[0], auth[1])
            return
        version_error = self._check_version(headers)
        if version_error is not None:
            await self._write_json(writer, version_error[0], version_error[1])
            return
        service = self._blobs
        if service is None:
            await self._write_json(
                writer,
                503,
                {"code": "blobs_unavailable", "message": "blob store is not configured"},
            )
            return
        parts = [part for part in path.split("/") if part]
        is_meta = len(parts) == 5 and parts[4] == "meta"
        if len(parts) not in {3, 4, 5} or parts[2] != "blobs":
            await self._write_json(writer, 404, {"code": "not_found"})
            return
        if len(parts) == 4 and parts[3] == "stats":
            if method != "GET":
                await self._write_json(writer, 405, {"code": "method_not_allowed"})
                return
            if not _has_blob_read(auth):
                await self._write_json(
                    writer,
                    *self._forbidden_scope(auth, SCOPE_BLOBS_READ),
                )
                return
            try:
                result = await service.stats()
            except BlobApiError as error:
                await self._write_json(writer, error.http_status, error.to_problem())
                return
            await self._write_json(writer, 200, result)
            return
        if len(parts) == 4 and parts[3] == "gc":
            if method != "POST":
                await self._write_json(writer, 405, {"code": "method_not_allowed"})
                return
            if not _has_blob_gc_scope(auth):
                await self._write_json(
                    writer,
                    *self._forbidden_scope(auth, SCOPE_BLOBS_WRITE),
                )
                return
            try:
                payload = _json_body(body) if body else {}
                protected_hashes, dry_run = service.parse_gc_payload(payload)
                result = await service.gc_with_hashes(
                    protected_hashes,
                    dry_run=dry_run,
                )
            except BlobApiError as error:
                await self._write_json(writer, error.http_status, error.to_problem())
                return
            except (TypeError, ValueError) as error:
                await self._write_json(
                    writer,
                    400,
                    {"code": "bad_request", "message": str(error)},
                )
                return
            await self._write_json(writer, 200, result)
            return
        if len(parts) == 3:
            if method != "POST":
                await self._write_json(writer, 405, {"code": "method_not_allowed"})
                return
            if not auth.has_scope(SCOPE_BLOBS_WRITE):
                await self._write_json(
                    writer,
                    *self._forbidden_scope(auth, SCOPE_BLOBS_WRITE),
                )
                return
            try:
                payload = _json_body(body)
                result = await service.put(payload)
            except BlobApiError as error:
                await self._write_json(writer, error.http_status, error.to_problem())
                return
            except (TypeError, ValueError) as error:
                await self._write_json(
                    writer,
                    400,
                    {"code": "bad_request", "message": str(error)},
                )
                return
            await self._write_json(
                writer,
                201,
                result,
                headers={"Location": f"/api/v1/blobs/{result['sha256']}"},
            )
            return
        if method != "GET":
            await self._write_json(writer, 405, {"code": "method_not_allowed"})
            return
        if not auth.has_scope(SCOPE_BLOBS_READ):
            await self._write_json(
                writer,
                *self._forbidden_scope(auth, SCOPE_BLOBS_READ),
            )
            return
        sha256 = parts[3]
        if is_meta:
            try:
                result = await service.meta(sha256)
            except BlobApiError as error:
                await self._write_json(writer, error.http_status, error.to_problem())
                return
            await self._write_json(writer, 200, result)
            return
        if len(parts) == 5:
            await self._write_json(writer, 404, {"code": "not_found"})
            return
        try:
            ref, data = await service.get(sha256)
        except BlobApiError as error:
            await self._write_json(writer, error.http_status, error.to_problem())
            return
        await self._write_bytes(writer, 200, data, ref.media_type)

    async def _write_bytes(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        data: bytes,
        content_type: str,
    ) -> None:
        reason = {200: "OK", 206: "Partial Content"}.get(status, "OK")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"{API_HEADER}: {API_VERSION}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(head + data)
        await writer.drain()

    async def _serve_archive_request(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
    ) -> None:
        auth = self._authenticate(headers)
        if isinstance(auth, tuple):
            await self._write_json(writer, auth[0], auth[1])
            return
        version_error = self._check_version(headers)
        if version_error is not None:
            await self._write_json(writer, version_error[0], version_error[1])
            return
        scope_error = self._require_scope(auth, SCOPE_ARCHIVE_READ)
        if scope_error is not None:
            await self._write_json(writer, scope_error[0], scope_error[1])
            return
        archive_scope = (
            self._archive_engine.archive_id if self._archive_engine is not None else None
        )
        if archive_scope is not None:
            archive_error = self._forbidden_archive(auth, archive_scope)
            if archive_error is not None:
                await self._write_json(writer, archive_error[0], archive_error[1])
                return
        archive = self._archive
        if archive is None:
            await self._write_json(
                writer,
                503,
                {"code": "archive_unavailable", "message": "archive engine is not configured"},
            )
            return
        target = path
        if query:
            target += "?" + urlencode(query, doseq=True)
        response = await archive.handle(method, target)
        body: dict[str, object] = dict(response.body)
        if response.status < 400:
            archive_scope = (
                self._archive_engine.archive_id if self._archive_engine is not None else None
            )
            try:
                self._attach_canonical_entity_refs(body, archive_scope)
            except ArchiveCatalogApiError as error:
                await self._write_json(writer, error.http_status, error.to_problem())
                return
        if response.status >= 400:
            nested = body.get("error")
            if isinstance(nested, dict):
                body.setdefault("code", nested.get("code"))
                body.setdefault("message", nested.get("message"))
        extra_headers: dict[str, str] = {}
        etag = response.headers.get("ETag")
        if etag is not None:
            extra_headers["ETag"] = etag
            if method == "GET" and headers.get("if-none-match", "").strip() == etag:
                await self._write_json(writer, 304, {}, headers=extra_headers)
                return
        await self._write_json(writer, response.status, body, headers=extra_headers)

    @staticmethod
    def _attach_canonical_card_ref(
        card: dict[str, object],
        archive_id: str,
    ) -> None:
        entity_id = card.get("id")
        kind = card.get("kind")
        if not isinstance(entity_id, str) or not isinstance(kind, str):
            raise ArchiveCatalogApiError(
                "invalid archive entity card for canonical reference",
                code="bad_request",
                status=400,
            )
        canonical = canonical_entity_ref(
            archive_id=archive_id,
            kind=kind,
            entity_id=entity_id,
        )
        card["object_ref"] = canonical
        card["ref"] = canonical

    def _attach_canonical_entity_refs(
        self,
        payload: dict[str, object],
        archive_id: str | None,
    ) -> None:
        if archive_id is None:
            return
        entities = payload.get("entities")
        if isinstance(entities, list):
            for item in entities:
                if isinstance(item, dict):
                    self._attach_canonical_card_ref(item, archive_id)
        if isinstance(payload.get("id"), str) and isinstance(payload.get("kind"), str):
            self._attach_canonical_card_ref(payload, archive_id)

    async def _serve_chat_stream(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        session_id: str,
        body: bytes,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._sse_tasks.add(task)
        disconnect = asyncio.create_task(self._wait_disconnect(reader))
        iterator: AsyncGenerator[StreamEvent | UserInputStreamEvent] | None = None
        next_task: asyncio.Task[StreamEvent | UserInputStreamEvent] | None = None
        try:
            header = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n"
                "X-Accel-Buffering: no\r\n"
                f"{API_HEADER}: {API_VERSION}\r\n"
                "\r\n"
            ).encode("latin-1")
            writer.write(header)
            await writer.drain()
            try:
                payload = _json_body(body)
            except (TypeError, ValueError) as error:
                await self._write_chat_error(writer, session_id, "bad_request", str(error))
                return
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                await self._write_chat_error(writer, session_id, "bad_request", "text is required")
                return
            approval_id = payload.get("approval_id")
            if approval_id is not None and (
                not isinstance(approval_id, str) or not approval_id.strip()
            ):
                await self._write_chat_error(
                    writer,
                    session_id,
                    "bad_request",
                    "approval_id must be a non-empty string or null",
                )
                return
            try:
                participant_id = parse_message_participant_selection(payload)
                exchange_id = parse_message_exchange_id(payload)
                attachments = parse_attachments(payload.get("attachments"))
                blocks = parse_blocks(payload.get("blocks"))
            except SessionApiError as error:
                await self._write_chat_error(writer, session_id, error.code, str(error))
                return
            service = self._sessions
            if service is None:
                await self._write_chat_error(
                    writer,
                    session_id,
                    "sessions_unavailable",
                    "agent runtime is not configured",
                )
                return
            iterator = service.stream(
                session_id,
                text,
                approval_id=approval_id,
                attachments=attachments,
                blocks=blocks,
                participant_id=participant_id,
                exchange_id=exchange_id,
            )
            seq = 0
            while True:
                next_task = asyncio.create_task(iterator.__anext__())
                done, _ = await asyncio.wait(
                    {next_task, disconnect},
                    timeout=self._chat_stream_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disconnect in done:
                    next_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await next_task
                    break
                if next_task not in done:
                    next_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await next_task
                    await self._write_chat_error(
                        writer,
                        session_id,
                        "stream_timeout",
                        "chat stream timed out",
                    )
                    break
                try:
                    event = next_task.result()
                except StopAsyncIteration:
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    code, message, extra = self._stream_problem(error)
                    await self._write_chat_error(writer, session_id, code, message, extra)
                    break
                seq += 1
                event_payload = service.stream_event_payload(session_id, event)
                await self._write_stream_frame(
                    writer,
                    f"msg-{seq}",
                    str(event_payload["type"]),
                    event_payload,
                )
        except asyncio.CancelledError:
            raise
        except (ConnectionError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            disconnect.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnect
            if next_task is not None and not next_task.done():
                next_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await next_task
            if iterator is not None:
                with contextlib.suppress(Exception):
                    await iterator.aclose()
            if task is not None:
                self._sse_tasks.discard(task)

    async def _write_stream_frame(
        self,
        writer: asyncio.StreamWriter,
        event_id: str,
        event_type: str,
        payload: dict[str, object],
    ) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        frame = f"id: {event_id}\nevent: {event_type}\ndata: {data}\n\n"
        writer.write(frame.encode("utf-8"))
        await writer.drain()

    async def _write_chat_error(
        self,
        writer: asyncio.StreamWriter,
        session_id: str,
        code: str,
        message: str,
        extra: dict[str, object] | None = None,
    ) -> None:
        payload: dict[str, object] = {
            "type": "message.error",
            "session_id": session_id,
            "code": code,
            "message": message,
        }
        if extra:
            payload.update(extra)
        await self._write_stream_frame(writer, f"err-{code}", "message.error", payload)

    def _stream_problem(
        self,
        error: Exception,
    ) -> tuple[str, str, dict[str, object] | None]:
        if isinstance(error, ApprovalRequiredError):
            extra: dict[str, object] | None = (
                {"approval_id": error.approval_id} if error.approval_id is not None else None
            )
            return "approval_required", str(error), extra
        if isinstance(error, ParticipantNotFoundError):
            return "participant_not_found", str(error), None
        if isinstance(error, ParticipantDisabledError):
            return "participant_disabled", str(error), None
        if isinstance(error, ParticipantNotAgentError):
            return "participant_not_agent", str(error), None
        if isinstance(error, SessionNotFoundError | UnknownSessionError):
            return "session_not_found", str(error), None
        if isinstance(error, RoleNotFoundError):
            return "role_not_found", str(error), None
        if isinstance(error, PolicyDeniedError):
            return "policy_denied", str(error), None
        if isinstance(error, BudgetExceededError):
            return "budget_exceeded", str(error), None
        if isinstance(error, SessionBusyError):
            return "session_busy", str(error), None
        if isinstance(error, LeaseMismatchError):
            return "lease_lost", str(error), None
        if isinstance(error, SessionApiError):
            return error.code, str(error), error.extra or None
        if isinstance(error, ResponderError):
            return "responder_error", str(error), None
        if isinstance(error, AgentError):
            return error.code.value, str(error), None
        if isinstance(error, TypeError | ValueError):
            return "bad_request", str(error), None
        return "stream_error", str(error), None

    async def _serve_events(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        subscription = await self._events.subscribe()
        task = asyncio.current_task()
        if task is not None:
            self._sse_tasks.add(task)
        disconnect = asyncio.create_task(self._wait_disconnect(reader))
        try:
            header = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n"
                "X-Accel-Buffering: no\r\n"
                f"{API_HEADER}: {API_VERSION}\r\n"
                "\r\n"
            ).encode("latin-1")
            writer.write(header + b": connected\n\n")
            await writer.drain()
            while True:
                get_task = asyncio.create_task(subscription.get())
                done, _ = await asyncio.wait(
                    {get_task, disconnect},
                    timeout=self._sse_heartbeat_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disconnect in done:
                    get_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await get_task
                    break
                if get_task in done:
                    event = get_task.result()
                    if event is None:
                        break
                    await self._write_sse_event(writer, event)
                else:
                    get_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await get_task
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
        except asyncio.CancelledError:
            raise
        except (ConnectionError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            disconnect.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnect
            await subscription.aclose()
            if task is not None:
                self._sse_tasks.discard(task)

    async def _write_sse_event(
        self,
        writer: asyncio.StreamWriter,
        event: RuntimeEvent,
    ) -> None:
        data = json.dumps(event.to_payload(), ensure_ascii=False, separators=(",", ":"))
        frame = f"id: {event.event_id}\nevent: {event.type}\ndata: {data}\n\n"
        writer.write(frame.encode("utf-8"))
        await writer.drain()

    @staticmethod
    async def _wait_disconnect(reader: asyncio.StreamReader) -> None:
        while await reader.read(1):
            pass

    async def _route_model_settings(
        self,
        method: str,
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        service = self._model_settings
        if service is None:
            return 503, {
                "code": "model_settings_unavailable",
                "message": "model settings store is not configured",
            }
        if method == "GET":
            if not (
                principal.has_scope(SCOPE_MODEL_READ) or principal.has_scope(SCOPE_SETTINGS_READ)
            ):
                return self._forbidden_scope(principal, SCOPE_MODEL_READ)
            try:
                return 200, service.get_safe()
            except ModelSettingsError as error:
                return error.http_status, error.to_problem()
            except OSError:
                return 500, {"code": "settings_io_error", "message": "cannot read model settings"}
        if method == "PUT":
            if not (
                principal.has_scope(SCOPE_MODEL_WRITE) or principal.has_scope(SCOPE_SETTINGS_WRITE)
            ):
                return self._forbidden_scope(principal, SCOPE_MODEL_WRITE)
            try:
                payload = _json_body(body)
                return 200, service.put(payload)
            except ModelSettingsError as error:
                return error.http_status, error.to_problem()
            except OSError:
                return 500, {"code": "settings_io_error", "message": "cannot save model settings"}
            except (TypeError, ValueError) as error:
                return 400, {"code": "bad_request", "message": str(error)}
        return 405, {"code": "method_not_allowed"}

    async def _route_roles(
        self,
        method: str,
        path: str,
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        service = self._roles
        if service is None:
            return 503, {"code": "roles_unavailable", "message": "agent runtime is not configured"}
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[2] != "roles":
            return 404, {"code": "not_found"}
        try:
            if len(parts) == 3:
                if method == "GET":
                    if not (
                        principal.has_scope(SCOPE_ROLES_READ)
                        or principal.has_scope(SCOPE_SESSIONS_READ)
                    ):
                        return self._forbidden_scope(principal, SCOPE_ROLES_READ)
                    return 200, {"roles": await service.list_roles()}
                if method == "POST":
                    if not principal.has_scope(SCOPE_ROLES_WRITE):
                        return self._forbidden_scope(principal, SCOPE_ROLES_WRITE)
                    return 201, await service.create(_json_body(body))
                return 405, {"code": "method_not_allowed"}
            role_id = parts[3]
            if len(parts) == 4:
                if method == "GET":
                    if not (
                        principal.has_scope(SCOPE_ROLES_READ)
                        or principal.has_scope(SCOPE_SESSIONS_READ)
                    ):
                        return self._forbidden_scope(principal, SCOPE_ROLES_READ)
                    return 200, await service.get_role(role_id)
                if method == "PUT":
                    if not principal.has_scope(SCOPE_ROLES_WRITE):
                        return self._forbidden_scope(principal, SCOPE_ROLES_WRITE)
                    return 200, await service.update(role_id, _json_body(body))
            return 405, {"code": "method_not_allowed"}
        except RoleApiError as error:
            return error.http_status, error.to_problem()
        except RoleStoreError as error:
            return 400, {"code": "role_rejected", "message": str(error)}
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_approvals(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        service = self._approvals
        if service is None:
            return 503, {
                "code": "approvals_unavailable",
                "message": "agent runtime is not configured",
            }
        if method == "POST":
            if not (
                principal.has_scope(SCOPE_APPROVAL) or principal.has_scope(SCOPE_APPROVAL_WRITE)
            ):
                return self._forbidden_scope(principal, SCOPE_APPROVAL_WRITE)
        elif not (
            principal.has_scope(SCOPE_APPROVAL)
            or principal.has_scope(SCOPE_APPROVAL_READ)
            or principal.has_scope(SCOPE_APPROVAL_WRITE)
        ):
            return self._forbidden_scope(principal, SCOPE_APPROVAL_READ)
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[2] != "approvals":
            return 404, {"code": "not_found"}
        try:
            if len(parts) == 3:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                status_values = query.get("status")
                status = status_values[0] if status_values else None
                return 200, {"approvals": await service.list(status=status)}
            approval_id = parts[3]
            if len(parts) == 4:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.get(approval_id)
            action = parts[4]
            if len(parts) != 5 or method != "POST":
                return 405, {"code": "method_not_allowed"}
            decided_by = principal.principal or principal.client_id
            if action == "approve":
                return 200, await service.approve(approval_id, principal=decided_by)
            if action == "deny":
                payload = _json_body(body) if body else {}
                reason = payload.get("reason", "")
                if not isinstance(reason, str):
                    raise ApprovalApiError("reason must be a string")
                return 200, await service.deny(
                    approval_id,
                    reason=reason,
                    principal=decided_by,
                )
            return 404, {"code": "not_found"}
        except ApprovalApiError as error:
            return error.http_status, error.to_problem()
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    def _forbidden_scope(
        self,
        principal: ClientToken,
        required: str,
    ) -> tuple[int, dict[str, object]]:
        return 403, {
            "code": "forbidden",
            "message": f"scope {required!r} is required",
            "scope": required,
            "principal": principal.principal,
        }

    async def _route_agents(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        service = self._agents
        if service is None:
            return 503, {"code": "agents_unavailable", "message": "agent runtime is not configured"}
        is_wait = method == "POST" and path.endswith("/wait")
        required_scope = SCOPE_AGENTS_READ if method == "GET" or is_wait else SCOPE_AGENTS_WRITE
        scope_error = self._require_scope(principal, required_scope)
        if scope_error is not None:
            return scope_error
        parts = [part for part in path.split("/") if part]
        # api / v1 / agents / {id} / {action}
        if len(parts) < 3 or parts[2] != "agents":
            return 404, {"code": "not_found"}
        try:
            if len(parts) == 3:
                if method == "GET":
                    project_values = query.get("project")
                    project = project_values[0] if project_values else None
                    return 200, {"agents": await service.list_agents(project=project)}
                if method == "POST":
                    payload = _json_body(body)
                    return 201, await service.create(payload)
                return 405, {"code": "method_not_allowed"}
            agent_id = parts[3]
            if len(parts) == 4:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.get(agent_id)
            action = parts[4]
            if len(parts) != 5:
                return 404, {"code": "not_found"}
            if action == "inbox" and method == "GET":
                return 200, await service.inbox(agent_id)
            if action == "send" and method == "POST":
                return 202, await service.send(agent_id, _json_body(body))
            if action == "wait" and method == "POST":
                payload = _json_body(body) if body else {}
                status, response = await service.wait(agent_id, payload)
                return status, response
            if action == "stop" and method == "POST":
                return 200, await service.stop(agent_id)
            return 405, {"code": "method_not_allowed"}
        except AgentApiError as error:
            return error.http_status, error.to_problem()
        except PolicyDeniedError as error:
            return 403, {"code": "policy_denied", "message": str(error)}
        except SessionNotFoundError as error:
            return 404, {"code": "session_not_found", "message": str(error)}
        except RoleNotFoundError as error:
            return 404, {"code": "role_not_found", "message": str(error)}
        except KeyError as error:
            return 404, {"code": "not_found", "message": str(error)}
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    def _require_scope(
        self,
        principal: ClientToken,
        required: str,
    ) -> tuple[int, dict[str, object]] | None:
        if principal.has_scope(required):
            return None
        return 403, {
            "code": "forbidden",
            "message": f"scope {required!r} is required",
            "scope": required,
            "principal": principal.principal,
        }

    def _forbidden_archive(
        self,
        principal: ClientToken,
        archive_id: object,
    ) -> tuple[int, dict[str, object]] | None:
        try:
            parsed = ArchiveId.parse(unquote(str(archive_id)))
        except (TypeError, ValueError):
            return None
        if principal.allows_archive(str(parsed)):
            return None
        return 403, {
            "code": "forbidden",
            "message": f"archive {str(parsed)!r} is not allowed for this token",
            "archive_id": str(parsed),
            "principal": principal.principal,
        }

    async def _route_session_topics(
        self,
        method: str,
        path: str,
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        required_scope = SCOPE_SESSIONS_READ if method == "GET" else SCOPE_SESSIONS_WRITE
        scope_error = self._require_scope(principal, required_scope)
        if scope_error is not None:
            return scope_error
        service = self._sessions
        if service is None:
            return 503, {
                "code": "sessions_unavailable",
                "message": "agent runtime is not configured",
            }
        session_archive = (
            self._archive_engine.archive_id if self._archive_engine is not None else None
        )
        if session_archive is not None:
            archive_error = self._forbidden_archive(principal, session_archive)
            if archive_error is not None:
                return archive_error
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[2] != "session-topics":
            return 404, {"code": "not_found"}
        try:
            if len(parts) == 3:
                if method == "GET":
                    return 200, await service.list_topics()
                if method == "POST":
                    return 201, await service.create_topic(_json_body(body))
                return 405, {"code": "method_not_allowed"}
            topic_id = unquote(parts[3])
            if len(parts) == 4:
                if method == "GET":
                    return 200, await service.get_topic(topic_id)
                if method == "PATCH":
                    return 200, await service.update_topic(
                        topic_id,
                        _json_body(body),
                    )
                if method == "DELETE":
                    return 200, await service.delete_topic(topic_id)
                return 405, {"code": "method_not_allowed"}
            if len(parts) == 5 and parts[4] == "pin":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.pin_topic(topic_id, payload)
            if len(parts) == 5 and parts[4] == "unpin":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.unpin_topic(topic_id)
            return 404, {"code": "not_found"}
        except SessionApiError as error:
            return error.http_status, error.to_problem()
        except SessionNotFoundError as error:
            return 404, {"code": "session_not_found", "message": str(error)}
        except KeyError as error:
            return 404, {"code": "not_found", "message": str(error)}
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_sessions(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[2] != "sessions":
            return 404, {"code": "not_found"}
        is_workspace = len(parts) >= 5 and parts[4] == "workspace"
        is_workspace_file = len(parts) == 6 and parts[4] == "workspace" and parts[5] == "file"
        is_workspace_move = len(parts) == 6 and parts[4] == "workspace" and parts[5] == "move"
        if is_workspace:
            if (is_workspace_file and method in {"PUT", "DELETE"}) or (
                is_workspace_move and method == "POST"
            ):
                required_scope = SCOPE_WORKSPACE_WRITE
            elif (
                method == "GET"
                or not (
                    principal.has_scope(SCOPE_WORKSPACE_READ)
                    or principal.has_scope(SCOPE_WORKSPACE_WRITE)
                )
                or principal.has_scope(SCOPE_WORKSPACE_READ)
            ):
                required_scope = SCOPE_WORKSPACE_READ
            else:
                required_scope = SCOPE_WORKSPACE_WRITE
        else:
            required_scope = SCOPE_SESSIONS_READ if method == "GET" else SCOPE_SESSIONS_WRITE
        scope_error = self._require_scope(principal, required_scope)
        if scope_error is not None:
            return scope_error
        service = self._sessions
        if service is None:
            return 503, {
                "code": "sessions_unavailable",
                "message": "agent runtime is not configured",
            }
        session_archive = (
            self._archive_engine.archive_id if self._archive_engine is not None else None
        )
        if session_archive is not None:
            archive_error = self._forbidden_archive(principal, session_archive)
            if archive_error is not None:
                return archive_error
        try:
            if len(parts) == 3:
                if method == "GET":
                    project_values = query.get("project")
                    role_values = query.get("role")
                    project = project_values[0] if project_values else None
                    role = role_values[0] if role_values else None
                    topic_values = query.get("topic")
                    topic: str | None = None
                    if topic_values:
                        if len(set(topic_values)) > 1:
                            raise SessionApiError("topic query parameter conflicts")
                        raw_topic = topic_values[0]
                        if not raw_topic or raw_topic != raw_topic.strip():
                            raise SessionApiError("topic must be a non-empty string or 'unsorted'")
                        topic = raw_topic
                    pinned_values = query.get("pinned")
                    pinned: bool | None = None
                    if pinned_values:
                        if len(set(pinned_values)) > 1:
                            raise SessionApiError("pinned query parameter conflicts")
                        raw_pinned = pinned_values[0].strip().lower()
                        if raw_pinned in {"1", "true", "yes", "on"}:
                            pinned = True
                        elif raw_pinned in {"0", "false", "no", "off"}:
                            pinned = False
                        else:
                            raise SessionApiError("pinned must be true or false")
                    return 200, {
                        "sessions": await service.list(
                            project=project,
                            role=role,
                            topic=topic,
                            pinned=pinned,
                        )
                    }
                if method == "POST":
                    return 201, await service.create(_json_body(body))
                return 405, {"code": "method_not_allowed"}
            session_id = parts[3]
            tail = parts[4:]
            if tail == ["topic"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.set_session_topic(
                    session_id,
                    _json_body(body),
                )
            if tail == ["pin"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                pin_payload = _json_body(body) if body else {}
                return 200, await service.pin_session(session_id, pin_payload)
            if tail == ["unpin"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.unpin_session(session_id)
            if tail == []:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                session = await service.get(session_id)
                participant_id = _query_participant_id(query)
                lease = await self._leases.status(session_id, participant_id)
                return 200, {**session, "lease": _lease_payload(lease)}
            if tail and tail[0] == "workspace":
                path_values = query.get("path")
                requested_path: object = path_values[0] if path_values else None
                if tail == ["workspace"]:
                    if method != "GET":
                        return 405, {"code": "method_not_allowed"}
                    return 200, await service.workspace_list(
                        session_id,
                        path=requested_path,
                    )
                if tail == ["workspace", "file"]:
                    if method == "GET":
                        return 200, await service.workspace_file(
                            session_id,
                            path=requested_path,
                        )
                    if method == "PUT":
                        write_payload = _json_body(body)
                        if requested_path is None:
                            raise SessionApiError(
                                "path query parameter is required",
                                code="invalid_path",
                                status=400,
                            )
                        return 200, await service.workspace_write_file(
                            session_id,
                            path=requested_path,
                            payload=write_payload,
                        )
                    if method == "DELETE":
                        return 200, await service.workspace_delete_file(
                            session_id,
                            path=requested_path,
                        )
                    return 405, {"code": "method_not_allowed"}
                if tail == ["workspace", "move"]:
                    if method != "POST":
                        return 405, {"code": "method_not_allowed"}
                    return 200, await service.workspace_move(
                        session_id,
                        _json_body(body),
                    )
                return 404, {"code": "not_found"}
            if tail == ["lease"]:
                return await self._route_lease(method, session_id, query, body)
            if tail == ["lease", "heartbeat"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return await self._heartbeat(session_id, body, query)
            if tail in (["history"], ["read"]):
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                participant_values = query.get("participant_id")
                participant_id = participant_values[0] if participant_values else None
                owner_values = query.get("owner")
                owner = owner_values[0] if owner_values else None
                return 200, await service.history(
                    session_id,
                    participant_id=participant_id,
                    owner=owner,
                )
            if tail == ["line"]:
                if method == "GET":
                    participant_values = query.get("participant_id")
                    participant_id = participant_values[0] if participant_values else None
                    owner_values = query.get("owner")
                    owner = owner_values[0] if owner_values else None
                    return 200, await service.line(
                        session_id,
                        participant_id=participant_id,
                        owner=owner,
                    )
                if method == "POST":
                    return 200, await service.set_line_tip(session_id, _json_body(body))
                return 405, {"code": "method_not_allowed"}
            if tail == ["range-summaries"]:
                if method == "GET":
                    return 200, await service.range_summaries(session_id)
                if method == "POST":
                    return 200, await service.summarize_range(session_id, _json_body(body))
                return 405, {"code": "method_not_allowed"}
            if tail == ["summaries"]:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                owner_values = query.get("owner")
                owner = owner_values[0] if owner_values else None
                return 200, await service.list_dyn_summaries(
                    session_id,
                    owner=owner,
                )
            if tail == ["summaries", "range"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.write_range_summary(
                    session_id,
                    _json_body(body),
                )
            if tail == ["compactions"]:
                if method == "GET":
                    owner_values = query.get("owner")
                    owner = owner_values[0] if owner_values else None
                    return 200, await service.list_compactions(
                        session_id,
                        owner=owner,
                    )
                if method == "POST":
                    return 201, await service.create_compaction(
                        session_id,
                        _json_body(body),
                    )
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 2 and tail[0] == "compactions":
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                owner_values = query.get("owner")
                owner = owner_values[0] if owner_values else None
                return 200, await service.get_compaction(
                    session_id,
                    tail[1],
                    owner=owner,
                )
            if tail == ["notes"]:
                if method == "GET":
                    owner_values = query.get("owner")
                    owner = owner_values[0] if owner_values else None
                    active_values = query.get("active_only")
                    active_only = _parse_query_bool(
                        active_values[0] if active_values else None,
                        "active_only",
                        default=True,
                    )
                    return 200, await service.list_notes(
                        session_id,
                        owner=owner,
                        active_only=active_only,
                    )
                if method == "POST":
                    return 201, await service.create_note(
                        session_id,
                        _json_body(body),
                    )
                return 405, {"code": "method_not_allowed"}
            if len(tail) >= 2 and tail[0] == "notes":
                note_id = tail[1]
                owner_values = query.get("owner")
                owner = owner_values[0] if owner_values else None
                if len(tail) == 2:
                    if method == "GET":
                        return 200, await service.get_note(
                            note_id,
                            owner=owner,
                            session_id=session_id,
                        )
                    if method == "PATCH":
                        return 200, await service.update_note(
                            note_id,
                            _json_body(body),
                            owner_query=owner,
                            session_id=session_id,
                        )
                    return 405, {"code": "method_not_allowed"}
                if len(tail) == 3 and tail[2] == "revise":
                    if method != "POST":
                        return 405, {"code": "method_not_allowed"}
                    return 201, await service.revise_note(
                        note_id,
                        _json_body(body),
                        owner_query=owner,
                        session_id=session_id,
                    )
                return 404, {"code": "not_found"}
            if tail == ["steps"]:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                turn_values = query.get("turn_id")
                turn_id = turn_values[0] if turn_values else None
                return 200, await service.steps(session_id, turn_id=turn_id)
            if tail in (["user-input"], ["user-inputs"], ["steps", "user-input"]):
                if method == "POST":
                    return 201, await service.append_user_input(
                        session_id,
                        payload=_json_body(body),
                    )
                if tail == ["user-inputs"] and method == "GET":
                    turn_values = query.get("turn_id")
                    turn_id = turn_values[0] if turn_values else None
                    return 200, await service.user_inputs(session_id, turn_id=turn_id)
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 3 and tail[0] == "turns" and tail[2] in {"user-input", "user-inputs"}:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 201, await service.append_user_input(
                    session_id,
                    tail[1],
                    _json_body(body),
                )
            if tail in (["invocations"], ["participants", "invocations"]):
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                await service.get(session_id)
                inv_service = self._participant_invoker
                if inv_service is None:
                    return 503, {
                        "code": "participant_invocations_unavailable",
                        "message": "participant invocations are not configured",
                    }
                status_values = query.get("status")
                try:
                    return 200, await inv_service.list_invocations(
                        session_id=session_id,
                        status=status_values[0] if status_values else None,
                    )
                except ValueError as error:
                    return 400, {"code": "bad_request", "message": str(error)}
            if tail == ["participants"]:
                if method == "GET":
                    implicit_values = query.get("include_implicit")
                    include_implicit = True
                    if implicit_values:
                        raw_value = implicit_values[0].strip().lower()
                        if raw_value in {"0", "false", "no", "off"}:
                            include_implicit = False
                        elif raw_value not in {"1", "true", "yes", "on"}:
                            raise SessionApiError("include_implicit must be boolean")
                    return 200, await service.list_participants(
                        session_id,
                        include_implicit=include_implicit,
                    )
                if method == "POST":
                    return 201, await service.add_participant(
                        session_id,
                        _json_body(body),
                    )
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 2 and tail[0] == "participants":
                participant_id = tail[1]
                if method == "GET":
                    return 200, await service.get_participant(session_id, participant_id)
                if method in {"PATCH", "PUT"}:
                    return 200, await service.update_participant(
                        session_id,
                        participant_id,
                        _json_body(body),
                        replace_all=method == "PUT",
                    )
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 2 and tail[0] == "invocations":
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                inv_service = self._participant_invoker
                if inv_service is None:
                    return 503, {
                        "code": "participant_invocations_unavailable",
                        "message": "participant invocations are not configured",
                    }
                item = await inv_service.get_invocation(tail[1])
                if item is None:
                    return 404, {"code": "invocation_not_found"}
                if item.get("session_id") != session_id:
                    return 404, {"code": "invocation_not_found"}
                return 200, item
            if tail == ["inbox"] or tail == ["messages", "inbox"]:
                if method == "GET":
                    status_values = query.get("status")
                    status_filter = status_values[0] if status_values else None
                    return 200, await service.list_inbox(session_id, status=status_filter)
                if method == "POST":
                    return 201, await service.queue_inbox(session_id, _json_body(body))
                if method == "DELETE":
                    delete_payload = _json_body(body) if body else {}
                    message_values = query.get("message_id")
                    message_id = delete_payload.get("message_id")
                    if message_id is None and message_values:
                        message_id = message_values[0]
                    if not isinstance(message_id, str) or not message_id.strip():
                        raise SessionApiError("message_id is required")
                    return 200, await service.cancel_inbox(session_id, message_id.strip())
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 2 and tail[0] == "inbox":
                message_id = tail[1]
                if method == "GET":
                    return 200, await service.get_inbox_item(session_id, message_id)
                if method == "DELETE":
                    return 200, await service.cancel_inbox(session_id, message_id)
                return 405, {"code": "method_not_allowed"}
            if len(tail) == 3 and tail[0] == "inbox" and tail[2] == "cancel":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.cancel_inbox(session_id, tail[1])
            if tail == ["messages", "queue"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 201, await service.queue_inbox(session_id, _json_body(body))
            if tail == ["messages"]:
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.send(session_id, _json_body(body))
            if len(tail) == 3 and tail[0] in {"turns", "messages"} and tail[2] == "regenerate":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.regenerate(
                    session_id,
                    tail[1],
                    _json_body(body) if body else {},
                )
            if tail and tail[0] == "shell-jobs":
                return await self._route_shell_jobs(
                    method,
                    session_id,
                    tail[1:],
                    query,
                    body,
                    service,
                )
            return 404, {"code": "not_found"}
        except SessionApiError as error:
            return error.http_status, error.to_problem()
        except ParticipantNotFoundError as error:
            return 404, {"code": "participant_not_found", "message": str(error)}
        except ParticipantDisabledError as error:
            return 403, {"code": "participant_disabled", "message": str(error)}
        except ParticipantNotAgentError as error:
            return 400, {"code": "participant_not_agent", "message": str(error)}
        except ApprovalRequiredError as error:
            payload: dict[str, object] = {
                "code": "approval_required",
                "message": str(error),
            }
            if error.approval_id is not None:
                payload["approval_id"] = error.approval_id
            return 409, payload
        except SessionBusyError as error:
            return 409, {"code": "session_busy", "message": str(error)}
        except SessionExistsError as error:
            return 409, {"code": "session_exists", "message": str(error)}
        except LeaseMismatchError as error:
            return 409, {"code": "lease_lost", "message": str(error)}
        except BudgetExceededError as error:
            return 409, {"code": "budget_exceeded", "message": str(error)}
        except PolicyDeniedError as error:
            return 403, {"code": "policy_denied", "message": str(error)}
        except (SessionNotFoundError, UnknownSessionError) as error:
            return 404, {"code": "session_not_found", "message": str(error)}
        except RoleNotFoundError as error:
            return 404, {"code": "role_not_found", "message": str(error)}
        except KeyError as error:
            return 404, {"code": "not_found", "message": str(error)}
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_archives(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[:3] != ["api", "v1", "archives"]:
            return 404, {"code": "not_found"}
        read_only_action = (
            (len(parts) == 4 and parts[3] == "query")
            or (
                len(parts) == 6
                and parts[4] in {"search", "query"}
                and parts[5] in {"text", "hybrid"}
            )
            or (len(parts) == 5 and parts[4] in {"similar", "similarity"})
            or (len(parts) == 7 and parts[4] == "entities" and parts[6] in {"parents", "graph"})
        )
        required_scope = (
            SCOPE_ARCHIVE_READ if method == "GET" or read_only_action else SCOPE_ARCHIVE_WRITE
        )
        scope_error = self._require_scope(principal, required_scope)
        if scope_error is not None:
            return scope_error
        service = self._archives_service
        if service is None:
            return 503, {
                "code": "archives_unavailable",
                "message": "archive catalog is not configured",
            }
        expected_values = query.get("expected_rev")
        expected_rev_query = expected_values[0] if expected_values else None
        try:
            if len(parts) == 3:
                if method == "GET":
                    return 200, await service.list_archives(
                        query,
                        allowed_archive_ids=principal.archive_ids,
                    )
                if method == "POST":
                    create_payload = _json_body(body)
                    raw_archive_id = create_payload.get(
                        "archive_id",
                        create_payload.get("id"),
                    )
                    if isinstance(raw_archive_id, str):
                        archive_error = self._forbidden_archive(
                            principal,
                            raw_archive_id,
                        )
                        if archive_error is not None:
                            return archive_error
                    return 201, await service.create_archive(create_payload)
                return 405, {"code": "method_not_allowed"}
            if len(parts) >= 4 and parts[3] not in {"import", "query"}:
                archive_error = self._forbidden_archive(principal, parts[3])
                if archive_error is not None:
                    return archive_error
            if len(parts) == 4 and parts[3] == "query":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.cross_archive_query(
                    _json_body(body),
                    allowed_archive_ids=principal.archive_ids,
                )
            if len(parts) == 4 and parts[3] == "import":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                target_values: list[str] = []
                for key in ("target_archive_id", "archive_id", "target"):
                    values = query.get(key)
                    if values:
                        target_values.extend(values)
                if len(set(target_values)) > 1:
                    return 400, {
                        "code": "bad_request",
                        "message": "conflicting target archive_id query parameters",
                    }
                target_query = target_values[0] if target_values else None
                return 201, await service.import_archive(
                    payload,
                    target_query=target_query,
                    principal=principal,
                )
            archive_id = parts[3]
            if len(parts) == 4:
                if method == "GET":
                    return 200, await service.get_archive(archive_id)
                if method in {"PATCH", "PUT"}:
                    payload = _json_body(body) if body else {}
                    return 200, await service.update_archive(
                        archive_id,
                        payload,
                        expected_rev_query=expected_rev_query,
                    )
                if method == "DELETE":
                    payload = _json_body(body) if body else {}
                    return 200, await service.delete_archive(
                        archive_id,
                        payload,
                        expected_rev_query=expected_rev_query,
                    )
                return 405, {"code": "method_not_allowed"}
            if len(parts) == 6 and parts[4] in {"search", "query"} and parts[5] == "text":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.search_text(
                    parts[3],
                    _json_body(body) if body else {},
                )
            if len(parts) == 6 and parts[4] in {"search", "query"} and parts[5] == "hybrid":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.hybrid_search(
                    parts[3],
                    _json_body(body) if body else {},
                )
            if len(parts) == 6 and parts[4] == "stats" and parts[5] == "refresh":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.refresh_stats(
                    parts[3],
                    payload,
                    expected_rev_query=expected_rev_query,
                )
            if len(parts) == 6 and parts[4] == "entities":
                if method != "DELETE":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.delete_entity(
                    parts[3],
                    parts[5],
                    payload,
                    expected_rev_query=expected_rev_query,
                )
            if len(parts) == 7 and parts[4] == "entities" and parts[6] in {"parents", "graph"}:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                return 200, await service.entity_graph(
                    parts[3],
                    parts[5],
                    allowed_archive_ids=principal.archive_ids,
                )
            if len(parts) == 7 and parts[4] == "entities" and parts[6] == "embed":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.embed_entity(
                    parts[3],
                    parts[5],
                    payload,
                    expected_rev_query=expected_rev_query,
                )
            if len(parts) == 7 and parts[4] == "entities" and parts[6] == "purge":
                if method != "DELETE":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.purge_entity(
                    parts[3],
                    parts[5],
                    payload,
                    expected_rev_query=expected_rev_query,
                )
            if len(parts) == 7 and parts[4] == "entities" and parts[6] == "restore":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await service.restore_entity(
                    parts[3],
                    parts[5],
                    payload,
                    expected_rev_query=expected_rev_query,
                )
            if len(parts) == 5:
                action = parts[4]
                if action == "export":
                    if method != "GET":
                        return 405, {"code": "method_not_allowed"}
                    return 200, await service.export_archive(archive_id)
                if action == "restore":
                    if method != "POST":
                        return 405, {"code": "method_not_allowed"}
                    payload = _json_body(body) if body else {}
                    return 200, await service.restore_archive(
                        archive_id,
                        payload,
                        expected_rev_query=expected_rev_query,
                    )
                if action == "stats":
                    if method not in {"PATCH", "PUT"}:
                        return 405, {"code": "method_not_allowed"}
                    payload = _json_body(body) if body else {}
                    return 200, await service.update_stats(
                        archive_id,
                        payload,
                        expected_rev_query=expected_rev_query,
                    )
                if action == "entities":
                    if method != "GET":
                        return 405, {"code": "method_not_allowed"}
                    return 200, await service.list_archive_entities(
                        archive_id,
                        query,
                    )
                if action in {"similar", "similarity"}:
                    if method != "POST":
                        return 405, {"code": "method_not_allowed"}
                    return 200, await service.similar_archive(
                        archive_id,
                        _json_body(body),
                    )
                return 404, {"code": "not_found"}
            return 404, {"code": "not_found"}
        except ArchiveCatalogApiError as error:
            return error.http_status, error.to_problem()
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_notes(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        required_scope = SCOPE_SESSIONS_READ if method == "GET" else SCOPE_SESSIONS_WRITE
        scope_error = self._require_scope(principal, required_scope)
        if scope_error is not None:
            return scope_error
        service = self._sessions
        if service is None:
            return 503, {
                "code": "sessions_unavailable",
                "message": "agent runtime is not configured",
            }
        parts = [part for part in path.split("/") if part]
        if len(parts) < 4 or parts[0] != "api" or parts[1] != "v1" or parts[2] != "notes":
            return 404, {"code": "not_found"}
        note_id = parts[3]
        owner_values = query.get("owner")
        owner = owner_values[0] if owner_values else None
        try:
            if len(parts) == 4:
                if method == "GET":
                    return 200, await service.get_note(note_id, owner=owner)
                if method == "PATCH":
                    return 200, await service.update_note(
                        note_id,
                        _json_body(body),
                        owner_query=owner,
                    )
                return 405, {"code": "method_not_allowed"}
            if len(parts) == 5 and parts[4] == "revise":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 201, await service.revise_note(
                    note_id,
                    _json_body(body),
                    owner_query=owner,
                )
            return 404, {"code": "not_found"}
        except SessionApiError as error:
            return error.http_status, error.to_problem()
        except SessionNotFoundError as error:
            return 404, {"code": "session_not_found", "message": str(error)}
        except KeyError as error:
            return 404, {"code": "note_not_found", "message": str(error)}
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_shell_jobs(
        self,
        method: str,
        session_id: str,
        tail: list[str],
        query: dict[str, list[str]],
        body: bytes,
        session_service: SessionServiceApi,
    ) -> tuple[int, dict[str, object]]:
        if self._shell_job_service is None:
            return 503, {
                "code": "shell_jobs_unavailable",
                "message": "shell jobs are not configured",
            }
        session_payload = await session_service.get(session_id)
        session_cwd = session_payload.get("cwd")
        if not isinstance(session_cwd, str) or not session_cwd.strip():
            return 409, {
                "code": "session_workspace_unavailable",
                "message": "shell jobs require a session workspace cwd",
            }
        try:
            if not tail:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                status_values = query.get("status")
                status = status_values[0] if status_values else None
                return 200, self._shell_job_service.list(
                    session_id,
                    query,
                    status=status,
                )
            if len(tail) == 1:
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                return 200, self._shell_job_service.get(
                    session_id,
                    query,
                    job_id=tail[0],
                )
            if len(tail) == 2 and tail[1] == "output":
                if method != "GET":
                    return 405, {"code": "method_not_allowed"}
                offset_values = query.get("offset")
                limit_values = query.get("limit")
                return 200, self._shell_job_service.output(
                    session_id,
                    query,
                    job_id=tail[0],
                    offset_raw=offset_values[0] if offset_values else None,
                    limit_raw=limit_values[0] if limit_values else None,
                )
            if len(tail) == 2 and tail[1] == "kill":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                return 200, await self._shell_job_service.kill(
                    session_id,
                    query,
                    job_id=tail[0],
                )
            if len(tail) == 2 and tail[1] == "input":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await self._shell_job_service.input(
                    session_id,
                    query,
                    job_id=tail[0],
                    payload=payload,
                )
            if len(tail) == 2 and tail[1] == "resize":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await self._shell_job_service.resize(
                    session_id,
                    query,
                    job_id=tail[0],
                    payload=payload,
                )
            if len(tail) == 2 and tail[1] == "termios":
                if method != "POST":
                    return 405, {"code": "method_not_allowed"}
                payload = _json_body(body) if body else {}
                return 200, await self._shell_job_service.termios(
                    session_id,
                    query,
                    job_id=tail[0],
                    payload=payload,
                )
            return 404, {"code": "not_found"}
        except ShellJobApiError as error:
            return error.http_status, error.to_problem()

    async def _route_shell_job_input_global(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        principal: ClientToken,
    ) -> tuple[int, dict[str, object]]:
        parts = [part for part in path.split("/") if part]
        if (
            len(parts) != 6
            or parts[:4] != ["api", "v1", "shell", "jobs"]
            or parts[5] not in {"input", "resize", "termios"}
        ):
            return 404, {"code": "not_found"}
        if method != "POST":
            return 405, {"code": "method_not_allowed"}
        scope_error = self._require_scope(principal, SCOPE_SESSIONS_WRITE)
        if scope_error is not None:
            return scope_error
        if self._shell_job_service is None:
            return 503, {
                "code": "shell_jobs_unavailable",
                "message": "shell jobs are not configured",
            }
        session_archive = (
            self._archive_engine.archive_id if self._archive_engine is not None else None
        )
        if session_archive is not None:
            archive_error = self._forbidden_archive(principal, session_archive)
            if archive_error is not None:
                return archive_error
        action = parts[5]
        try:
            payload = _json_body(body) if body else {}
            if action == "input":
                return 200, await self._shell_job_service.input_by_job_id(
                    query,
                    job_id=parts[4],
                    payload=payload,
                )
            if action == "resize":
                return 200, await self._shell_job_service.resize_by_job_id(
                    query,
                    job_id=parts[4],
                    payload=payload,
                )
            return 200, await self._shell_job_service.termios_by_job_id(
                query,
                job_id=parts[4],
                payload=payload,
            )
        except ShellJobApiError as error:
            return error.http_status, error.to_problem()
        except (TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}

    async def _route_lease(
        self,
        method: str,
        session_id: str,
        query: dict[str, list[str]],
        body: bytes,
    ) -> tuple[int, dict[str, object]]:
        if method == "GET":
            try:
                participant_id = _query_participant_id(query)
                lease = await self._leases.status(session_id, participant_id)
            except ValueError as error:
                return 400, {"code": "bad_request", "message": str(error)}
            return 200, {
                "session_id": session_id,
                "participant_id": lease.participant_id if lease is not None else participant_id,
                "lease": _lease_payload(lease),
            }
        if method == "POST":
            return await self._acquire(session_id, body, query)
        if method == "DELETE":
            return await self._release(session_id, query)
        return 405, {"code": "method_not_allowed"}

    async def _acquire(
        self,
        session_id: str,
        body: bytes,
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, object]]:
        try:
            payload = _json_body(body)
            participant_id = _merge_participant_id(payload, query)
            lease = await self._leases.acquire(
                session_id,
                str(payload["owner_id"]),
                owner=str(payload.get("owner", "client")),
                ttl_seconds=_optional_float(payload.get("ttl_seconds")),
                participant_id=participant_id,
            )
        except LeaseError as error:
            return error.http_status, error.to_problem()
        except (KeyError, TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}
        return 201, {
            "participant_id": lease.participant_id,
            "lease": _lease_payload(lease),
        }

    async def _heartbeat(
        self,
        session_id: str,
        body: bytes,
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, object]]:
        try:
            payload = _json_body(body) if body else {}
            participant_id = _merge_participant_id(payload, query)
            lease = await self._leases.heartbeat(
                session_id,
                str(payload["lease_id"]),
                ttl_seconds=_optional_float(payload.get("ttl_seconds")),
                participant_id=participant_id,
            )
        except LeaseError as error:
            return error.http_status, error.to_problem()
        except (KeyError, TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}
        return 200, {
            "participant_id": lease.participant_id,
            "lease": _lease_payload(lease),
        }

    async def _release(
        self,
        session_id: str,
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, object]]:
        values = query.get("lease_id", [])
        if not values or not values[0].strip():
            return 400, {"code": "bad_request", "message": "lease_id is required"}
        try:
            participant_id = _query_participant_id(query)
            actual_participant = participant_id
            if participant_id is None:
                for active in await self._leases.active_leases():
                    if active.session_id == session_id and active.lease_id == values[0]:
                        actual_participant = active.participant_id
                        break
            released = await self._leases.release(
                session_id,
                values[0],
                participant_id=participant_id,
            )
        except LeaseError as error:
            return error.http_status, error.to_problem()
        except ValueError as error:
            return 400, {"code": "bad_request", "message": str(error)}
        return 200, {
            "released": released,
            "session_id": session_id,
            "lease_id": values[0],
            "participant_id": actual_participant if released else participant_id,
        }


def _blob_metadata(*, enabled: bool, max_blob_bytes: int) -> dict[str, object]:
    return {
        "enabled": enabled,
        "max_blob_bytes": max_blob_bytes,
        "stats": True,
        "gc": True,
        "gc_default_dry_run": True,
        "gc_requires_scope": SCOPE_BLOBS_WRITE,
        "gc_admin_scope": SCOPE_BLOBS_ADMIN,
    }


def _has_blob_admin(auth: ClientToken) -> bool:
    return auth.has_scope(SCOPE_BLOBS_ADMIN) or auth.has_scope("admin") or auth.has_scope("*")


def _has_blob_read(auth: ClientToken) -> bool:
    return auth.has_scope(SCOPE_BLOBS_READ) or _has_blob_admin(auth)


def _has_blob_gc_scope(auth: ClientToken) -> bool:
    return auth.has_scope(SCOPE_BLOBS_WRITE) or _has_blob_admin(auth)


def _parse_query_bool(raw: str | None, name: str, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    text = raw.strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise SessionApiError(f"{name} must be boolean")


def _json_body(body: bytes) -> dict[str, object]:
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JSON object expected")
    return value


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ValueError("number expected")


def _query_participant_id(query: Mapping[str, list[str]]) -> str | None:
    values = query.get("participant_id")
    if not values:
        return None
    if len(set(values)) > 1:
        raise ValueError("participant_id query parameter conflicts")
    value: str = values[0]
    if not value or value != value.strip() or any(char.isspace() for char in value):
        raise ValueError("participant_id must be a non-empty string without whitespace")
    return value


def _merge_participant_id(
    payload: Mapping[str, object],
    query: Mapping[str, list[str]],
) -> str | None:
    query_participant = _query_participant_id(query)
    body_participant: object = payload.get("participant_id")
    if body_participant is not None:
        if not isinstance(body_participant, str):
            raise ValueError("participant_id must be a non-empty string or None")
        if (
            not body_participant
            or body_participant != body_participant.strip()
            or any(char.isspace() for char in body_participant)
        ):
            raise ValueError("participant_id must be a non-empty string without whitespace")
    if (
        body_participant is not None
        and query_participant is not None
        and body_participant != query_participant
    ):
        raise ValueError("participant_id body and query disagree")
    if body_participant is not None:
        assert isinstance(body_participant, str)
        return body_participant
    return query_participant


def _lease_payload(lease: SessionLease | None) -> dict[str, object] | None:
    if lease is None:
        return None
    return asdict(lease)


__all__ = ["API_HEADER", "API_VERSION", "RuntimeApi"]
