"""Per-client bearer tokens and runtime scopes."""

from __future__ import annotations

import hmac
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from hellen_agora.psi.contracts.beta import ArchiveId, is_reserved_archive_id

SCOPE_SESSIONS_READ = "sessions.read"
SCOPE_SESSIONS_WRITE = "sessions.write"
SCOPE_WORKSPACE_READ = "workspace.read"
SCOPE_WORKSPACE_WRITE = "workspace.write"
SCOPE_AGENTS_READ = "agents.read"
SCOPE_AGENTS_WRITE = "agents.write"
SCOPE_APPROVAL = "approval"
SCOPE_APPROVAL_READ = "approval.read"
SCOPE_APPROVAL_WRITE = "approval.write"
SCOPE_EVENTS_READ = "events.read"
SCOPE_ARCHIVE_READ = "archive.read"
SCOPE_ARCHIVE_WRITE = "archive.write"
SCOPE_ROLES_READ = "roles.read"
SCOPE_ROLES_WRITE = "roles.write"
SCOPE_MODEL_READ = "model.read"
SCOPE_MODEL_WRITE = "model.write"
SCOPE_SETTINGS_READ = "settings.read"
SCOPE_SETTINGS_WRITE = "settings.write"
SCOPE_BLOBS_READ = "blobs.read"
SCOPE_BLOBS_WRITE = "blobs.write"
SCOPE_BLOBS_ADMIN = "blobs.admin"
SCOPE_SHELL_EXEC = "shell.exec"
SCOPE_SHELL_JOBS = "shell.jobs"
ALL_SCOPES = frozenset(
    {
        SCOPE_SESSIONS_READ,
        SCOPE_SESSIONS_WRITE,
        SCOPE_WORKSPACE_READ,
        SCOPE_WORKSPACE_WRITE,
        SCOPE_AGENTS_READ,
        SCOPE_AGENTS_WRITE,
        SCOPE_APPROVAL,
        SCOPE_APPROVAL_READ,
        SCOPE_APPROVAL_WRITE,
        SCOPE_EVENTS_READ,
        SCOPE_ARCHIVE_READ,
        SCOPE_ARCHIVE_WRITE,
        SCOPE_ROLES_READ,
        SCOPE_ROLES_WRITE,
        SCOPE_MODEL_READ,
        SCOPE_MODEL_WRITE,
        SCOPE_SETTINGS_READ,
        SCOPE_SETTINGS_WRITE,
        SCOPE_BLOBS_READ,
        SCOPE_BLOBS_WRITE,
        SCOPE_BLOBS_ADMIN,
        SCOPE_SHELL_EXEC,
        SCOPE_SHELL_JOBS,
    }
)


_ARCHIVE_IDS_UNSET = object()


def _normalize_archive_ids(value: object) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("archive_ids must be a collection of archive ids or None")
    if not isinstance(value, Iterable):
        raise ValueError("archive_ids must be a collection of archive ids or None")
    normalized: set[str] = set()
    for item in value:
        if not isinstance(item, (str, ArchiveId)):
            raise ValueError("archive_ids items must be archive id strings")
        try:
            parsed = ArchiveId.parse(item)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid archive_id in archive_ids: {error}") from error
        normalized.add(str(parsed))
    return frozenset(normalized)


@dataclass(frozen=True, slots=True)
class ClientToken:
    """Идентичность клиента, scopes и optional archive allowlist."""

    client_id: str
    principal: str
    scopes: frozenset[str] = field(default_factory=frozenset)
    archive_ids: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not self.client_id.strip():
            raise ValueError("client_id must be non-empty")
        if not self.principal.strip():
            raise ValueError("principal must be non-empty")
        if isinstance(self.scopes, str):
            raise ValueError("scopes must be a collection, not a string")
        normalized = frozenset(str(scope).strip() for scope in self.scopes)
        if any(not scope for scope in normalized):
            raise ValueError("scope must be non-empty")
        object.__setattr__(self, "scopes", normalized)
        object.__setattr__(self, "archive_ids", _normalize_archive_ids(self.archive_ids))

    @property
    def archives(self) -> frozenset[str] | None:
        """Alias for archive_ids (config compatibility)."""
        return self.archive_ids

    def has_scope(self, required: str) -> bool:
        return "*" in self.scopes or required in self.scopes

    def allows_archive(self, archive_id: ArchiveId | str) -> bool:
        try:
            parsed = ArchiveId.parse(archive_id)
        except (TypeError, ValueError):
            return False
        if self.archive_ids is None:
            return True
        if is_reserved_archive_id(parsed):
            return False
        return str(parsed) in self.archive_ids

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ClientToken:
        if not isinstance(data, Mapping):
            raise ValueError("client token config must be a mapping")
        allowed_keys = {"client_id", "principal", "scopes", "archive_ids", "archives"}
        unknown = set(data) - allowed_keys
        if unknown:
            raise ValueError(f"unknown client token config fields: {sorted(unknown)}")
        client_id = data.get("client_id")
        principal = data.get("principal")
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id must be a non-empty string")
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("principal must be a non-empty string")
        raw_scopes = data.get("scopes", ())
        if isinstance(raw_scopes, (str, bytes, bytearray)):
            raise ValueError("scopes must be a collection, not a string")
        if not isinstance(raw_scopes, Iterable):
            raise ValueError("scopes must be a collection")
        raw_archive_ids: object = data.get("archive_ids", _ARCHIVE_IDS_UNSET)
        if "archives" in data:
            archives_value = data["archives"]
            if raw_archive_ids is _ARCHIVE_IDS_UNSET:
                raw_archive_ids = archives_value
            elif _normalize_archive_ids(raw_archive_ids) != _normalize_archive_ids(archives_value):
                raise ValueError("conflicting archive_ids/archives")
        if raw_archive_ids is _ARCHIVE_IDS_UNSET:
            raw_archive_ids = None
        return cls(
            client_id=client_id,
            principal=principal,
            scopes=frozenset(str(scope) for scope in raw_scopes),
            archive_ids=raw_archive_ids,  # type: ignore[arg-type]
        )

    from_dict = from_mapping


def coerce_client_token(value: ClientToken | Mapping[str, Any] | object) -> ClientToken:
    if isinstance(value, ClientToken):
        return value
    if isinstance(value, Mapping):
        return ClientToken.from_mapping(value)
    raise ValueError("client token must be ClientToken or mapping")


def client_token_from_mapping(data: Mapping[str, Any]) -> ClientToken:
    return ClientToken.from_mapping(data)


def parse_client_token(data: Mapping[str, Any]) -> ClientToken:
    return ClientToken.from_mapping(data)


class RuntimeTokenRegistry:
    """Master token + explicit per-client tokens, in memory.

    Master token is retained for shell/backward compatibility and resolves to
    full runtime scopes. Client token secrets are never included in repr/logs.
    """

    def __init__(
        self,
        master_token: str,
        clients: (
            Mapping[str, ClientToken | Mapping[str, Any]]
            | Iterable[tuple[str, ClientToken | Mapping[str, Any]]]
            | None
        ) = None,
    ) -> None:
        if not master_token.strip():
            raise ValueError("master token must be non-empty")
        self._master_token = master_token
        self._clients: dict[str, ClientToken] = {}
        if clients is not None:
            items = clients.items() if isinstance(clients, Mapping) else clients
            for token, client in items:
                self.register(token, client)
        self._master = ClientToken(
            client_id="master",
            principal="master",
            scopes=ALL_SCOPES,
        )

    @property
    def master_token(self) -> str:
        return self._master_token

    @property
    def master(self) -> ClientToken:
        return self._master

    def register(
        self,
        token: str,
        client: ClientToken | Mapping[str, Any],
    ) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("client token must be non-empty")
        client = coerce_client_token(client)
        if hmac.compare_digest(token, self._master_token):
            raise ValueError("client token must not equal master token")
        if token in self._clients:
            raise ValueError("client token already registered")
        self._clients[token] = client

    def resolve(self, token: str) -> ClientToken | None:
        if not token:
            return None
        if hmac.compare_digest(token, self._master_token):
            return self._master
        for candidate, client in self._clients.items():
            if hmac.compare_digest(token, candidate):
                return client
        return None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def __repr__(self) -> str:
        return f"RuntimeTokenRegistry(clients={len(self._clients)}, master=redacted)"


__all__ = [
    "ALL_SCOPES",
    "ClientToken",
    "RuntimeTokenRegistry",
    "client_token_from_mapping",
    "coerce_client_token",
    "parse_client_token",
    "SCOPE_AGENTS_READ",
    "SCOPE_AGENTS_WRITE",
    "SCOPE_APPROVAL",
    "SCOPE_ARCHIVE_READ",
    "SCOPE_ARCHIVE_WRITE",
    "SCOPE_APPROVAL_READ",
    "SCOPE_APPROVAL_WRITE",
    "SCOPE_EVENTS_READ",
    "SCOPE_MODEL_READ",
    "SCOPE_MODEL_WRITE",
    "SCOPE_SETTINGS_READ",
    "SCOPE_SETTINGS_WRITE",
    "SCOPE_BLOBS_ADMIN",
    "SCOPE_SHELL_EXEC",
    "SCOPE_SHELL_JOBS",
    "SCOPE_BLOBS_READ",
    "SCOPE_BLOBS_WRITE",
    "SCOPE_ROLES_READ",
    "SCOPE_ROLES_WRITE",
    "SCOPE_SESSIONS_READ",
    "SCOPE_SESSIONS_WRITE",
    "SCOPE_WORKSPACE_READ",
    "SCOPE_WORKSPACE_WRITE",
]
