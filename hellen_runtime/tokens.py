"""Per-client bearer tokens and runtime scopes."""

from __future__ import annotations

import hmac
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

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
    }
)


@dataclass(frozen=True, slots=True)
class ClientToken:
    """Идентичность клиента и его scopes; сам secret в объекте не хранится."""

    client_id: str
    principal: str
    scopes: frozenset[str] = field(default_factory=frozenset)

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

    def has_scope(self, required: str) -> bool:
        return "*" in self.scopes or required in self.scopes


class RuntimeTokenRegistry:
    """Master token + explicit per-client tokens, in memory.

    Master token is retained for shell/backward compatibility and resolves to
    full runtime scopes. Client token secrets are never included in repr/logs.
    """

    def __init__(
        self,
        master_token: str,
        clients: Mapping[str, ClientToken] | Iterable[tuple[str, ClientToken]] | None = None,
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

    def register(self, token: str, client: ClientToken) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("client token must be non-empty")
        if not isinstance(client, ClientToken):
            raise ValueError("client must be ClientToken")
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
    "SCOPE_BLOBS_READ",
    "SCOPE_BLOBS_WRITE",
    "SCOPE_ROLES_READ",
    "SCOPE_ROLES_WRITE",
    "SCOPE_SESSIONS_READ",
    "SCOPE_SESSIONS_WRITE",
    "SCOPE_WORKSPACE_READ",
    "SCOPE_WORKSPACE_WRITE",
]
