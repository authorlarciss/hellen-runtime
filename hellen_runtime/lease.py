"""Runtime-owned session lease manager.

Lease защищает один активный цикл на сессию; это orchestration lock,
не замена storage CAS/append-only.
"""

from __future__ import annotations

import asyncio
import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass

LEASE_OWNERS = frozenset({"client", "agent", "runtime"})


class LeaseError(Exception):
    """Базовая ошибка lease с HTTP-совместимыми полями."""

    code = "lease_error"
    http_status = 409

    def __init__(
        self,
        message: str,
        *,
        session_id: str | None = None,
        lease_id: str | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.session_id = session_id
        self.lease_id = lease_id
        self.retry_after = retry_after

    def to_problem(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "code": self.code,
            "message": str(self),
            "session_id": self.session_id,
            "lease_id": self.lease_id,
        }
        if self.retry_after is not None:
            payload["retry_after"] = self.retry_after
        return payload


class SessionBusyError(LeaseError):
    """Сессия уже удерживается другим активным lease."""

    code = "session_busy"
    http_status = 409


class LeaseLostError(LeaseError):
    """Lease потерян/истёк/не совпадает."""

    code = "lease_lost"
    http_status = 409


@dataclass(frozen=True, slots=True)
class SessionLease:
    """Активный lease сессии."""

    session_id: str
    lease_id: str
    owner: str
    owner_id: str
    acquired_at: float
    heartbeat_at: float
    expires_at: float
    ttl_seconds: float


class SessionLeaseManager:
    """Acquire/heartbeat/release для session lock.

    Все методы async и сериализованы внутренним asyncio.Lock. Менеджер
    должен вызываться из одного runtime event loop.
    """

    def __init__(
        self,
        *,
        default_ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")
        self._default_ttl_seconds = float(default_ttl_seconds)
        self._clock = clock
        self._lock = asyncio.Lock()
        self._by_session: dict[str, SessionLease] = {}
        self._by_id: dict[str, SessionLease] = {}

    @property
    def default_ttl_seconds(self) -> float:
        return self._default_ttl_seconds

    def _purge_expired(self, now: float) -> None:
        expired = [lease for lease in self._by_session.values() if lease.expires_at <= now]
        for lease in expired:
            self._by_session.pop(lease.session_id, None)
            self._by_id.pop(lease.lease_id, None)

    def _require_lease(self, session_id: str, lease_id: str, now: float) -> SessionLease:
        lease = self._by_session.get(session_id)
        if lease is None or lease.lease_id != lease_id or lease.expires_at <= now:
            if lease is not None and lease.expires_at <= now:
                self._purge_expired(now)
            raise LeaseLostError(
                f"lease is not active for session {session_id!r}",
                session_id=session_id,
                lease_id=lease_id,
            )
        return lease

    async def acquire(
        self,
        session_id: str,
        owner_id: str,
        *,
        owner: str = "runtime",
        ttl_seconds: float | None = None,
    ) -> SessionLease:
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        if owner not in LEASE_OWNERS:
            raise ValueError(f"unknown lease owner: {owner!r}")
        ttl = self._default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")

        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            existing = self._by_session.get(session_id)
            if existing is not None:
                retry_after = max(1, math.ceil(existing.expires_at - now))
                raise SessionBusyError(
                    f"session {session_id!r} is busy",
                    session_id=session_id,
                    lease_id=existing.lease_id,
                    retry_after=retry_after,
                )
            lease = SessionLease(
                session_id=session_id,
                lease_id=secrets.token_urlsafe(16),
                owner=owner,
                owner_id=owner_id,
                acquired_at=now,
                heartbeat_at=now,
                expires_at=now + ttl,
                ttl_seconds=ttl,
            )
            self._by_session[session_id] = lease
            self._by_id[lease.lease_id] = lease
            return lease

    async def heartbeat(
        self,
        session_id: str,
        lease_id: str,
        *,
        ttl_seconds: float | None = None,
    ) -> SessionLease:
        ttl = self._default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        async with self._lock:
            now = self._clock()
            lease = self._require_lease(session_id, lease_id, now)
            updated = SessionLease(
                session_id=lease.session_id,
                lease_id=lease.lease_id,
                owner=lease.owner,
                owner_id=lease.owner_id,
                acquired_at=lease.acquired_at,
                heartbeat_at=now,
                expires_at=now + ttl,
                ttl_seconds=ttl,
            )
            self._by_session[session_id] = updated
            self._by_id[updated.lease_id] = updated
            return updated

    async def release(
        self,
        session_id: str,
        lease_id: str,
        *,
        require_active: bool = True,
    ) -> bool:
        async with self._lock:
            now = self._clock()
            lease = self._by_session.get(session_id)
            if lease is None or lease.lease_id != lease_id or lease.expires_at <= now:
                if lease is not None and lease.expires_at <= now:
                    self._purge_expired(now)
                if require_active:
                    raise LeaseLostError(
                        f"lease is not active for session {session_id!r}",
                        session_id=session_id,
                        lease_id=lease_id,
                    )
                return False
            self._by_session.pop(session_id, None)
            self._by_id.pop(lease_id, None)
            return True

    async def status(self, session_id: str) -> SessionLease | None:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            return self._by_session.get(session_id)

    async def active_leases(self) -> tuple[SessionLease, ...]:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            return tuple(self._by_session.values())


__all__ = [
    "LEASE_OWNERS",
    "LeaseError",
    "LeaseLostError",
    "SessionBusyError",
    "SessionLease",
    "SessionLeaseManager",
]
