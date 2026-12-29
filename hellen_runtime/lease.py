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


def _validate_participant_id(participant_id: str | None) -> str | None:
    if participant_id is None:
        return None
    if not isinstance(participant_id, str) or not participant_id.strip():
        raise ValueError("participant_id must be a non-empty string or None")
    if participant_id != participant_id.strip() or any(
        character.isspace() for character in participant_id
    ):
        raise ValueError("participant_id must not contain whitespace")
    return participant_id


@dataclass(frozen=True, slots=True)
class SessionLease:
    """Активный lease сессии.

    `participant_id=None` — session-level (default) lock.
    `participant_id=<id>` — отдельная lane участника; разные lane могут
    сосуществовать в одной сессии.
    """

    session_id: str
    lease_id: str
    owner: str
    owner_id: str
    acquired_at: float
    heartbeat_at: float
    expires_at: float
    ttl_seconds: float
    participant_id: str | None = None

    def __post_init__(self) -> None:
        _validate_participant_id(self.participant_id)


class SessionLeaseManager:
    """Acquire/heartbeat/release для session lock и participant lanes.

    `participant_id=None` — session-level lock: конфликтует с любым активным
    lease сессии. `participant_id=<id>` — lane участника: разные lane могут
    сосуществовать; default конфликтует с lane, same lane busy.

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
        self._lanes: dict[str, dict[str | None, SessionLease]] = {}
        self._by_id: dict[str, SessionLease] = {}

    @property
    def default_ttl_seconds(self) -> float:
        return self._default_ttl_seconds

    def _purge_expired(self, now: float) -> None:
        expired = [lease for lease in self._by_id.values() if lease.expires_at <= now]
        for lease in expired:
            lanes = self._lanes.get(lease.session_id)
            if lanes is not None:
                lanes.pop(lease.participant_id, None)
                if not lanes:
                    self._lanes.pop(lease.session_id, None)
            self._by_id.pop(lease.lease_id, None)

    def _require_lease(
        self,
        session_id: str,
        lease_id: str,
        now: float,
        *,
        participant_id: str | None = None,
    ) -> SessionLease:
        lease = self._by_id.get(lease_id)
        if (
            lease is None
            or lease.session_id != session_id
            or lease.expires_at <= now
            or (participant_id is not None and lease.participant_id != participant_id)
        ):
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
        participant_id: str | None = None,
    ) -> SessionLease:
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not owner_id.strip():
            raise ValueError("owner_id must be non-empty")
        if owner not in LEASE_OWNERS:
            raise ValueError(f"unknown lease owner: {owner!r}")
        participant = _validate_participant_id(participant_id)
        ttl = self._default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")

        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            lanes = self._lanes.get(session_id, {})
            conflict: SessionLease | None = None
            if participant is None:
                if lanes:
                    conflict = next(iter(lanes.values()))
            else:
                if None in lanes:
                    conflict = lanes[None]
                elif participant in lanes:
                    conflict = lanes[participant]
            if conflict is not None:
                retry_after = max(1, math.ceil(conflict.expires_at - now))
                raise SessionBusyError(
                    f"session {session_id!r} is busy",
                    session_id=session_id,
                    lease_id=conflict.lease_id,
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
                participant_id=participant,
            )
            if not lanes:
                self._lanes[session_id] = {participant: lease}
            else:
                lanes[participant] = lease
            self._by_id[lease.lease_id] = lease
            return lease

    async def heartbeat(
        self,
        session_id: str,
        lease_id: str,
        *,
        ttl_seconds: float | None = None,
        participant_id: str | None = None,
    ) -> SessionLease:
        ttl = self._default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        participant = _validate_participant_id(participant_id)
        async with self._lock:
            now = self._clock()
            lease = self._require_lease(
                session_id,
                lease_id,
                now,
                participant_id=participant,
            )
            updated = SessionLease(
                session_id=lease.session_id,
                lease_id=lease.lease_id,
                owner=lease.owner,
                owner_id=lease.owner_id,
                acquired_at=lease.acquired_at,
                heartbeat_at=now,
                expires_at=now + ttl,
                ttl_seconds=ttl,
                participant_id=lease.participant_id,
            )
            lanes = self._lanes.setdefault(session_id, {})
            lanes[updated.participant_id] = updated
            self._by_id[updated.lease_id] = updated
            return updated

    async def release(
        self,
        session_id: str,
        lease_id: str,
        *,
        require_active: bool = True,
        participant_id: str | None = None,
    ) -> bool:
        participant = _validate_participant_id(participant_id)
        async with self._lock:
            now = self._clock()
            lease = self._by_id.get(lease_id)
            if (
                lease is None
                or lease.session_id != session_id
                or lease.expires_at <= now
                or (participant is not None and lease.participant_id != participant)
            ):
                if lease is not None and lease.expires_at <= now:
                    self._purge_expired(now)
                if require_active:
                    raise LeaseLostError(
                        f"lease is not active for session {session_id!r}",
                        session_id=session_id,
                        lease_id=lease_id,
                    )
                return False
            lanes = self._lanes.get(session_id)
            if lanes is not None:
                lanes.pop(lease.participant_id, None)
                if not lanes:
                    self._lanes.pop(session_id, None)
            self._by_id.pop(lease_id, None)
            return True

    async def status(
        self,
        session_id: str,
        participant_id: str | None = None,
    ) -> SessionLease | None:
        participant = _validate_participant_id(participant_id)
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            return self._lanes.get(session_id, {}).get(participant)

    async def active_leases(self) -> tuple[SessionLease, ...]:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            leases = tuple(self._by_id.values())
            return tuple(
                sorted(
                    leases,
                    key=lambda lease: (
                        lease.session_id,
                        lease.participant_id or "",
                        lease.lease_id,
                    ),
                )
            )


__all__ = [
    "LEASE_OWNERS",
    "LeaseError",
    "LeaseLostError",
    "SessionBusyError",
    "SessionLease",
    "SessionLeaseManager",
]
