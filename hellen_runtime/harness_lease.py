"""Адаптер runtime SessionLeaseManager к harness ISessionLeaseBackend."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from hellen_harness.psi.contracts.alpha import (
    ClientId,
    Lease,
    LeaseMismatchError,
    SessionBusyError,
    SessionId,
)

from hellen_runtime.lease import LeaseLostError, SessionLease, SessionLeaseManager
from hellen_runtime.lease import SessionBusyError as RuntimeSessionBusyError
from hellen_runtime.worker import RuntimeWorker


@dataclass(slots=True)
class _LeaseMeta:
    host: str
    pid: int
    acquired_at: datetime
    heartbeat_at: datetime
    ttl_seconds: int
    participant_id: str | None = None


class RuntimeLeaseBackend:
    """Мост harness Lease DTO <-> runtime SessionLeaseManager."""

    def __init__(self, manager: SessionLeaseManager, worker: RuntimeWorker) -> None:
        self._manager = manager
        self._worker = worker
        self._meta: dict[str, _LeaseMeta] = {}

    async def acquire(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        host: str,
        pid: int,
        ttl_seconds: int,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease:
        try:
            lease = await self._worker.run(
                self._manager.acquire(
                    str(session_id),
                    str(client_id),
                    owner="client",
                    ttl_seconds=float(ttl_seconds),
                    participant_id=participant_id,
                )
            )
        except RuntimeSessionBusyError as error:
            raise SessionBusyError(
                error.lease_id or str(session_id),
                "runtime",
            ) from error
        self._meta[lease.lease_id] = _LeaseMeta(
            host=host,
            pid=pid,
            acquired_at=now,
            heartbeat_at=now,
            ttl_seconds=ttl_seconds,
            participant_id=lease.participant_id,
        )
        return self._to_harness(
            lease,
            client_id=client_id,
            host=host,
            pid=pid,
            acquired_at=now,
            heartbeat_at=now,
            ttl_seconds=ttl_seconds,
        )

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease:
        current = await self._worker.run(
            self._manager.status(
                str(session_id),
                participant_id=participant_id,
            )
        )
        if current is None or current.owner_id != str(client_id):
            raise LeaseMismatchError("operation requires the lease holder")
        meta = self._meta.get(current.lease_id)
        ttl = meta.ttl_seconds if meta is not None else max(1, int(current.ttl_seconds))
        try:
            updated = await self._worker.run(
                self._manager.heartbeat(
                    str(session_id),
                    current.lease_id,
                    ttl_seconds=float(ttl),
                    participant_id=participant_id,
                )
            )
        except LeaseLostError as error:
            raise LeaseMismatchError("lease lost") from error
        if meta is not None:
            meta.heartbeat_at = now
            meta.participant_id = updated.participant_id
            self._meta[updated.lease_id] = meta
        return self._to_harness(
            updated,
            client_id=client_id,
            host=meta.host if meta is not None else "runtime",
            pid=meta.pid if meta is not None else 1,
            acquired_at=meta.acquired_at if meta is not None else now,
            heartbeat_at=now,
            ttl_seconds=ttl,
        )

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> None:
        del now
        current = await self._worker.run(
            self._manager.status(
                str(session_id),
                participant_id=participant_id,
            )
        )
        if current is None or current.owner_id != str(client_id):
            raise LeaseMismatchError("operation requires the lease holder")
        try:
            await self._worker.run(
                self._manager.release(
                    str(session_id),
                    current.lease_id,
                    participant_id=participant_id,
                )
            )
        except LeaseLostError as error:
            raise LeaseMismatchError("lease lost") from error
        self._meta.pop(current.lease_id, None)

    async def status(
        self,
        session_id: SessionId,
        participant_id: str | None = None,
    ) -> Lease | None:
        lease = await self._worker.run(
            self._manager.status(
                str(session_id),
                participant_id=participant_id,
            )
        )
        if lease is None:
            return None
        meta = self._meta.get(lease.lease_id)
        if meta is not None:
            host = meta.host
            pid = meta.pid
            acquired_at = meta.acquired_at
            heartbeat_at = meta.heartbeat_at
            ttl_seconds = meta.ttl_seconds
        else:
            now = datetime.now(UTC)
            host = "runtime"
            pid = 1
            acquired_at = now
            heartbeat_at = now
            ttl_seconds = max(1, int(lease.ttl_seconds))
        return self._to_harness(
            lease,
            client_id=ClientId(lease.owner_id),
            host=host,
            pid=pid,
            acquired_at=acquired_at,
            heartbeat_at=heartbeat_at,
            ttl_seconds=ttl_seconds,
        )

    @staticmethod
    def _to_harness(
        lease: SessionLease,
        *,
        client_id: ClientId,
        host: str,
        pid: int,
        acquired_at: datetime,
        heartbeat_at: datetime,
        ttl_seconds: int,
    ) -> Lease:
        return Lease(
            client_id=client_id,
            host=host,
            pid=pid,
            acquired_at=acquired_at,
            heartbeat_at=heartbeat_at,
            ttl_seconds=ttl_seconds,
            participant_id=lease.participant_id,
        )


__all__ = ["RuntimeLeaseBackend"]
