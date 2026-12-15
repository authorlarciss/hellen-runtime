"""Адаптер runtime SessionLeaseManager к harness ISessionLeaseBackend."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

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
    ttl_seconds: int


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
    ) -> Lease:
        try:
            lease = await self._worker.run(
                self._manager.acquire(
                    str(session_id),
                    str(client_id),
                    owner="client",
                    ttl_seconds=float(ttl_seconds),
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
            ttl_seconds=ttl_seconds,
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
    ) -> Lease:
        current = await self._worker.run(self._manager.status(str(session_id)))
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
                )
            )
        except LeaseLostError as error:
            raise LeaseMismatchError("lease lost") from error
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
    ) -> None:
        current = await self._worker.run(self._manager.status(str(session_id)))
        if current is None or current.owner_id != str(client_id):
            raise LeaseMismatchError("operation requires the lease holder")
        try:
            await self._worker.run(self._manager.release(str(session_id), current.lease_id))
        except LeaseLostError as error:
            raise LeaseMismatchError("lease lost") from error
        self._meta.pop(current.lease_id, None)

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
        )


__all__ = ["RuntimeLeaseBackend"]
