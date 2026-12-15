"""Approval API service over AgentRuntime approval methods."""

from __future__ import annotations

from dataclasses import asdict

from hellen_harness.psi.contracts.alpha import (
    Approval,
    ApprovalRequiredError,
    PolicyDeniedError,
)
from hellen_harness.psi.core import AgentRuntime

from hellen_runtime.events import RuntimeEventBus


class ApprovalApiError(Exception):
    code = "approval_error"
    http_status = 400

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


class ApprovalNotFoundError(ApprovalApiError):
    code = "approval_not_found"
    http_status = 404


class ApprovalConflictError(ApprovalApiError):
    code = "approval_already_decided"
    http_status = 409


class ApprovalService:
    """list/get/approve/deny over AgentRuntime; no approval state stored here."""

    def __init__(self, runtime: AgentRuntime, event_bus: RuntimeEventBus | None = None) -> None:
        self._runtime = runtime
        self._events = event_bus

    async def _emit(self, event_type: str, data: dict[str, object]) -> None:
        if self._events is not None:
            await self._events.publish(event_type, data)

    async def list(self, *, status: str | None = None) -> list[dict[str, object]]:
        approvals = await self._runtime.list_approvals()
        if status is not None:
            approvals = tuple(item for item in approvals if item.status.value == status)
        return [_payload(item) for item in approvals]

    async def get(self, approval_id: str) -> dict[str, object]:
        approval = await self._find(approval_id)
        return _payload(approval)

    async def approve(
        self,
        approval_id: str,
        *,
        principal: str | None = None,
        client_id: str | None = None,
    ) -> dict[str, object]:
        decided_by = principal or client_id
        try:
            approval = await self._runtime.approve(approval_id, principal=decided_by)
        except ApprovalRequiredError as error:
            raise ApprovalNotFoundError(f"approval {approval_id!r} not found") from error
        except PolicyDeniedError as error:
            if "already" in str(error).lower():
                raise ApprovalConflictError(str(error)) from error
            raise ApprovalApiError(str(error), code="policy_denied", status=403) from error
        payload = _payload(approval)
        await self._emit("approval.decided", payload)
        return payload

    async def deny(
        self,
        approval_id: str,
        *,
        reason: str = "",
        principal: str | None = None,
        client_id: str | None = None,
    ) -> dict[str, object]:
        decided_by = principal or client_id
        try:
            approval = await self._runtime.deny(
                approval_id,
                reason=reason,
                principal=decided_by,
            )
        except ApprovalRequiredError as error:
            raise ApprovalNotFoundError(f"approval {approval_id!r} not found") from error
        except PolicyDeniedError as error:
            if "already" in str(error).lower():
                raise ApprovalConflictError(str(error)) from error
            raise ApprovalApiError(str(error), code="policy_denied", status=403) from error
        payload = _payload(approval)
        await self._emit("approval.decided", payload)
        return payload

    async def _find(self, approval_id: str) -> Approval:
        for approval in await self._runtime.list_approvals():
            if approval.id == approval_id:
                return approval
        raise ApprovalNotFoundError(f"approval {approval_id!r} not found")


def _payload(approval: Approval) -> dict[str, object]:
    data = asdict(approval)
    data["actor"] = approval.actor.value
    data["context_mode"] = approval.context_mode.value
    data["status"] = approval.status.value
    data["requested_at"] = approval.requested_at.isoformat()
    data["decided_at"] = (
        approval.decided_at.isoformat() if approval.decided_at is not None else None
    )
    data["tool_name"] = approval.tool_name
    data["tool_call_id"] = approval.tool_call_id
    data["input_hash"] = approval.input_hash
    return data


__all__ = [
    "ApprovalApiError",
    "ApprovalConflictError",
    "ApprovalNotFoundError",
    "ApprovalService",
]
