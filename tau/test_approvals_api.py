"""tau: approval API over AgentRuntime approvals."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import ContextMode

from hellen_runtime.runtime import Runtime, RuntimeInfo
from hellen_runtime.tokens import (
    SCOPE_AGENTS_READ,
    SCOPE_APPROVAL,
    SCOPE_APPROVAL_READ,
    SCOPE_APPROVAL_WRITE,
    ClientToken,
)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Hellen-Api": "1",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _headers(info: RuntimeInfo, token: str | None = None) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token or info.token}",
        "X-Hellen-Api": "1",
    }


async def _make_pending(
    runtime: Runtime,
    cwd: str,
    *,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    input_hash: str | None = None,
) -> str:
    assert runtime._agent is not None
    approval = await runtime._agent.request(
        role="role-assistant",
        cwd=cwd,
        actor=Actor.USER,
        project=None,
        context_mode=ContextMode.DYNAMIC,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        input_hash=input_hash,
    )
    return approval.id


async def test_approval_list_get_approve_deny_and_409(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        first_id = await _make_pending(runtime, "/work/a")
        second_id = await _make_pending(runtime, "/work/b")

        status, listed = _request(
            info.api_url + "/api/v1/approvals",
            token=info.token,
        )
        assert status == 200
        approvals = listed["approvals"]
        assert isinstance(approvals, list)
        ids = {item["id"] for item in approvals if isinstance(item, dict)}
        assert first_id in ids
        assert second_id in ids

        status, detail = _request(
            info.api_url + f"/api/v1/approvals/{first_id}",
            token=info.token,
        )
        assert status == 200
        assert detail["id"] == first_id
        assert detail["status"] == "pending"

        status, approved = _request(
            info.api_url + f"/api/v1/approvals/{first_id}/approve",
            method="POST",
            token=info.token,
        )
        assert status == 200
        assert approved["status"] == "approved"

        status, conflict = _request(
            info.api_url + f"/api/v1/approvals/{first_id}/approve",
            method="POST",
            token=info.token,
        )
        assert status == 409
        assert conflict["code"] == "approval_already_decided"

        status, denied = _request(
            info.api_url + f"/api/v1/approvals/{second_id}/deny",
            method="POST",
            token=info.token,
            payload={"reason": "not now"},
        )
        assert status == 200
        assert denied["status"] == "denied"
        assert denied["reason"] == "not now"

        status, missing = _request(
            info.api_url + "/api/v1/approvals/missing",
            token=info.token,
        )
        assert status == 404
        assert missing["code"] == "approval_not_found"
    finally:
        runtime.stop()


async def test_approval_scopes_and_auth(tmp_path: Path) -> None:
    approval_token = "approval-token"
    read_token = "approval-read-token"
    write_token = "approval-write-token"
    agents_token = "agents-read-token"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            approval_token: ClientToken("approver", "user:approver", frozenset({SCOPE_APPROVAL})),
            read_token: ClientToken("reader", "user:reader", frozenset({SCOPE_APPROVAL_READ})),
            write_token: ClientToken("writer", "user:writer", frozenset({SCOPE_APPROVAL_WRITE})),
            agents_token: ClientToken("agents", "user:agents", frozenset({SCOPE_AGENTS_READ})),
        },
    )
    info = await runtime.start()
    try:
        approval_id = await _make_pending(runtime, "/work/scope")

        status, _ = _request(
            info.api_url + "/api/v1/approvals",
            token=approval_token,
        )
        assert status == 200
        status, _ = _request(
            info.api_url + "/api/v1/approvals",
            token=read_token,
        )
        assert status == 200
        status, _ = _request(
            info.api_url + "/api/v1/approvals",
            token=write_token,
        )
        assert status == 200

        status, forbidden = _request(
            info.api_url + "/api/v1/approvals",
            token=agents_token,
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        status, forbidden = _request(
            info.api_url + f"/api/v1/approvals/{approval_id}/approve",
            method="POST",
            token=read_token,
        )
        assert status == 403

        status, approved = _request(
            info.api_url + f"/api/v1/approvals/{approval_id}/approve",
            method="POST",
            token=write_token,
        )
        assert status == 200
        assert approved["status"] == "approved"
        assert approved["decided_by"] == "user:writer"

        status, unauthorized = _request(
            info.api_url + "/api/v1/approvals",
            token="invalid",
        )
        assert status == 401
        status, unauthorized = _request(
            info.api_url + "/api/v1/approvals",
            token="",
        )
        assert status == 401
    finally:
        runtime.stop()


async def test_approvals_capability_in_capabilities(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        request = Request(
            info.api_url + "/api/v1/capabilities",
            headers=_headers(info),
        )
        with urlopen(request, timeout=5) as response:
            payload = json.load(response)
        assert "approvals" in payload["capabilities"]
    finally:
        runtime.stop()


async def test_approval_metadata_and_decision_identity(tmp_path: Path) -> None:
    approver = "approver-token"
    denier = "denier-token"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            approver: ClientToken(
                "approver-id",
                "user:approver",
                frozenset({SCOPE_APPROVAL_WRITE}),
            ),
            denier: ClientToken(
                "denier-id",
                "user:denier",
                frozenset({SCOPE_APPROVAL}),
            ),
        },
    )
    info = await runtime.start()
    try:
        first_id = await _make_pending(
            runtime,
            "/work/meta-a",
            tool_name="workspace.write",
            tool_call_id="call-1",
            input_hash="sha256:aaa",
        )
        second_id = await _make_pending(
            runtime,
            "/work/meta-b",
            tool_name="echo",
            tool_call_id="call-2",
            input_hash="sha256:bbb",
        )

        status, listed = _request(
            info.api_url + "/api/v1/approvals",
            token=info.token,
        )
        assert status == 200
        approvals = listed["approvals"]
        assert isinstance(approvals, list)
        first = next(
            item for item in approvals if isinstance(item, dict) and item["id"] == first_id
        )
        assert first["tool_name"] == "workspace.write"
        assert first["tool_call_id"] == "call-1"
        assert first["input_hash"] == "sha256:aaa"

        status, detail = _request(
            info.api_url + f"/api/v1/approvals/{first_id}",
            token=info.token,
        )
        assert status == 200
        assert detail["tool_name"] == "workspace.write"
        assert detail["tool_call_id"] == "call-1"
        assert detail["input_hash"] == "sha256:aaa"

        status, approved = _request(
            info.api_url + f"/api/v1/approvals/{first_id}/approve",
            method="POST",
            token=approver,
        )
        assert status == 200
        assert approved["status"] == "approved"
        assert approved["decided_by"] == "user:approver"
        assert approved["tool_name"] == "workspace.write"

        status, shown = _request(
            info.api_url + f"/api/v1/approvals/{first_id}",
            token=info.token,
        )
        assert status == 200
        assert shown["status"] == "approved"
        assert shown["decided_by"] == "user:approver"
        assert shown["tool_call_id"] == "call-1"

        status, denied = _request(
            info.api_url + f"/api/v1/approvals/{second_id}/deny",
            method="POST",
            token=denier,
            payload={"reason": "no"},
        )
        assert status == 200
        assert denied["status"] == "denied"
        assert denied["decided_by"] == "user:denier"
        assert denied["reason"] == "no"
        assert denied["input_hash"] == "sha256:bbb"

        status, shown_denied = _request(
            info.api_url + f"/api/v1/approvals/{second_id}",
            token=info.token,
        )
        assert status == 200
        assert shown_denied["status"] == "denied"
        assert shown_denied["decided_by"] == "user:denier"
        assert shown_denied["input_hash"] == "sha256:bbb"
    finally:
        runtime.stop()
