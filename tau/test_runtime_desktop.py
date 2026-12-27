"""tau: runtime optional desktop_backend wiring, metadata, execution and cleanup."""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    SessionId,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import UnavailableDesktopBackend

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

PNG = b"\x89PNG\r\n\x1a\n" + b"\x01\x02\x03\x04"
DESKTOP_TOOLS = {
    "desktop.list_windows",
    "desktop.screenshot",
    "desktop.click",
    "desktop.type",
    "desktop.key",
}


class FakeDesktopBackend:
    def __init__(self) -> None:
        self.windows = [
            {"id": "win-1", "title": "Editor", "app": "editor"},
            {"id": "win-2", "title": "Terminal", "app": "terminal"},
        ]
        self.calls: list[tuple[Any, ...]] = []
        self.aborted: list[str] = []
        self.closed = False
        self.available = True
        self.screenshot_data = PNG
        self.secret = "desktop-backend-secret-token"

    async def ensure_available(self) -> None:
        self.calls.append(("ensure_available",))
        if not self.available:
            raise RuntimeError("fake desktop unavailable")

    async def list_windows(self, session_id: str) -> list[dict[str, Any]]:
        self.calls.append(("list_windows", session_id))
        return [dict(item) for item in self.windows]

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes:
        self.calls.append(("screenshot", session_id, screen, window_id))
        return self.screenshot_data

    async def click(
        self,
        session_id: str,
        x: int,
        y: int,
        *,
        button: str = "left",
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("click", session_id, x, y, button, screen, window_id))
        return {"clicked": True}

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("type_text", session_id, text, screen, window_id))
        return {"typed": True}

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("key", session_id, key, tuple(modifiers), screen, window_id))
        return {"pressed": True}

    async def abort(self, session_id: str) -> None:
        self.aborted.append(session_id)

    async def close(self) -> None:
        self.closed = True


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
) -> tuple[int, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    request = Request(url, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _ctx(
    tmp_path: Path,
    *,
    owner: str = "owner-a",
    session_id: str = "runtime-session-1",
    scopes: set[str] | None = None,
) -> ToolContext:
    return ToolContext(
        actor=Actor.USER,
        scopes=frozenset(scopes or {"desktop.read", "desktop.input"}),
        session_id=SessionId(session_id),
        role="role-assistant",
        cwd=str(tmp_path),
        metadata={"desktop_owner": owner},
    )


def _list(value: object) -> list[Any]:
    assert isinstance(value, list)
    return value


async def _handler_call(
    runtime: Runtime,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
    *,
    call_id: str = "desktop-call",
) -> Any:
    async def call() -> Any:
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        registration = runtime._agent.tool_registry.get(name)
        handler = registration.handler
        assert handler is not None
        result = handler(
            ToolCall(id=call_id, name=name, arguments=arguments),
            context,
        )
        if inspect.isawaitable(result):
            return await result
        return result

    return await runtime._call_on_loop(call())


async def _dispatch_call(
    runtime: Runtime,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
    *,
    call_id: str = "desktop-dispatch",
) -> Any:
    async def call() -> Any:
        assert runtime._agent is not None
        assert runtime._agent.tool_loop is not None
        return await runtime._agent.tool_loop.dispatcher.execute(
            ToolCall(id=call_id, name=name, arguments=arguments),
            context,
        )

    return await runtime._call_on_loop(call())


async def test_runtime_desktop_default_off_metadata_capabilities_and_reopen(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "off"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        assert runtime.desktop_backend is None
        assert info.desktop == {"enabled": False, "backend": None, "tools": []}
        assert info.desktop_enabled is False
        assert info.desktop_backend is None
        assert "desktop" not in info.capabilities
        assert not any(str(item["name"]).startswith("desktop.") for item in info.tools)
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        assert not any(
            item.name.startswith("desktop.") for item in runtime._agent.tool_registry.tools
        )
        ready = ready_payload(info)
        assert ready["desktop"] == info.desktop
        assert ready["desktop_enabled"] is False
        assert ready["desktop_backend"] is None
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert caps["desktop"] == info.desktop
        assert caps["desktop_enabled"] is False
        assert caps["desktop_backend"] is None
        assert caps["config"]["desktop"] == info.desktop
        assert "desktop" not in caps["capabilities"]
    finally:
        runtime.stop()

    # Reopen without backend stays default off (no stale desktop tools).
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        assert reopened_info.desktop == {"enabled": False, "backend": None, "tools": []}
        assert reopened_info.desktop_enabled is False
        assert "desktop" not in reopened_info.capabilities
        assert not any(str(item["name"]).startswith("desktop.") for item in reopened_info.tools)
    finally:
        reopened.stop()

    with pytest.raises(ValueError, match="desktop_backend"):
        Runtime(tmp_path / "invalid", desktop_backend="not-a-backend")  # type: ignore[arg-type]


async def test_runtime_desktop_fake_registration_tools_metadata_execute_cleanup(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "enabled"
    backend = FakeDesktopBackend()
    runtime = Runtime(data_dir, desktop_backend=backend)
    info = await runtime.start()
    try:
        assert runtime.desktop_backend is backend
        assert info.desktop_enabled is True
        assert info.desktop_backend == "FakeDesktopBackend"
        assert info.desktop["enabled"] is True
        assert info.desktop["backend"] == "FakeDesktopBackend"
        assert isinstance(info.desktop["tools"], list)
        assert set(_list(info.desktop["tools"])) == DESKTOP_TOOLS
        assert "desktop" in info.capabilities
        tool_names = {str(item["name"]) for item in info.tools}
        assert tool_names >= DESKTOP_TOOLS
        assert runtime._agent is not None
        assert runtime._agent.tool_registry is not None
        assert runtime._agent.tool_loop is not None
        for name in DESKTOP_TOOLS:
            assert name in runtime._agent.tool_registry
        screenshot_spec = runtime._agent.tool_registry.get_spec("desktop.screenshot")
        assert screenshot_spec.requires_approval is True
        list_spec = runtime._agent.tool_registry.get_spec("desktop.list_windows")
        assert list_spec.requires_approval is False
        assert list_spec.metadata["desktop"] is True
        ready = ready_payload(info)
        assert ready["desktop"] == info.desktop
        assert ready["desktop_enabled"] is True
        assert ready["desktop_backend"] == "FakeDesktopBackend"
        status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
        assert status == 200
        assert caps["desktop"] == info.desktop
        assert caps["desktop_enabled"] is True
        assert caps["desktop_backend"] == "FakeDesktopBackend"
        assert caps["config"]["desktop"] == info.desktop
        for surface in (
            json.dumps(info.desktop),
            json.dumps(ready),
            json.dumps(caps),
            json.dumps(info.tools),
        ):
            assert backend.secret not in surface

        ctx = _ctx(tmp_path, owner="owner-a")
        listed = await _dispatch_call(
            runtime,
            "desktop.list_windows",
            {"session_id": "desktop-session-1"},
            ctx,
        )
        assert listed.ok is True
        assert isinstance(listed.output, dict)
        assert listed.output["session_id"] == "desktop-session-1"
        assert listed.output["count"] == 2
        assert listed.output["windows"][0]["id"] == "win-1"
        assert ("list_windows", "desktop-session-1") in backend.calls

        # Screenshot requires approval through the runtime dispatcher.
        with pytest.raises(ApprovalRequiredError):
            await _dispatch_call(
                runtime,
                "desktop.screenshot",
                {"session_id": "desktop-session-1", "screen": "primary"},
                ctx,
            )
        assert not any(call[0] == "screenshot" for call in backend.calls)

        # Direct handler exposes the BlobRef path (approval is dispatcher policy).
        shot = await _handler_call(
            runtime,
            "desktop.screenshot",
            {"session_id": "desktop-session-1", "screen": "primary"},
            ctx,
        )
        assert shot.ok is True
        assert isinstance(shot.output, dict)
        blob_ref = shot.output["blob_ref"]
        assert blob_ref == {
            "sha256": shot.output["sha256"],
            "media_type": "image/png",
            "size": len(PNG),
        }
        assert shot.output["uri"] == f"blob://{blob_ref['sha256']}"
        blob = await runtime.blob_store.stat(str(blob_ref["sha256"]))
        assert blob is not None
        assert blob.size == len(PNG)
        assert blob.media_type == "image/png"
        assert any(call[0] == "screenshot" for call in backend.calls)

        # Owner isolation: another owner cannot reuse an existing desktop session.
        other_owner = _ctx(tmp_path, owner="owner-b")
        denied = await _handler_call(
            runtime,
            "desktop.list_windows",
            {"session_id": "desktop-session-1"},
            other_owner,
            call_id="owner-denied",
        )
        assert denied.ok is False
        assert denied.error_code == "permission_denied"
        assert "owner" in (denied.error or "").lower()

        # Owner without explicit session gets an isolated auto-session.
        other_list = await _handler_call(
            runtime,
            "desktop.list_windows",
            {},
            other_owner,
            call_id="other-owner",
        )
        assert other_list.ok is True
        assert other_list.output["session_id"] != "desktop-session-1"
    finally:
        runtime.stop()
    assert backend.closed is True

    # Reopen with a new fake backend registers fresh desktop tools and metadata.
    reopened_backend = FakeDesktopBackend()
    reopened = Runtime(data_dir, desktop_backend=reopened_backend)
    reopened_info = await reopened.start()
    try:
        assert reopened_info.desktop_enabled is True
        assert reopened_info.desktop["backend"] == "FakeDesktopBackend"
        assert set(_list(reopened_info.desktop["tools"])) == DESKTOP_TOOLS
        assert "desktop" in reopened_info.capabilities
        result = await _handler_call(
            reopened,
            "desktop.list_windows",
            {"session_id": "reopen-session"},
            _ctx(tmp_path),
        )
        assert result.ok is True
        assert result.output["session_id"] == "reopen-session"
        assert ("list_windows", "reopen-session") in reopened_backend.calls
    finally:
        reopened.stop()
    assert reopened_backend.closed is True


async def test_runtime_desktop_explicit_unavailable_backend_fails_closed(
    tmp_path: Path,
) -> None:
    backend = UnavailableDesktopBackend()
    runtime = Runtime(tmp_path / "unavailable", desktop_backend=backend)
    info = await runtime.start()
    try:
        assert info.desktop_enabled is True
        assert info.desktop["backend"] == "UnavailableDesktopBackend"
        assert set(_list(info.desktop["tools"])) == DESKTOP_TOOLS
        assert "desktop" in info.capabilities
        result = await _handler_call(
            runtime,
            "desktop.list_windows",
            {},
            _ctx(tmp_path),
        )
        assert result.ok is False
        assert result.error_code == "desktop_unavailable"
    finally:
        runtime.stop()
