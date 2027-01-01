"""tau: first-party hellen-notes archive type and tools plugin wiring."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_harness.psi.contracts.alpha import SessionId, ToolCall, ToolContext, ToolResult

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime

NOTES_TOOLS = {
    "notes.find",
    "notes.read",
    "notes.list_templates",
    "notes.create",
    "notes.update",
}


def _request(
    url: str,
    *,
    token: str,
) -> tuple[int, dict[str, Any]]:
    request = Request(
        url,
        headers={"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"},
    )
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _call_tool(
    runtime: Runtime,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
) -> ToolResult:
    assert runtime._agent is not None
    registry = runtime._agent.tool_registry
    assert registry is not None
    registration = registry.get(name)
    handler = registration.handler
    assert handler is not None
    result = handler(ToolCall(id=f"call-{name}", name=name, arguments=arguments), context)
    if inspect.isawaitable(result):
        result = await result
    assert isinstance(result, ToolResult)
    return result


async def test_runtime_discovers_hellen_notes_archive_type_and_tools(
    tmp_path: Path,
) -> None:
    pytest.importorskip("hellen_notes")
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert info.available_archive_types.get("hellen.session") == "1"
        assert info.available_archive_types.get("hellen.notes") == "1"
        assert runtime.available_archive_types == info.available_archive_types

        tool_names = {item["name"] for item in info.tools}
        assert tool_names >= NOTES_TOOLS

        diagnostics = info.tool_plugins
        available = diagnostics["available"]
        assert isinstance(available, list)
        notes_entry = next(
            item
            for item in available
            if isinstance(item, dict) and item.get("name") == "hellen.notes.tools"
        )
        assert set(notes_entry["tools"]) == NOTES_TOOLS
        available_names = diagnostics["available_names"]
        assert isinstance(available_names, list)
        assert "hellen.notes.tools" in available_names
        rejected = diagnostics["rejected"]
        assert isinstance(rejected, list)
        assert all(
            not (isinstance(item, dict) and item.get("name") == "hellen.notes.tools")
            for item in rejected
        )
        assert diagnostics["available_archive_types"] == info.available_archive_types

        assert runtime._agent is not None
        registry = runtime._agent.tool_registry
        assert registry is not None
        notes_registration = registry.get("notes.find")
        assert notes_registration.plugin_name == "hellen.notes.tools"
        notes_plugin_manifest = next(
            manifest for manifest in registry.manifests if manifest.name == "hellen.notes.tools"
        )
        assert "hellen.notes>=1,<2" in notes_plugin_manifest.requires_archive_types

        ready = ready_payload(info)
        assert ready["available_archive_types"] == info.available_archive_types
        assert ready["tool_plugins"] == diagnostics
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert caps["available_archive_types"] == info.available_archive_types
        assert caps["tool_plugins"] == diagnostics
        assert caps["config"]["available_archive_types"] == info.available_archive_types
        assert caps["config"]["tool_plugins"] == diagnostics
        assert "tool_plugins" in caps["capabilities"]
        assert {item["name"] for item in caps["tools"]} >= NOTES_TOOLS
    finally:
        runtime.stop()


async def test_runtime_notes_tools_callable_via_registry_and_archive_engine(
    tmp_path: Path,
) -> None:
    pytest.importorskip("hellen_notes")
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert runtime.session_engine is not None
        storage = runtime.archive_storage
        assert storage is not None
        context = ToolContext(
            actor=Actor.USER,
            scopes=frozenset({"archive.read", "archive.write"}),
            session_id=SessionId("s-notes"),
            cwd=str(tmp_path),
            metadata={
                "archive_engine": runtime.session_engine,
                "archive_storage": storage,
            },
        )
        created = await _call_tool(
            runtime,
            "notes.create",
            {
                "kind": "note",
                "title": "Runtime Note",
                "slug": "runtime-note",
                "body": "hello from notes plugin",
                "tags": ["runtime"],
                "status": "active",
            },
            context,
        )
        assert created.ok is True, created.error
        assert isinstance(created.output, dict)
        note_id = str(created.output["id"])
        assert created.output["kind"] == "hellen.notes.note"
        assert created.output["title"] == "Runtime Note"
        assert created.output["created"] is True

        read = await _call_tool(runtime, "notes.read", {"id": note_id}, context)
        assert read.ok is True, read.error
        assert isinstance(read.output, dict)
        assert read.output["body"] == "hello from notes plugin"

        found = await _call_tool(
            runtime,
            "notes.find",
            {"kind": "note", "title": "Runtime Note", "tag": "runtime"},
            context,
        )
        assert found.ok is True, found.error
        assert isinstance(found.output, dict)
        assert [item["id"] for item in found.output["notes"]] == [note_id]

        templates = await _call_tool(runtime, "notes.list_templates", {}, context)
        assert templates.ok is True, templates.error

        updated = await _call_tool(
            runtime,
            "notes.update",
            {
                "id": note_id,
                "expected_rev": read.output["rev"],
                "title": "Runtime Note Updated",
                "body": "updated body",
                "status": "done",
            },
            context,
        )
        assert updated.ok is True, updated.error
        assert isinstance(updated.output, dict)
        assert updated.output["title"] == "Runtime Note Updated"
        assert updated.output["updated"] is True
        assert runtime._agent is not None
        assert "notes.create" in {item["name"] for item in info.tools}
    finally:
        runtime.stop()
