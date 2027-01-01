"""tau: first-party hellen-media archive type and tools plugin wiring."""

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

MEDIA_TOOLS = {"media.find", "media.read", "media.import"}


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


async def test_runtime_discovers_hellen_media_archive_type_and_tools(
    tmp_path: Path,
) -> None:
    pytest.importorskip("hellen_media")
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert info.available_archive_types.get("hellen.session") == "1"
        assert info.available_archive_types.get("hellen.notes") == "1"
        assert info.available_archive_types.get("hellen.media") == "1"
        assert runtime.available_archive_types == info.available_archive_types

        tool_names = {item["name"] for item in info.tools}
        assert tool_names >= MEDIA_TOOLS

        diagnostics = info.tool_plugins
        available = diagnostics["available"]
        assert isinstance(available, list)
        media_entry = next(
            item
            for item in available
            if isinstance(item, dict) and item.get("name") == "hellen.media.tools"
        )
        assert set(media_entry["tools"]) == MEDIA_TOOLS
        available_names = diagnostics["available_names"]
        assert isinstance(available_names, list)
        assert "hellen.media.tools" in available_names
        rejected = diagnostics["rejected"]
        assert isinstance(rejected, list)
        assert all(
            not (isinstance(item, dict) and item.get("name") == "hellen.media.tools")
            for item in rejected
        )
        assert diagnostics["available_archive_types"] == info.available_archive_types

        assert runtime._agent is not None
        registry = runtime._agent.tool_registry
        assert registry is not None
        media_registration = registry.get("media.find")
        assert media_registration.plugin_name == "hellen.media.tools"
        media_plugin_manifest = next(
            manifest for manifest in registry.manifests if manifest.name == "hellen.media.tools"
        )
        assert "hellen.media>=1,<2" in media_plugin_manifest.requires_archive_types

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
        assert {item["name"] for item in caps["tools"]} >= MEDIA_TOOLS
    finally:
        runtime.stop()


async def test_runtime_media_tools_import_find_read_via_registry_and_archive_engine(
    tmp_path: Path,
) -> None:
    pytest.importorskip("hellen_media")
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert runtime.session_engine is not None
        storage = runtime.archive_storage
        assert storage is not None
        library = tmp_path / "media_library"
        library.mkdir(parents=True)
        (library / "sample.jpg").write_bytes(b"fake-jpeg-bytes-for-media-import")
        context = ToolContext(
            actor=Actor.USER,
            scopes=frozenset({"archive.read", "archive.write", "workspace.read"}),
            session_id=SessionId("s-media"),
            cwd=str(tmp_path),
            metadata={
                "archive_engine": runtime.session_engine,
                "archive_storage": storage,
            },
        )
        dry_run = await _call_tool(
            runtime,
            "media.import",
            {"path": "media_library", "dry_run": True},
            context,
        )
        assert dry_run.ok is True, dry_run.error
        assert isinstance(dry_run.output, dict)
        assert dry_run.output["dry_run"] is True
        assert dry_run.output["scanned_files"] == 1
        assert dry_run.output["photo_count"] == 1

        applied = await _call_tool(
            runtime,
            "media.import",
            {"path": "media_library", "dry_run": False, "copy_files": True},
            context,
        )
        assert applied.ok is True, applied.error
        assert isinstance(applied.output, dict)
        assert applied.output["dry_run"] is False
        assert applied.output["created"] == 1
        assert applied.output["failed"] == 0
        item = applied.output["items"][0]
        media_id = str(item["entity_id"])
        assert item["kind"] == "hellen.media.photo"
        assert item["artifact_media_type"] == "image/jpeg"

        found = await _call_tool(
            runtime,
            "media.find",
            {"kind": "photo", "title": "sample"},
            context,
        )
        assert found.ok is True, found.error
        assert isinstance(found.output, dict)
        assert media_id in [entry["id"] for entry in found.output["items"]]

        read = await _call_tool(runtime, "media.read", {"id": media_id}, context)
        assert read.ok is True, read.error
        assert isinstance(read.output, dict)
        assert read.output["id"] == media_id
        assert read.output["kind"] == "hellen.media.photo"
        assert read.output["mime_type"] == "image/jpeg"
        assert read.output["artifact_present"] is True
        assert read.output["original_filename"] == "sample.jpg"
        assert runtime._agent is not None
        assert "media.import" in {entry["name"] for entry in info.tools}
    finally:
        runtime.stop()
