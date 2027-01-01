"""tau: runtime archive-type gating for tool plugins + safe diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.beta.public.archive_registry import ArchiveTypeRegistry
from hellen_agora.psi.contracts.alpha import ArchiveTypeManifest
from hellen_harness.beta.public import tools as harness_tools
from hellen_harness.psi.contracts.alpha import TOOL_ENTRY_GROUP, ToolManifest

import hellen_runtime.runtime as runtime_module
from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_HNSW_INDEX_PATH",
        "HELLEN_TEXT_INDEX_PATH",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    token: str,
    method: str = "GET",
) -> tuple[int, dict[str, Any]]:
    request = Request(
        url,
        headers={"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"},
        method=method,
    )
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


class FakeToolEntryPoint:
    def __init__(
        self,
        name: str,
        *,
        manifest: ToolManifest | None = None,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.group = TOOL_ENTRY_GROUP
        self._manifest = manifest
        self._error = error

    def load(self) -> Any:
        if self._error is not None:
            raise self._error
        return type(
            "Plugin",
            (),
            {"manifest": self._manifest},
        )()


def _plugin_manifest(name: str, requires: tuple[str, ...] = ()) -> ToolManifest:
    return ToolManifest(
        name=name,
        description=f"Tool {name}",
        input_schema={"type": "object"},
        requires_archive_types=requires,
    )


async def test_runtime_archive_types_map_gating_diagnostics_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "super-secret-tool-plugin-token"
    points = [
        FakeToolEntryPoint(
            "plugin-allowed",
            manifest=_plugin_manifest(
                "gated.allowed",
                ("hellen.session>=1,<2",),
            ),
        ),
        FakeToolEntryPoint(
            "plugin-plain",
            manifest=_plugin_manifest("plain.tool"),
        ),
        FakeToolEntryPoint(
            "plugin-missing",
            manifest=_plugin_manifest(
                "gated.missing",
                ("acme.missing>=1",),
            ),
        ),
        FakeToolEntryPoint(
            "plugin-version",
            manifest=_plugin_manifest(
                "gated.version",
                ("hellen.session>=2",),
            ),
        ),
        FakeToolEntryPoint(
            "plugin-secret-failure",
            error=RuntimeError(f"token={secret}"),
        ),
    ]
    monkeypatch.setattr(harness_tools, "_installed_points", lambda: list(points))

    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert runtime.available_archive_types.get("hellen.session") == "1"
        assert info.available_archive_types == runtime.available_archive_types
        assert "tool_plugins" in info.capabilities
        tool_names = {item["name"] for item in info.tools}
        assert {"gated.allowed", "plain.tool"} <= tool_names
        assert "gated.missing" not in tool_names
        assert "gated.version" not in tool_names

        diagnostics = info.tool_plugins
        assert diagnostics["available_archive_types"] == info.available_archive_types
        available_names = diagnostics["available_names"]
        assert isinstance(available_names, list)
        assert {"plugin-allowed", "plugin-plain"} <= set(available_names)
        available_plugins = diagnostics["available"]
        assert isinstance(available_plugins, list)
        allowed_entry = next(
            item
            for item in available_plugins
            if isinstance(item, dict) and item.get("name") == "plugin-allowed"
        )
        assert allowed_entry["tools"] == ["gated.allowed"]
        rejected = diagnostics["rejected"]
        assert isinstance(rejected, list)
        rejected_by_name = {
            item["name"]: item["reason"] for item in rejected if isinstance(item, dict)
        }
        assert "plugin-missing" in rejected_by_name
        assert "acme.missing" in rejected_by_name["plugin-missing"]
        assert "missing" in rejected_by_name["plugin-missing"]
        assert "plugin-version" in rejected_by_name
        assert "version mismatch" in rejected_by_name["plugin-version"]
        assert "hellen.session" in rejected_by_name["plugin-version"]
        assert "plugin-secret-failure" in rejected_by_name
        assert rejected_by_name["plugin-secret-failure"].startswith("import failed")
        assert secret not in json.dumps(diagnostics)
        rejected_names = diagnostics["rejected_names"]
        assert isinstance(rejected_names, list)
        assert "plugin-secret-failure" in rejected_names
        counts = diagnostics["counts"]
        assert isinstance(counts, dict)
        assert counts["rejected"] == len(rejected)

        ready = ready_payload(info)
        assert ready["tool_plugins"] == diagnostics
        assert ready["available_archive_types"] == info.available_archive_types
        for surface in (json.dumps(info.tool_plugins), json.dumps(ready), repr(info)):
            assert secret not in surface

        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert caps["tool_plugins"] == diagnostics
        assert caps["available_archive_types"] == info.available_archive_types
        assert caps["config"]["tool_plugins"] == diagnostics
        assert caps["config"]["available_archive_types"] == info.available_archive_types
        assert "tool_plugins" in caps["capabilities"]
        assert secret not in json.dumps(caps)
    finally:
        runtime.stop()


async def test_disabled_archive_type_rejects_tool_plugin_and_runtime_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    custom_manifest = ArchiveTypeManifest(
        namespace="acme",
        type_id="custom",
        version="1",
        first_party=False,
    )

    class RegistryWithDisabledCustom(ArchiveTypeRegistry):
        def __init__(self, entry_points_iter: Any = None, **kwargs: Any) -> None:
            builtins = list(kwargs.pop("builtins", ()))
            if not any(item.canonical_type == custom_manifest.canonical_type for item in builtins):
                builtins.append(custom_manifest)
            super().__init__(entry_points_iter, builtins=builtins, **kwargs)
            self.disable("acme.custom")

    monkeypatch.setattr(
        runtime_module,
        "ArchiveTypeRegistry",
        RegistryWithDisabledCustom,
    )
    points = [
        FakeToolEntryPoint(
            "plugin-disabled-type",
            manifest=_plugin_manifest(
                "gated.disabled",
                ("acme.custom>=1",),
            ),
        ),
        FakeToolEntryPoint(
            "plugin-no-requires",
            manifest=_plugin_manifest("plain.still_works"),
        ),
    ]
    monkeypatch.setattr(harness_tools, "_installed_points", lambda: list(points))

    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        assert info.available_archive_types.get("hellen.session") == "1"
        assert "acme.custom" not in info.available_archive_types
        tool_names = {item["name"] for item in info.tools}
        assert "plain.still_works" in tool_names
        assert "gated.disabled" not in tool_names
        raw_rejected = info.tool_plugins["rejected"]
        assert isinstance(raw_rejected, list)
        rejected = {
            str(item["name"]): str(item["reason"])
            for item in raw_rejected
            if isinstance(item, dict)
        }
        assert "plugin-disabled-type" in rejected
        reason = rejected["plugin-disabled-type"]
        assert "acme.custom" in reason
        assert "disabled" in reason
        assert runtime.available_archive_types == info.available_archive_types
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert caps["tool_plugins"]["rejected_names"] == info.tool_plugins["rejected_names"]
        assert "acme.custom" not in caps["available_archive_types"]
    finally:
        runtime.stop()
