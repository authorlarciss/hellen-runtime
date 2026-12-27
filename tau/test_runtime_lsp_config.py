"""tau: runtime opt-in LSP config, lsp.query tool, metadata and cleanup."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import LspConfigError, LspServerConfig, Runtime

LSP_SCRIPT = Path(__file__).parent / "fixtures" / "lsp_fake_server.py"
ENV_KEYS = ("HELLEN_LSP_CONFIG", "HELLEN_MODEL_API_KEY", "HELLEN_TOOL_AUDIT_LOG")


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _pid_alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    try:
        return stat.read_text(encoding="utf-8").split()[2] != "Z"
    except (OSError, IndexError):
        return False


async def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.05)
    return not _pid_alive(pid)


def _read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def _make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "main.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    return workspace


def _lsp_config(
    workspace: Path,
    pid_file: Path,
    log_file: Path,
    *,
    root: Path | None = None,
) -> dict[str, object]:
    return {
        "command": [sys.executable],
        "args": [str(LSP_SCRIPT), str(pid_file), str(log_file)],
        "env": {
            "LSP_TOKEN": "lsp-env-secret-123",
            "LSP_EXTRA": "lsp-extra-secret-456",
        },
        "cwd": str(workspace),
        "root": str(root if root is not None else workspace),
        "timeout": 5,
        "language_id": "python",
    }


async def test_lsp_config_validation_sources_metadata_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    workspace = _make_workspace(tmp_path)
    pid_file = tmp_path / "lsp.pid"
    log_file = tmp_path / "lsp.log.jsonl"
    valid = _lsp_config(workspace, pid_file, log_file)

    bad_configs: list[object] = [
        [valid],
        {},
        {"server_id": "x"},
        {"command": []},
        {"command": "   "},
        {"command": [123]},
        {"command": [sys.executable], "args": "not-a-list"},
        {"command": [sys.executable], "args": [1]},
        {"command": [sys.executable], "env": ["bad"]},
        {"command": [sys.executable], "env": {"X": 1}},
        {"command": [sys.executable], "cwd": ""},
        {"command": [sys.executable], "root": 123},
        {"command": [sys.executable], "timeout": 0},
        {"command": [sys.executable], "timeout": True},
        {"command": [sys.executable], "timeout": "5"},
        {"command": [sys.executable], "timeout": 5, "timeout_s": 6},
        {"command": [sys.executable], "language_id": " "},
        {"command": [sys.executable], "languageId": 1},
        {"command": [sys.executable], "language_id": "python", "languageId": "py"},
        {"command": [sys.executable], "initialization_options": []},
        {"command": [sys.executable], "max_message_bytes": 0},
        {"command": [sys.executable], "max_message_bytes": True},
        {"command": [sys.executable], "url": "http://example.com"},
    ]
    for config in bad_configs:
        with pytest.raises(LspConfigError):
            Runtime(tmp_path / "invalid", lsp_server=config)  # type: ignore[arg-type]

    for bad_raw in ("[not json", str(tmp_path / "missing-lsp.json"), "   ", "[]"):
        with pytest.raises(LspConfigError):
            Runtime(tmp_path / "invalid-raw", lsp_config=bad_raw)
    with pytest.raises(LspConfigError):
        Runtime(
            tmp_path / "both",
            lsp_server=valid,
            lsp_config=valid,
        )

    # Source: HELLEN_LSP_CONFIG file path.
    config_path = tmp_path / "lsp.json"
    config_path.write_text(json.dumps(valid), encoding="utf-8")
    monkeypatch.setenv("HELLEN_LSP_CONFIG", str(config_path))
    runtime = Runtime(tmp_path / "env-lsp")
    info = await runtime.start()
    try:
        assert "lsp" in info.capabilities
        assert "lsp.query" in [item["name"] for item in info.tools]
        lsp_meta = _dict(info.lsp)
        lsp_server_meta = _dict(info.lsp["server"])
        assert lsp_meta["enabled"] is True
        assert lsp_server_meta["server_id"] == "lsp"
        assert lsp_server_meta["language_id"] == "python"
        assert lsp_server_meta["timeout_s"] == 5.0
        assert lsp_server_meta["root"] == str(workspace)
        assert lsp_server_meta["cwd"] == str(workspace)
        assert lsp_meta["tools"] == ["lsp.query"]
        assert "command" not in lsp_server_meta
        assert "args" not in lsp_server_meta
        assert "env" not in lsp_server_meta
        assert "url" not in lsp_server_meta
        assert info.lsp_enabled is True
        assert info.lsp_server == lsp_server_meta
        ready = ready_payload(info)
        assert ready["lsp"] == info.lsp
        assert ready["lsp_enabled"] is True
        assert ready["lsp_server"] == lsp_server_meta
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=info.token,
        )
        assert status == 200
        assert caps["lsp"] == info.lsp
        assert caps["lsp_enabled"] is True
        assert caps["lsp_server"] == lsp_server_meta
        assert caps["config"]["lsp"] == info.lsp
        assert "lsp" in caps["capabilities"]
        assert "lsp.query" in [item["name"] for item in caps["tools"]]
        for surface in (
            json.dumps(info.lsp),
            json.dumps(info.lsp_server),
            json.dumps(info.tools),
            json.dumps(ready),
            json.dumps(caps),
            repr(info),
        ):
            assert "lsp-env-secret-123" not in surface
            assert "lsp-extra-secret-456" not in surface
            assert "LSP_TOKEN" not in surface
    finally:
        runtime.stop()

    # Source: Runtime(lsp_config=JSON string) and direct LspServerConfig object.
    runtime_json = Runtime(tmp_path / "json-lsp", lsp_config=json.dumps(valid))
    info_json = await runtime_json.start()
    try:
        assert "lsp.query" in [item["name"] for item in info_json.tools]
        assert _dict(info_json.lsp["server"])["language_id"] == "python"
    finally:
        runtime_json.stop()

    config_obj = LspServerConfig(
        server_id="obj-lsp",
        command=[sys.executable],
        args=[str(LSP_SCRIPT), str(pid_file), str(log_file)],
        cwd=workspace,
        root=workspace,
        timeout_s=5,
        language_id="python",
    )
    runtime_obj = Runtime(tmp_path / "obj-lsp", lsp_server=config_obj)
    info_obj = await runtime_obj.start()
    try:
        assert "lsp.query" in [item["name"] for item in info_obj.tools]
        obj_server = _dict(info_obj.lsp["server"])
        assert obj_server["server_id"] == "obj-lsp"
        assert obj_server["language_id"] == "python"
    finally:
        runtime_obj.stop()


async def test_fake_lsp_query_cleanup_reopen_and_unavailable_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    workspace = _make_workspace(tmp_path)
    pid_file = tmp_path / "lsp.pid"
    log_file = tmp_path / "lsp.log.jsonl"
    config = _lsp_config(workspace, pid_file, log_file)

    # Opt-in: unconfigured runtime exposes no lsp tool/capability.
    plain = Runtime(tmp_path / "plain")
    plain_info = await plain.start()
    try:
        assert "lsp.query" not in [item["name"] for item in plain_info.tools]
        assert "lsp" not in plain_info.capabilities
        assert plain_info.lsp["enabled"] is False
        assert plain_info.lsp["server"] is None
        assert plain_info.lsp["servers"] == []
        assert plain.lsp_tool is None
    finally:
        plain.stop()

    runtime = Runtime(tmp_path / "lsp", lsp_server=config)
    await runtime.start()
    try:
        assert runtime.lsp_tool is not None
        assert runtime.lsp_config is not None
        assert not pid_file.exists()
        result = await runtime._call_on_loop(
            runtime.lsp_tool.call(
                ToolCall(
                    id="lsp-symbols",
                    name="lsp.query",
                    arguments={"method": "workspace_symbol", "query": "Demo"},
                ),
                ToolContext(cwd=str(workspace)),
            )
        )
        assert result.ok is True
        assert isinstance(result.output, dict)
        assert result.output["symbols"][0]["name"] == "Demo"
        definition = await runtime._call_on_loop(
            runtime.lsp_tool.call(
                ToolCall(
                    id="lsp-def",
                    name="lsp.query",
                    arguments={
                        "method": "definition",
                        "path": "main.py",
                        "position": {"line": 1, "column": 1},
                    },
                ),
                ToolContext(cwd=str(workspace)),
            )
        )
        assert definition.ok is True
        assert isinstance(definition.output, dict)
        assert definition.output["locations"][0]["uri"].endswith("/main.py")
        assert pid_file.exists()
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert _pid_alive(pid)
        methods = [entry.get("method") for entry in _read_log(log_file)]
        assert "initialize" in methods
        assert "initialized" in methods
        assert "workspace/symbol" in methods
        assert "textDocument/definition" in methods
    finally:
        runtime.stop()
    assert await _wait_dead(pid)
    methods_after_stop = [entry.get("method") for entry in _read_log(log_file)]
    assert "shutdown" in methods_after_stop
    assert "exit" in methods_after_stop

    # Reopen starts a fresh LSP process; stop cleans it up again.
    reopened = Runtime(tmp_path / "lsp-reopen", lsp_server=config)
    reopened_info = await reopened.start()
    try:
        assert "lsp.query" in [item["name"] for item in reopened_info.tools]
        assert reopened.lsp_tool is not None
        result = await reopened._call_on_loop(
            reopened.lsp_tool.call(
                ToolCall(
                    id="lsp-reopen",
                    name="lsp.query",
                    arguments={"method": "workspace_symbol", "query": "Again"},
                ),
                ToolContext(cwd=str(workspace)),
            )
        )
        assert result.ok is True
        pid2 = int(pid_file.read_text(encoding="utf-8"))
        assert pid2 != pid
        assert _pid_alive(pid2)
    finally:
        reopened.stop()
    assert await _wait_dead(pid2)
    exit_count = sum(1 for entry in _read_log(log_file) if entry.get("method") == "exit")
    assert exit_count >= 2

    # Unavailable LSP fails closed as tool error, never crashes runtime.
    missing_root = tmp_path / "missing-root"
    unavailable_config = _lsp_config(
        workspace,
        tmp_path / "unavailable.pid",
        tmp_path / "unavailable.log",
        root=missing_root,
    )
    unavailable = Runtime(tmp_path / "lsp-unavailable", lsp_server=unavailable_config)
    await unavailable.start()
    try:
        assert unavailable.lsp_tool is not None
        result = await unavailable._call_on_loop(
            unavailable.lsp_tool.call(
                ToolCall(
                    id="lsp-unavailable",
                    name="lsp.query",
                    arguments={"method": "workspace_symbol", "query": "X"},
                ),
                ToolContext(cwd=str(workspace)),
            )
        )
        assert result.ok is False
        assert result.error_code == "unavailable"
        assert not (tmp_path / "unavailable.pid").exists()
    finally:
        unavailable.stop()
