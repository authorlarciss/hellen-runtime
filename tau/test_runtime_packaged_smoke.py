"""tau: packaged onefile sidecar smoke for first-party notes plugin."""

from __future__ import annotations

import json
import select
import subprocess
from pathlib import Path

import pytest

BINARY = Path(__file__).resolve().parents[1] / "dist" / "hellen-runtime"


@pytest.mark.skipif(not BINARY.exists(), reason="packaged sidecar not built")
def test_packaged_sidecar_discovers_notes_and_media_plugins(tmp_path: Path) -> None:
    process = subprocess.Popen(
        [str(BINARY), "--data-dir", str(tmp_path / "data")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        ready_line = ""
        deadline = 60.0
        import time

        started = time.monotonic()
        while time.monotonic() - started < deadline:
            ready, _, _ = select.select([process.stdout], [], [], 0.5)
            if ready:
                ready_line = process.stdout.readline()
                if ready_line:
                    break
            if process.poll() is not None:
                stderr = process.stderr.read() if process.stderr is not None else ""
                raise AssertionError(f"packaged sidecar exited {process.returncode}: {stderr}")
        assert ready_line, "packaged sidecar did not print ready JSON"
        payload = json.loads(ready_line)
        capabilities = payload["capabilities"]
        assert "tool_plugins" in capabilities
        tool_names = {item["name"] for item in payload["tools"]}
        assert {
            "notes.find",
            "notes.read",
            "notes.list_templates",
            "notes.create",
            "notes.update",
            "media.find",
            "media.read",
            "media.import",
        } <= tool_names
        available_types = payload["available_archive_types"]
        assert available_types.get("hellen.session") == "1"
        assert available_types.get("hellen.notes") == "1"
        assert available_types.get("hellen.media") == "1"
        tool_plugins = payload["tool_plugins"]
        assert tool_plugins["available_archive_types"] == available_types
        available_names = tool_plugins["available_names"]
        assert "hellen.notes.tools" in available_names
        assert "hellen.media.tools" in available_names
        rejected_names = tool_plugins["rejected_names"]
        assert "hellen.notes.tools" not in rejected_names
        assert "hellen.media.tools" not in rejected_names
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
