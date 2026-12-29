"""tau: read-only Editor workspace API over session cwd."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    SCOPE_WORKSPACE_READ,
    ClientToken,
)
from hellen_runtime.workspace import MAX_WORKSPACE_FILE_BYTES


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_TOOL_AUDIT_LOG",
        "HELLEN_TOOL_MAX_RESULT_TOKENS",
        "HELLEN_SHELL_MODE",
        "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
        "HELLEN_SHELL_RLIMITS",
    ):
        monkeypatch.delenv(name, raising=False)


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, Any] | None = None,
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


async def _create_session(info: Any, cwd: str) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": cwd},
    )
    assert status == 201
    return str(created["id"])


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("Hello\nмир\n", encoding="utf-8")
    subdir = root / "subdir"
    subdir.mkdir()
    (subdir / "nested.txt").write_text("nested content", encoding="utf-8")
    (root / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02")
    (root / "big.txt").write_bytes(b"x" * (MAX_WORKSPACE_FILE_BYTES + 1))
    unreadable = root / "secret.txt"
    unreadable.write_text("do-not-read", encoding="utf-8")
    unreadable.chmod(0o000)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    (root / "escape.txt").symlink_to(outside)
    (root / "escape-dir").symlink_to(tmp_path)
    (root / "inner-link.txt").symlink_to(root / "notes.txt")
    return root, outside, unreadable


async def test_workspace_list_read_security_scope_and_root_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "workspace-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    root, outside, unreadable = _setup_workspace(tmp_path)
    workspace_reader = "workspace-reader"
    sessions_reader = "sessions-reader"
    sessions_writer = "sessions-writer"
    client_tokens = {
        workspace_reader: ClientToken(
            "wr",
            "user:wr",
            frozenset({SCOPE_WORKSPACE_READ}),
        ),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
        sessions_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SESSIONS_WRITE}),
        ),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        assert "workspace.read" in info.capabilities
        assert "workspace" in info.capabilities
        sid = await _create_session(info, str(root))
        workspace_base = info.api_url + f"/api/v1/sessions/{sid}/workspace"

        # List root directory with workspace.read token.
        status, listed = _request(workspace_base, token=workspace_reader)
        assert status == 200
        assert listed["session_id"] == sid
        assert listed["root"] == str(root.resolve())
        assert listed["path"] == "."
        assert listed["count"] == len(listed["entries"])
        entries = {entry["name"]: entry for entry in listed["entries"]}
        assert set(entries) == {
            "notes.txt",
            "subdir",
            "image.bin",
            "big.txt",
            "secret.txt",
            "escape.txt",
            "escape-dir",
            "inner-link.txt",
        }
        assert all(
            set(entry) == {"name", "type", "size", "readable"} for entry in listed["entries"]
        )
        assert entries["notes.txt"] == {
            "name": "notes.txt",
            "type": "file",
            "size": len("Hello\nмир\n".encode()),
            "readable": True,
        }
        assert entries["subdir"] == {
            "name": "subdir",
            "type": "dir",
            "size": None,
            "readable": True,
        }
        assert entries["secret.txt"]["readable"] is False
        assert entries["big.txt"]["size"] == MAX_WORKSPACE_FILE_BYTES + 1
        assert entries["escape.txt"]["type"] == "symlink"
        assert entries["escape.txt"]["readable"] is False
        assert entries["escape-dir"]["type"] == "symlink"
        assert entries["escape-dir"]["readable"] is False
        assert entries["inner-link.txt"]["type"] == "symlink"
        assert entries["inner-link.txt"]["readable"] is True
        serialized_list = json.dumps(listed)
        assert "Hello" not in serialized_list
        assert "outside-secret" not in serialized_list
        assert secret not in serialized_list

        # List subdirectory.
        status, sub = _request(
            workspace_base + "?path=subdir",
            token=workspace_reader,
        )
        assert status == 200
        assert sub["path"] == "subdir"
        assert sub["root"] == str(root.resolve())
        assert [entry["name"] for entry in sub["entries"]] == ["nested.txt"]
        status, dot = _request(
            workspace_base + "?path=.",
            token=workspace_reader,
        )
        assert status == 200
        assert dot["path"] == "."

        # File read UTF-8; safe payload with content/text/size/encoding.
        status, read = _request(
            workspace_base + "/file?path=notes.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert read["session_id"] == sid
        assert read["root"] == str(root.resolve())
        assert read["path"] == "notes.txt"
        assert read["content"] == "Hello\nмир\n"
        assert read["text"] == "Hello\nмир\n"
        assert read["size"] == len("Hello\nмир\n".encode())
        assert read["encoding"] == "utf-8"
        assert secret not in json.dumps(read)
        status, nested = _request(
            workspace_base + "/file?path=subdir/nested.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert nested["content"] == "nested content"
        assert nested["path"] == "subdir/nested.txt"
        status, inner_link = _request(
            workspace_base + "/file?path=inner-link.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert inner_link["content"] == "Hello\nмир\n"
        assert inner_link["path"] == "inner-link.txt"

        # Missing/dir/invalid path/binary/size/unreadable errors.
        status, missing = _request(
            workspace_base + "/file?path=missing.txt",
            token=workspace_reader,
        )
        assert status == 404
        assert missing["code"] == "path_not_found"
        status, is_dir = _request(
            workspace_base + "/file?path=subdir",
            token=workspace_reader,
        )
        assert status == 400
        assert is_dir["code"] == "not_a_file"
        status, list_missing = _request(
            workspace_base + "?path=missing-dir",
            token=workspace_reader,
        )
        assert status == 404
        assert list_missing["code"] == "path_not_found"
        status, list_file = _request(
            workspace_base + "?path=notes.txt",
            token=workspace_reader,
        )
        assert status == 400
        assert list_file["code"] == "not_a_directory"
        for suffix in (
            "?path=../outside.txt",
            "?path=subdir/../../outside.txt",
            "?path=/etc/passwd",
            "?path=..%5Coutside.txt",
            "?path=escape-dir",
        ):
            status, problem = _request(workspace_base + suffix, token=workspace_reader)
            assert status == 400, suffix
            assert problem["code"] == "invalid_path"
        for suffix in (
            "?path=../outside.txt",
            "?path=subdir/../../outside.txt",
            "?path=/etc/passwd",
            "?path=escape.txt",
            "?path=bad%00path",
        ):
            status, problem = _request(
                workspace_base + "/file" + suffix,
                token=workspace_reader,
            )
            assert status == 400, suffix
            assert problem["code"] == "invalid_path"
            assert "outside-secret" not in json.dumps(problem)
        status, no_path = _request(
            workspace_base + "/file",
            token=workspace_reader,
        )
        assert status == 400
        assert no_path["code"] == "invalid_path"
        status, binary = _request(
            workspace_base + "/file?path=image.bin",
            token=workspace_reader,
        )
        assert status == 415
        assert binary["code"] == "binary_file"
        assert "PNG" not in json.dumps(binary)
        status, too_large = _request(
            workspace_base + "/file?path=big.txt",
            token=workspace_reader,
        )
        assert status == 413
        assert too_large["code"] == "file_too_large"
        status, unreadable_read = _request(
            workspace_base + "/file?path=secret.txt",
            token=workspace_reader,
        )
        assert status == 403
        assert unreadable_read["code"] == "permission_denied"

        # Scope: sessions.read / sessions.write are forbidden; workspace.read required.
        for token in (sessions_reader, sessions_writer):
            status, forbidden = _request(workspace_base, token=token)
            assert status == 403
            assert forbidden["code"] == "forbidden"
            status, forbidden = _request(
                workspace_base + "/file?path=notes.txt",
                token=token,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        status, forbidden = _request(
            workspace_base + "/file?path=notes.txt",
            token=sessions_writer,
        )
        assert status == 403

        # Read-only methods and unknown workspace subpaths.
        for suffix, payload in (
            ("", {"path": "x"}),
            ("/file?path=notes.txt", {"content": "x"}),
        ):
            status, problem = _request(
                workspace_base + suffix,
                method="POST",
                token=workspace_reader,
                payload=payload,
            )
            assert status == 405
            assert problem["code"] == "method_not_allowed"
        status, unknown = _request(
            workspace_base + "/unknown",
            token=workspace_reader,
        )
        assert status == 404
        assert unknown["code"] == "not_found"

        # Missing session -> 404.
        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/workspace",
            token=workspace_reader,
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        status, missing_session_file = _request(
            info.api_url + "/api/v1/sessions/missing/workspace/file?path=x",
            token=workspace_reader,
        )
        assert status == 404
        assert missing_session_file["code"] == "session_not_found"

        # Root/cwd validation: missing directory, regular file, relative cwd.
        missing_root_sid = await _create_session(info, str(tmp_path / "no-such-dir"))
        status, bad_root = _request(
            info.api_url + f"/api/v1/sessions/{missing_root_sid}/workspace",
            token=workspace_reader,
        )
        assert status == 400
        assert bad_root["code"] == "workspace_root_invalid"
        file_root_sid = await _create_session(info, str(root / "notes.txt"))
        status, file_root = _request(
            info.api_url + f"/api/v1/sessions/{file_root_sid}/workspace",
            token=workspace_reader,
        )
        assert status == 400
        assert file_root["code"] == "workspace_root_invalid"
        relative_sid = await _create_session(info, "relative/workspace")
        status, relative_root = _request(
            info.api_url + f"/api/v1/sessions/{relative_sid}/workspace/file?path=x",
            token=workspace_reader,
        )
        assert status == 400
        assert relative_root["code"] == "workspace_root_invalid"

        # Read-only: files unchanged after API reads.
        assert (root / "notes.txt").read_text(encoding="utf-8") == "Hello\nмир\n"
        assert outside.read_text(encoding="utf-8") == "outside-secret"
    finally:
        unreadable.chmod(0o644)
        runtime.stop()

    # Reopen: session/root still works; new files visible.
    (root / "after-reopen.txt").write_text("reopened", encoding="utf-8")
    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        workspace_base = reopened_info.api_url + f"/api/v1/sessions/{sid}/workspace"
        status, listed = _request(workspace_base, token=workspace_reader)
        assert status == 200
        assert "after-reopen.txt" in [entry["name"] for entry in listed["entries"]]
        status, read = _request(
            workspace_base + "/file?path=after-reopen.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert read["content"] == "reopened"
    finally:
        reopened.stop()
