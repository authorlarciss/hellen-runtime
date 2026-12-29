"""tau: Editor workspace file delete and move endpoints."""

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
    SCOPE_WORKSPACE_WRITE,
    ClientToken,
)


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


async def test_workspace_delete_file_security_scope_permission_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "workspace-delete-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    root = tmp_path / "workspace"
    root.mkdir()
    subdir = root / "subdir"
    subdir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside)
    inner_target = root / "inner-target.txt"
    inner_target.write_text("inner-target", encoding="utf-8")
    inner_link = root / "inner-link.txt"
    inner_link.symlink_to(inner_target)
    escape_dir = root / "escape-dir"
    escape_dir.symlink_to(tmp_path)
    readonly_dir = root / "readonly-dir"
    readonly_dir.mkdir()
    readonly_file = readonly_dir / "protected.txt"
    readonly_file.write_text("protected", encoding="utf-8")
    (root / "already-delete.txt").write_text("delete me", encoding="utf-8")
    (root / "reopen-delete.txt").write_text("delete after reopen", encoding="utf-8")
    reader = "workspace-reader"
    writer = "workspace-writer"
    sessions_reader = "sessions-reader"
    sessions_writer = "sessions-writer"
    client_tokens = {
        reader: ClientToken("wr", "user:wr", frozenset({SCOPE_WORKSPACE_READ})),
        writer: ClientToken("ww", "user:ww", frozenset({SCOPE_WORKSPACE_WRITE})),
        sessions_reader: ClientToken("sr", "user:sr", frozenset({SCOPE_SESSIONS_READ})),
        sessions_writer: ClientToken("sw", "user:sw", frozenset({SCOPE_SESSIONS_WRITE})),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        sid = await _create_session(info, str(root))
        workspace_base = info.api_url + f"/api/v1/sessions/{sid}/workspace"
        file_url = workspace_base + "/file"

        # Scope: workspace.write required; read/sessions forbidden.
        for token in (reader, sessions_reader, sessions_writer):
            status, forbidden = _request(
                file_url + "?path=already-delete.txt",
                method="DELETE",
                token=token,
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        assert (root / "already-delete.txt").exists()

        # Successful delete returns safe path/deleted payload.
        status, deleted = _request(
            file_url + "?path=already-delete.txt",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert set(deleted) == {"session_id", "root", "path", "deleted"}
        assert deleted["session_id"] == sid
        assert deleted["root"] == str(root.resolve())
        assert deleted["path"] == "already-delete.txt"
        assert deleted["deleted"] is True
        assert not (root / "already-delete.txt").exists()
        assert secret not in json.dumps(deleted)
        status, read_deleted = _request(
            file_url + "?path=already-delete.txt",
            token=reader,
        )
        assert status == 404
        assert read_deleted["code"] == "path_not_found"

        # Readonly file inside writable parent can be deleted.
        readonly_file.chmod(0o444)
        status, deleted_readonly = _request(
            file_url + "?path=readonly-dir/protected.txt",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert deleted_readonly["deleted"] is True
        assert not readonly_file.exists()

        # Missing/dir/traversal/symlink errors with no changes.
        status, missing = _request(
            file_url + "?path=missing.txt",
            method="DELETE",
            token=writer,
        )
        assert status == 404
        assert missing["code"] == "path_not_found"
        status, is_dir = _request(
            file_url + "?path=subdir",
            method="DELETE",
            token=writer,
        )
        assert status == 400
        assert is_dir["code"] == "not_a_file"
        assert subdir.is_dir()
        for suffix in (
            "?path=../outside.txt",
            "?path=subdir/../../outside.txt",
            "?path=/etc/passwd",
            "?path=..%5Coutside.txt",
            "?path=bad%00path",
            "?path=escape.txt",
            "?path=inner-link.txt",
            "?path=escape-dir/outside.txt",
        ):
            status, problem = _request(
                file_url + suffix,
                method="DELETE",
                token=writer,
            )
            assert status == 400, suffix
            assert problem["code"] == "invalid_path"
        assert outside.read_text(encoding="utf-8") == "outside-secret"
        assert escape_link.is_symlink()
        assert inner_link.is_symlink()
        assert inner_target.read_text(encoding="utf-8") == "inner-target"
        status, no_path = _request(
            file_url,
            method="DELETE",
            token=writer,
        )
        assert status == 400
        assert no_path["code"] == "invalid_path"

        # Readonly parent directory -> 403, file remains.
        (root / "protected-parent").mkdir()
        protected = root / "protected-parent" / "file.txt"
        protected.write_text("keep", encoding="utf-8")
        (root / "protected-parent").chmod(0o555)
        try:
            status, permission = _request(
                file_url + "?path=protected-parent/file.txt",
                method="DELETE",
                token=writer,
            )
            assert status == 403
            assert permission["code"] == "permission_denied"
            assert protected.read_text(encoding="utf-8") == "keep"
        finally:
            (root / "protected-parent").chmod(0o755)

        # Wrong methods / invalid session/root.
        status, method_problem = _request(
            workspace_base,
            method="DELETE",
            token=writer,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"
        status, move_delete = _request(
            workspace_base + "/move",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 405
        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/workspace/file?path=x",
            method="DELETE",
            token=writer,
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        bad_root_sid = await _create_session(info, str(tmp_path / "missing-root"))
        status, bad_root = _request(
            info.api_url + f"/api/v1/sessions/{bad_root_sid}/workspace/file?path=x",
            method="DELETE",
            token=writer,
        )
        assert status == 400
        assert bad_root["code"] == "workspace_root_invalid"
        # Delete reopen target only after other checks.
        status, deleted_reopen = _request(
            file_url + "?path=reopen-delete.txt",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert deleted_reopen["deleted"] is True
    finally:
        (root / "protected-parent").chmod(0o755)
        runtime.stop()

    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        file_url = reopened_info.api_url + f"/api/v1/sessions/{sid}/workspace/file"
        assert not (root / "reopen-delete.txt").exists()
        status, missing_after = _request(
            file_url + "?path=reopen-delete.txt",
            token=reader,
        )
        assert status == 404
        status, created_after = _request(
            file_url + "?path=reopen-delete.txt",
            method="PUT",
            token=writer,
            payload={"content": "created later"},
        )
        assert status == 200
        assert (root / "reopen-delete.txt").read_text(encoding="utf-8") == "created later"
    finally:
        reopened.stop()


async def test_workspace_move_files_dirs_security_scope_permission_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "workspace-move-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source.txt").write_text("move me", encoding="utf-8")
    (root / "existing.txt").write_text("existing", encoding="utf-8")
    dir_source = root / "dir-source"
    dir_source.mkdir()
    (dir_source / "child.txt").write_text("child", encoding="utf-8")
    subdir = root / "subdir"
    subdir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside)
    inner_target = root / "inner-target.txt"
    inner_target.write_text("inner-target", encoding="utf-8")
    inner_link = root / "inner-link.txt"
    inner_link.symlink_to(inner_target)
    broken_link = root / "broken-link"
    broken_link.symlink_to(root / "no-such-target")
    escape_dir = root / "escape-dir"
    escape_dir.symlink_to(tmp_path)
    (root / "reopen-source.txt").write_text("reopen move", encoding="utf-8")
    reader = "workspace-reader"
    writer = "workspace-writer"
    sessions_reader = "sessions-reader"
    sessions_writer = "sessions-writer"
    client_tokens = {
        reader: ClientToken("wr", "user:wr", frozenset({SCOPE_WORKSPACE_READ})),
        writer: ClientToken("ww", "user:ww", frozenset({SCOPE_WORKSPACE_WRITE})),
        sessions_reader: ClientToken("sr", "user:sr", frozenset({SCOPE_SESSIONS_READ})),
        sessions_writer: ClientToken("sw", "user:sw", frozenset({SCOPE_SESSIONS_WRITE})),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        sid = await _create_session(info, str(root))
        workspace_base = info.api_url + f"/api/v1/sessions/{sid}/workspace"
        move_url = workspace_base + "/move"

        # Scope: workspace.write required; sessions/read forbidden.
        for token in (reader, sessions_reader, sessions_writer):
            status, forbidden = _request(
                move_url,
                method="POST",
                token=token,
                payload={
                    "source_path": "source.txt",
                    "destination_path": "moved.txt",
                },
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        assert (root / "source.txt").exists()

        # Move a file atomically and return safe source/destination payload.
        status, moved = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "source.txt",
                "destination_path": "moved.txt",
            },
        )
        assert status == 200
        assert set(moved) == {
            "session_id",
            "root",
            "source",
            "destination",
            "source_path",
            "destination_path",
        }
        assert moved["session_id"] == sid
        assert moved["root"] == str(root.resolve())
        assert moved["source"] == moved["source_path"] == "source.txt"
        assert moved["destination"] == moved["destination_path"] == "moved.txt"
        assert not (root / "source.txt").exists()
        assert (root / "moved.txt").read_text(encoding="utf-8") == "move me"
        assert secret not in json.dumps(moved)
        status, read_moved = _request(
            workspace_base + "/file?path=moved.txt",
            token=reader,
        )
        assert status == 200
        assert read_moved["content"] == "move me"

        # Move a directory (supported) preserves contents.
        status, moved_dir = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "dir-source",
                "destination_path": "dir-moved",
            },
        )
        assert status == 200
        assert moved_dir["source"] == "dir-source"
        assert moved_dir["destination"] == "dir-moved"
        assert not dir_source.exists()
        assert (root / "dir-moved" / "child.txt").read_text(encoding="utf-8") == "child"

        # Destination must not exist (file/dir/broken symlink) -> 409, no changes.
        for source_path, destination_path in (
            ("moved.txt", "existing.txt"),
            ("moved.txt", "subdir"),
            ("moved.txt", "broken-link"),
        ):
            status, exists = _request(
                move_url,
                method="POST",
                token=writer,
                payload={
                    "source_path": source_path,
                    "destination_path": destination_path,
                },
            )
            assert status == 409, (source_path, destination_path)
            assert exists["code"] == "destination_exists"
        assert (root / "moved.txt").read_text(encoding="utf-8") == "move me"
        assert (root / "existing.txt").read_text(encoding="utf-8") == "existing"
        assert subdir.is_dir()
        assert broken_link.is_symlink()

        # Missing source/destination parent, non-dir parent, cycles.
        status, missing_source = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "missing.txt",
                "destination_path": "dest.txt",
            },
        )
        assert status == 404
        assert missing_source["code"] == "path_not_found"
        status, missing_parent = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "moved.txt",
                "destination_path": "missing-dir/dest.txt",
            },
        )
        assert status == 404
        assert missing_parent["code"] == "path_not_found"
        status, file_parent = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "moved.txt",
                "destination_path": "existing.txt/dest.txt",
            },
        )
        assert status == 400
        assert file_parent["code"] == "not_a_directory"
        status, same_path = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "moved.txt",
                "destination_path": "moved.txt",
            },
        )
        assert status == 400
        assert same_path["code"] == "invalid_path"
        status, inside_source = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "dir-moved",
                "destination_path": "dir-moved/inside.txt",
            },
        )
        assert status == 400
        assert inside_source["code"] == "invalid_path"
        assert (root / "dir-moved" / "child.txt").exists()

        # Path traversal / symlink source & parent escape -> 400, outside intact.
        for source_path, destination_path in (
            ("../outside.txt", "x.txt"),
            ("moved.txt", "../escaped.txt"),
            ("/etc/passwd", "x.txt"),
            ("moved.txt", "/tmp/escaped.txt"),
            ("..\\outside.txt", "x.txt"),
            ("moved.txt", "bad\x00dest.txt"),
            ("bad\x00source.txt", "x.txt"),
            ("escape.txt", "x.txt"),
            ("inner-link.txt", "x.txt"),
            ("moved.txt", "escape-dir/new.txt"),
        ):
            status, problem = _request(
                move_url,
                method="POST",
                token=writer,
                payload={
                    "source_path": source_path,
                    "destination_path": destination_path,
                },
            )
            assert status == 400, (source_path, destination_path)
            assert problem["code"] == "invalid_path"
        assert outside.read_text(encoding="utf-8") == "outside-secret"
        assert escape_link.is_symlink()
        assert inner_link.is_symlink()
        assert inner_target.read_text(encoding="utf-8") == "inner-target"
        assert not (tmp_path / "new.txt").exists()
        assert not (tmp_path / "escaped.txt").exists()

        # Invalid bodies / methods / session / root.
        for payload in (
            {},
            {"source_path": "moved.txt"},
            {"destination_path": "dest.txt"},
            {"source_path": 123, "destination_path": "dest.txt"},
            {"source_path": "moved.txt", "destination_path": "dest.txt", "unknown": 1},
        ):
            status, problem = _request(
                move_url,
                method="POST",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] in {"bad_request", "invalid_path"}
        status, method_problem = _request(
            move_url,
            method="GET",
            token=info.token,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"
        status, put_problem = _request(
            move_url,
            method="PUT",
            token=writer,
            payload={"source_path": "moved.txt", "destination_path": "dest.txt"},
        )
        assert status == 405
        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/workspace/move",
            method="POST",
            token=writer,
            payload={"source_path": "a", "destination_path": "b"},
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        bad_root_sid = await _create_session(info, str(tmp_path / "missing-root"))
        status, bad_root = _request(
            info.api_url + f"/api/v1/sessions/{bad_root_sid}/workspace/move",
            method="POST",
            token=writer,
            payload={"source_path": "a", "destination_path": "b"},
        )
        assert status == 400
        assert bad_root["code"] == "workspace_root_invalid"

        # Permission denied parent -> 403, no partial move.
        protected_dir = root / "protected-dir"
        protected_dir.mkdir()
        protected_file = protected_dir / "source.txt"
        protected_file.write_text("protected", encoding="utf-8")
        protected_dir.chmod(0o555)
        try:
            status, permission = _request(
                move_url,
                method="POST",
                token=writer,
                payload={
                    "source_path": "protected-dir/source.txt",
                    "destination_path": "protected-out.txt",
                },
            )
            assert status == 403
            assert permission["code"] == "permission_denied"
            assert protected_file.read_text(encoding="utf-8") == "protected"
            assert not (root / "protected-out.txt").exists()
        finally:
            protected_dir.chmod(0o755)

        # Move persisted through reopen.
        status, moved_reopen = _request(
            move_url,
            method="POST",
            token=writer,
            payload={
                "source_path": "reopen-source.txt",
                "destination_path": "reopen-dest.txt",
            },
        )
        assert status == 200
        assert moved_reopen["destination"] == "reopen-dest.txt"
    finally:
        protected_dir_path = root / "protected-dir"
        if protected_dir_path.exists():
            protected_dir_path.chmod(0o755)
        runtime.stop()

    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        workspace_base = reopened_info.api_url + f"/api/v1/sessions/{sid}/workspace"
        assert not (root / "reopen-source.txt").exists()
        assert (root / "reopen-dest.txt").read_text(encoding="utf-8") == "reopen move"
        status, read_dest = _request(
            workspace_base + "/file?path=reopen-dest.txt",
            token=reader,
        )
        assert status == 200
        assert read_dest["content"] == "reopen move"
        status, moved_after = _request(
            workspace_base + "/move",
            method="POST",
            token=writer,
            payload={
                "source_path": "reopen-dest.txt",
                "destination_path": "reopen-final.txt",
            },
        )
        assert status == 200
        assert (root / "reopen-final.txt").read_text(encoding="utf-8") == "reopen move"
    finally:
        reopened.stop()
