"""tau: Editor workspace write endpoint (atomic PUT, sha256 CAS, scopes)."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    ALL_SCOPES,
    SCOPE_SESSIONS_READ,
    SCOPE_SESSIONS_WRITE,
    SCOPE_WORKSPACE_READ,
    SCOPE_WORKSPACE_WRITE,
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


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _workspace_files(root: Path) -> set[str]:
    return {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.name.startswith(".workspace-")
    }


async def test_workspace_write_create_update_sha_cas_mode_scope_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "workspace-write-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    root = tmp_path / "workspace"
    root.mkdir()
    subdir = root / "subdir"
    subdir.mkdir()
    existing = root / "existing.txt"
    existing.write_text("old", encoding="utf-8")
    existing.chmod(0o640)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    (root / "escape.txt").symlink_to(outside)
    (root / "inner-link.txt").symlink_to(existing)
    (root / "escape-dir").symlink_to(tmp_path)
    workspace_reader = "workspace-reader"
    workspace_writer = "workspace-writer"
    workspace_both = "workspace-both"
    sessions_reader = "sessions-reader"
    sessions_writer = "sessions-writer"
    client_tokens = {
        workspace_reader: ClientToken("wr", "user:wr", frozenset({SCOPE_WORKSPACE_READ})),
        workspace_writer: ClientToken("ww", "user:ww", frozenset({SCOPE_WORKSPACE_WRITE})),
        workspace_both: ClientToken(
            "wb",
            "user:wb",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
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
    assert SCOPE_WORKSPACE_WRITE == "workspace.write"
    assert SCOPE_WORKSPACE_WRITE in ALL_SCOPES
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        assert "workspace.write" in info.capabilities
        sid = await _create_session(info, str(root))
        workspace_base = info.api_url + f"/api/v1/sessions/{sid}/workspace"
        file_url = workspace_base + "/file"

        # Scope enforcement: dedicated workspace.read vs workspace.write.
        for token in (workspace_reader, sessions_reader, sessions_writer):
            status, forbidden = _request(
                file_url + "?path=created.txt",
                method="PUT",
                token=token,
                payload={"content": "denied"},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        assert not (root / "created.txt").exists()
        for token in (workspace_writer, sessions_reader, sessions_writer):
            status, forbidden = _request(
                workspace_base,
                token=token,
            )
            assert status == 403, token
            status, forbidden = _request(
                file_url + "?path=existing.txt",
                token=token,
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        # workspace_both can read and write.
        status, read_initial = _request(
            file_url + "?path=existing.txt",
            token=workspace_both,
        )
        assert status == 200
        assert read_initial["content"] == "old"
        assert read_initial["sha256"] == _sha("old")

        # Create new file (UTF-8) with sha256 response.
        created_text = "Hello\nмир\n"
        status, created = _request(
            file_url + "?path=created.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": created_text},
        )
        assert status == 200
        assert created["session_id"] == sid
        assert created["root"] == str(root.resolve())
        assert created["path"] == "created.txt"
        assert created["size"] == len(created_text.encode("utf-8"))
        assert created["sha256"] == _sha(created_text)
        assert created["encoding"] == "utf-8"
        assert created["created"] is True
        assert "content" not in created
        assert secret not in json.dumps(created)
        assert (root / "created.txt").read_text(encoding="utf-8") == created_text
        status, read_created = _request(
            file_url + "?path=created.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert read_created["content"] == created_text
        assert read_created["sha256"] == created["sha256"]
        assert read_created["size"] == created["size"]

        # Nested create allowed when parent exists inside root.
        status, nested = _request(
            file_url + "?path=subdir/nested.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "nested"},
        )
        assert status == 200
        assert nested["path"] == "subdir/nested.txt"
        assert nested["created"] is True
        assert (subdir / "nested.txt").read_text(encoding="utf-8") == "nested"

        # Update existing preserves mode and uses sha256 CAS when provided.
        old_sha = _sha("old")
        mode_before = stat.S_IMODE(existing.stat().st_mode)
        assert mode_before == 0o640
        status, updated = _request(
            file_url + "?path=existing.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "updated", "expected_sha256": old_sha.upper()},
        )
        assert status == 200
        assert updated["created"] is False
        assert updated["sha256"] == _sha("updated")
        assert updated["size"] == len("updated")
        assert existing.read_text(encoding="utf-8") == "updated"
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640
        assert _workspace_files(root) == set()
        new_sha = updated["sha256"]

        # Stale expected_sha256 -> 409; original unchanged, no partial/temp files.
        status, stale = _request(
            file_url + "?path=existing.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "should-not-write", "expected_sha256": old_sha},
        )
        assert status == 409
        assert stale["code"] == "sha256_conflict"
        assert existing.read_text(encoding="utf-8") == "updated"
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640
        assert _workspace_files(root) == set()
        # expected_sha256 on missing file -> 409.
        status, missing_expected = _request(
            file_url + "?path=missing-expected.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x", "expected_sha256": "0" * 64},
        )
        assert status == 409
        assert missing_expected["code"] == "sha256_conflict"
        assert not (root / "missing-expected.txt").exists()
        temp_dirs = list(subdir.parent.glob(".workspace-*"))
        assert temp_dirs == []

        # Invalid payload/expected/sha/size -> 400/415/413, no partial writes.
        for payload in (
            {},
            {"content": 123},
            {"content": "x", "unknown": 1},
            {"content": "x", "expected_sha256": "0" * 63},
            {"content": "x", "expected_sha256": "z" * 64},
            {"content": "x", "expected_sha256": 123},
            {"content": "x", "expected_sha256": True},
        ):
            status, problem = _request(
                file_url + "?path=created.txt",
                method="PUT",
                token=workspace_writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        status, binary = _request(
            file_url + "?path=created.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "bad\x00text"},
        )
        assert status == 415
        assert binary["code"] == "binary_file"
        status, too_large = _request(
            file_url + "?path=created.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x" * (MAX_WORKSPACE_FILE_BYTES + 1)},
        )
        assert status == 413
        assert too_large["code"] == "file_too_large"
        assert (root / "created.txt").read_text(encoding="utf-8") == created_text
        assert _workspace_files(root) == set()

        # Path traversal/symlink escape/parent validation.
        for suffix in (
            "?path=../outside.txt",
            "?path=subdir/../../outside.txt",
            "?path=/etc/passwd",
            "?path=..%5Coutside.txt",
            "?path=bad%00path",
            "?path=escape.txt",
            "?path=inner-link.txt",
            "?path=escape-dir/new.txt",
        ):
            status, problem = _request(
                file_url + suffix,
                method="PUT",
                token=workspace_writer,
                payload={"content": "escape"},
            )
            assert status == 400, suffix
            assert problem["code"] == "invalid_path"
        assert outside.read_text(encoding="utf-8") == "outside-secret"
        assert (root / "escape.txt").is_symlink()
        assert (root / "inner-link.txt").is_symlink()
        assert not (tmp_path / "new.txt").exists()
        status, no_path = _request(
            file_url,
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 400
        assert no_path["code"] == "invalid_path"
        status, missing_parent = _request(
            file_url + "?path=missing-dir/new.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 404
        assert missing_parent["code"] == "path_not_found"
        status, file_parent = _request(
            file_url + "?path=existing.txt/child.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 400
        assert file_parent["code"] == "not_a_directory"
        status, dir_target = _request(
            file_url + "?path=subdir",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 400
        assert dir_target["code"] == "not_a_file"
        # workspace.write cannot read; workspace.write can write even without read scope.
        status, forbidden_read = _request(
            file_url + "?path=existing.txt",
            token=workspace_writer,
        )
        assert status == 403
        status, wrote_without_read = _request(
            file_url + "?path=write-only.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "write only"},
        )
        assert status == 200
        assert (root / "write-only.txt").read_text(encoding="utf-8") == "write only"

        # Method/scope validation and root validation.
        status, post_problem = _request(
            file_url + "?path=existing.txt",
            method="POST",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 405
        assert post_problem["code"] == "method_not_allowed"
        status, missing_session = _request(
            info.api_url + "/api/v1/sessions/missing/workspace/file?path=x",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 404
        assert missing_session["code"] == "session_not_found"
        bad_root_sid = await _create_session(info, str(tmp_path / "missing-root"))
        status, bad_root = _request(
            info.api_url + f"/api/v1/sessions/{bad_root_sid}/workspace/file?path=x",
            method="PUT",
            token=workspace_writer,
            payload={"content": "x"},
        )
        assert status == 400
        assert bad_root["code"] == "workspace_root_invalid"

        # Keep sha/mode for reopen assertions.
        status, before_reopen = _request(
            file_url + "?path=existing.txt",
            token=workspace_reader,
        )
        assert status == 200
        reopen_sha = before_reopen["sha256"]
        assert reopen_sha == new_sha
    finally:
        runtime.stop()

    # Reopen: CAS update and file state persist.
    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        file_url = reopened_info.api_url + f"/api/v1/sessions/{sid}/workspace/file"
        status, read = _request(
            file_url + "?path=existing.txt",
            token=workspace_reader,
        )
        assert status == 200
        assert read["content"] == "updated"
        assert read["sha256"] == reopen_sha
        status, updated = _request(
            file_url + "?path=existing.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "after reopen", "expected_sha256": reopen_sha},
        )
        assert status == 200
        assert updated["sha256"] == _sha("after reopen")
        assert existing.read_text(encoding="utf-8") == "after reopen"
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640
        status, created_after = _request(
            file_url + "?path=subdir/after-reopen.txt",
            method="PUT",
            token=workspace_writer,
            payload={"content": "new after reopen"},
        )
        assert status == 200
        assert created_after["created"] is True
        assert (subdir / "after-reopen.txt").read_text(encoding="utf-8") == "new after reopen"
    finally:
        reopened.stop()
