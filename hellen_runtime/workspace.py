"""Read-only workspace filesystem helpers for Editor mode."""

from __future__ import annotations

import os
import stat
from pathlib import Path, PurePosixPath

MAX_WORKSPACE_FILE_BYTES = 1024 * 1024


class WorkspaceError(Exception):
    """Safe workspace API error with HTTP status/code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "bad_request",
        status: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


def resolve_workspace_root(session_cwd: str) -> Path:
    if not isinstance(session_cwd, str) or not session_cwd.strip():
        raise WorkspaceError(
            "session workspace root must be a non-empty directory",
            code="workspace_root_invalid",
            status=400,
        )
    if any(char in session_cwd for char in "\r\n\x00") or any(
        ord(char) < 0x20 or ord(char) == 0x7F for char in session_cwd
    ):
        raise WorkspaceError(
            "session workspace root contains invalid characters",
            code="workspace_root_invalid",
            status=400,
        )
    root = Path(session_cwd).expanduser()
    if not root.is_absolute():
        raise WorkspaceError(
            "session workspace root must be an absolute path",
            code="workspace_root_invalid",
            status=400,
        )
    try:
        resolved = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise WorkspaceError(
            f"session workspace root is unavailable: {error}",
            code="workspace_root_invalid",
            status=400,
        ) from error
    if not resolved.is_dir():
        raise WorkspaceError(
            "session workspace root is not a directory",
            code="workspace_root_invalid",
            status=400,
        )
    return resolved


def _parse_relative_path(raw: object, *, required: bool) -> tuple[Path, str]:
    if raw is None or (isinstance(raw, str) and raw == ""):
        if required:
            raise WorkspaceError(
                "path query parameter is required",
                code="invalid_path",
                status=400,
            )
        return Path(), "."
    if not isinstance(raw, str):
        raise WorkspaceError("path must be a string", code="invalid_path", status=400)
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in raw):
        raise WorkspaceError(
            "path contains control characters",
            code="invalid_path",
            status=400,
        )
    if "\\" in raw:
        raise WorkspaceError("path contains invalid separators", code="invalid_path", status=400)
    if raw.startswith("/") or PurePosixPath(raw).is_absolute():
        raise WorkspaceError(
            "path must be relative to the session workspace root",
            code="invalid_path",
            status=400,
        )
    parts: list[str] = []
    for part in PurePosixPath(raw).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            raise WorkspaceError(
                "path traversal is not allowed",
                code="invalid_path",
                status=400,
            )
        if ":" in part and len(parts) == 0 and len(part) == 2:
            raise WorkspaceError(
                "path must be relative to the session workspace root",
                code="invalid_path",
                status=400,
            )
        parts.append(part)
    if not parts:
        return Path(), "."
    return Path(*parts), "/".join(parts)


def _resolve_inside(root: Path, rel: Path) -> Path:
    logical = root / rel
    try:
        resolved = logical.resolve(strict=True)
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace path not found",
            code="path_not_found",
            status=404,
        ) from error
    except (OSError, RuntimeError) as error:
        raise WorkspaceError(
            f"invalid workspace path: {error}",
            code="invalid_path",
            status=400,
        ) from error
    if resolved != root and root not in resolved.parents:
        raise WorkspaceError(
            "path escapes session workspace root",
            code="invalid_path",
            status=400,
        )
    return resolved


def _mode_readable(mode: int, *, directory: bool = False) -> bool:
    if directory:
        return bool(mode & 0o444) and bool(mode & 0o111)
    return bool(mode & 0o444)


def _entry_payload(item: Path, root: Path) -> dict[str, object]:
    name = item.name
    if item.is_symlink():
        readable = False
        try:
            target = item.resolve(strict=True)
            inside = target == root or root in target.parents
            if inside and target.is_file():
                target_stat = target.stat()
                readable = _mode_readable(target_stat.st_mode) and os.access(target, os.R_OK)
        except (OSError, RuntimeError):
            readable = False
        return {
            "name": name,
            "type": "symlink",
            "size": None,
            "readable": readable,
        }
    try:
        item_stat = item.lstat()
    except OSError:
        return {
            "name": name,
            "type": "other",
            "size": None,
            "readable": False,
        }
    if stat.S_ISDIR(item_stat.st_mode):
        readable = _mode_readable(item_stat.st_mode, directory=True) and os.access(
            item,
            os.R_OK | os.X_OK,
        )
        return {
            "name": name,
            "type": "dir",
            "size": None,
            "readable": readable,
        }
    if stat.S_ISREG(item_stat.st_mode):
        readable = _mode_readable(item_stat.st_mode) and os.access(item, os.R_OK)
        return {
            "name": name,
            "type": "file",
            "size": item_stat.st_size,
            "readable": readable,
        }
    return {
        "name": name,
        "type": "other",
        "size": None,
        "readable": False,
    }


def list_workspace_directory(session_cwd: str, raw_path: object = None) -> dict[str, object]:
    root = resolve_workspace_root(session_cwd)
    rel, normalized = _parse_relative_path(raw_path, required=False)
    target = root if rel == Path() else _resolve_inside(root, rel)
    if not target.is_dir():
        raise WorkspaceError(
            "workspace path is not a directory",
            code="not_a_directory",
            status=400,
        )
    try:
        items = sorted(target.iterdir(), key=lambda item: item.name)
    except PermissionError as error:
        raise WorkspaceError(
            "workspace directory is not readable",
            code="permission_denied",
            status=403,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace directory cannot be listed: {error}",
            code="workspace_error",
            status=400,
        ) from error
    entries = [_entry_payload(item, root) for item in items]
    return {
        "root": str(root),
        "path": normalized,
        "entries": entries,
        "count": len(entries),
    }


def read_workspace_file(session_cwd: str, raw_path: object) -> dict[str, object]:
    root = resolve_workspace_root(session_cwd)
    rel, normalized = _parse_relative_path(raw_path, required=True)
    target = _resolve_inside(root, rel)
    try:
        file_stat = target.stat()
    except OSError as error:
        raise WorkspaceError(
            f"workspace file cannot be read: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if not stat.S_ISREG(file_stat.st_mode):
        raise WorkspaceError(
            "workspace path is not a regular file",
            code="not_a_file",
            status=400,
        )
    if file_stat.st_size > MAX_WORKSPACE_FILE_BYTES:
        raise WorkspaceError(
            f"workspace file exceeds size cap ({MAX_WORKSPACE_FILE_BYTES} bytes)",
            code="file_too_large",
            status=413,
        )
    if not _mode_readable(file_stat.st_mode) or not os.access(target, os.R_OK):
        raise WorkspaceError(
            "workspace file is not readable",
            code="permission_denied",
            status=403,
        )
    try:
        with target.open("rb") as handle:
            data = handle.read(MAX_WORKSPACE_FILE_BYTES + 1)
    except PermissionError as error:
        raise WorkspaceError(
            "workspace file is not readable",
            code="permission_denied",
            status=403,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace file cannot be read: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if len(data) > MAX_WORKSPACE_FILE_BYTES:
        raise WorkspaceError(
            f"workspace file exceeds size cap ({MAX_WORKSPACE_FILE_BYTES} bytes)",
            code="file_too_large",
            status=413,
        )
    if b"\x00" in data:
        raise WorkspaceError(
            "binary files are not supported by the text workspace API",
            code="binary_file",
            status=415,
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise WorkspaceError(
            "binary or non-UTF-8 files are not supported by the text workspace API",
            code="binary_file",
            status=415,
        ) from error
    return {
        "root": str(root),
        "path": normalized,
        "size": len(data),
        "encoding": "utf-8",
        "content": text,
        "text": text,
    }


__all__ = [
    "MAX_WORKSPACE_FILE_BYTES",
    "WorkspaceError",
    "list_workspace_directory",
    "read_workspace_file",
    "resolve_workspace_root",
]
