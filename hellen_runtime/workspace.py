"""Read-only workspace filesystem helpers for Editor mode."""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import tempfile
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


def resolve_workspace_root(session_cwd: str | None) -> Path:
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


def list_workspace_directory(session_cwd: str | None, raw_path: object = None) -> dict[str, object]:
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


def read_workspace_file(session_cwd: str | None, raw_path: object) -> dict[str, object]:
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
        "sha256": hashlib.sha256(data).hexdigest(),
        "encoding": "utf-8",
        "content": text,
        "text": text,
    }


def _parse_expected_sha256(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 64:
        raise WorkspaceError(
            "expected_sha256 must be a 64-char hex sha256 or null",
            code="bad_request",
            status=400,
        )
    try:
        int(value, 16)
    except ValueError as error:
        raise WorkspaceError(
            "expected_sha256 must be a 64-char hex sha256 or null",
            code="bad_request",
            status=400,
        ) from error
    return value.lower()


def _current_umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


def _resolve_write_parent(root: Path, rel: Path) -> tuple[Path, str]:
    if rel == Path():
        raise WorkspaceError(
            "workspace file path must point to a file",
            code="not_a_file",
            status=400,
        )
    parent_rel = rel.parent
    parent_logical = root if parent_rel == Path() else root / parent_rel
    try:
        parent_resolved = parent_logical.resolve(strict=True)
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace parent directory not found",
            code="path_not_found",
            status=404,
        ) from error
    except (OSError, RuntimeError) as error:
        raise WorkspaceError(
            f"invalid workspace parent path: {error}",
            code="invalid_path",
            status=400,
        ) from error
    if parent_resolved != root and root not in parent_resolved.parents:
        raise WorkspaceError(
            "path escapes session workspace root",
            code="invalid_path",
            status=400,
        )
    if not parent_resolved.is_dir():
        raise WorkspaceError(
            "workspace parent path is not a directory",
            code="not_a_directory",
            status=400,
        )
    return parent_resolved, rel.name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(65536):
                digest.update(chunk)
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
    return digest.hexdigest()


def write_workspace_file(
    session_cwd: str | None,
    raw_path: object,
    payload: object,
) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise WorkspaceError(
            "request body must be a JSON object",
            code="bad_request",
            status=400,
        )
    unknown = set(payload) - {"content", "expected_sha256"}
    if unknown:
        raise WorkspaceError(
            f"unknown workspace file fields: {sorted(unknown)}",
            code="bad_request",
            status=400,
        )
    raw_content = payload.get("content")
    if not isinstance(raw_content, str):
        raise WorkspaceError(
            "content must be a UTF-8 string",
            code="bad_request",
            status=400,
        )
    if "\x00" in raw_content:
        raise WorkspaceError(
            "binary content is not supported by the text workspace API",
            code="binary_file",
            status=415,
        )
    try:
        data = raw_content.encode("utf-8")
    except UnicodeEncodeError as error:
        raise WorkspaceError(
            "content must be valid UTF-8 text",
            code="binary_file",
            status=415,
        ) from error
    if len(data) > MAX_WORKSPACE_FILE_BYTES:
        raise WorkspaceError(
            f"workspace file exceeds size cap ({MAX_WORKSPACE_FILE_BYTES} bytes)",
            code="file_too_large",
            status=413,
        )
    expected_sha256 = _parse_expected_sha256(payload.get("expected_sha256"))
    root = resolve_workspace_root(session_cwd)
    rel, normalized = _parse_relative_path(raw_path, required=True)
    parent_resolved, target_name = _resolve_write_parent(root, rel)
    target = parent_resolved / target_name
    try:
        target_stat = target.lstat()
    except FileNotFoundError:
        target_stat = None
    except OSError as error:
        raise WorkspaceError(
            f"workspace target cannot be inspected: {error}",
            code="workspace_error",
            status=400,
        ) from error
    created = target_stat is None
    existing_mode: int | None = None
    if target_stat is not None:
        if stat.S_ISLNK(target_stat.st_mode):
            raise WorkspaceError(
                "symlink targets are not allowed for workspace writes",
                code="invalid_path",
                status=400,
            )
        if stat.S_ISDIR(target_stat.st_mode):
            raise WorkspaceError(
                "workspace path is a directory",
                code="not_a_file",
                status=400,
            )
        if not stat.S_ISREG(target_stat.st_mode):
            raise WorkspaceError(
                "workspace path is not a regular file",
                code="not_a_file",
                status=400,
            )
        existing_mode = stat.S_IMODE(target_stat.st_mode)
        if expected_sha256 is not None:
            current_sha = _sha256_file(target)
            if current_sha != expected_sha256:
                raise WorkspaceError(
                    "workspace file sha256 conflict",
                    code="sha256_conflict",
                    status=409,
                )
    elif expected_sha256 is not None:
        raise WorkspaceError(
            "workspace file sha256 conflict: file does not exist",
            code="sha256_conflict",
            status=409,
        )
    sha256 = hashlib.sha256(data).hexdigest()
    temp_path: str | None = None
    fd: int | None = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix=".workspace-", dir=str(parent_resolved))
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(data)
            handle.flush()
            with contextlib.suppress(OSError):
                os.fsync(handle.fileno())
        if existing_mode is not None:
            os.chmod(temp_path, existing_mode)
        else:
            os.chmod(temp_path, 0o666 & ~_current_umask())
        os.replace(temp_path, target)
        temp_path = None
    except PermissionError as error:
        raise WorkspaceError(
            "workspace file is not writable",
            code="permission_denied",
            status=403,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace file cannot be written: {error}",
            code="workspace_error",
            status=400,
        ) from error
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if temp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_path)
    return {
        "root": str(root),
        "path": normalized,
        "size": len(data),
        "sha256": sha256,
        "encoding": "utf-8",
        "created": created,
    }


def _require_parent_writable(parent: Path) -> None:
    try:
        parent_stat = parent.lstat()
    except OSError as error:
        raise WorkspaceError(
            f"workspace parent directory cannot be inspected: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if (
        not stat.S_ISDIR(parent_stat.st_mode)
        or not (parent_stat.st_mode & 0o222)
        or not (parent_stat.st_mode & 0o111)
        or not os.access(parent, os.W_OK | os.X_OK)
    ):
        raise WorkspaceError(
            "workspace parent directory is not writable",
            code="permission_denied",
            status=403,
        )


def delete_workspace_file(session_cwd: str | None, raw_path: object) -> dict[str, object]:
    root = resolve_workspace_root(session_cwd)
    rel, normalized = _parse_relative_path(raw_path, required=True)
    parent_resolved, target_name = _resolve_write_parent(root, rel)
    _require_parent_writable(parent_resolved)
    target = parent_resolved / target_name
    try:
        target_stat = target.lstat()
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace file not found",
            code="path_not_found",
            status=404,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace file cannot be inspected: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if stat.S_ISLNK(target_stat.st_mode):
        raise WorkspaceError(
            "symlink targets are not allowed for workspace deletion",
            code="invalid_path",
            status=400,
        )
    if not stat.S_ISREG(target_stat.st_mode):
        raise WorkspaceError(
            "workspace path is not a regular file",
            code="not_a_file",
            status=400,
        )
    try:
        os.unlink(target)
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace file not found",
            code="path_not_found",
            status=404,
        ) from error
    except PermissionError as error:
        raise WorkspaceError(
            "workspace file cannot be deleted",
            code="permission_denied",
            status=403,
        ) from error
    except IsADirectoryError as error:
        raise WorkspaceError(
            "workspace path is not a regular file",
            code="not_a_file",
            status=400,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace file cannot be deleted: {error}",
            code="workspace_error",
            status=400,
        ) from error
    return {
        "root": str(root),
        "path": normalized,
        "deleted": True,
    }


def move_workspace_entry(session_cwd: str | None, payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise WorkspaceError(
            "request body must be a JSON object",
            code="bad_request",
            status=400,
        )
    unknown = set(payload) - {"source_path", "destination_path"}
    if unknown:
        raise WorkspaceError(
            f"unknown workspace move fields: {sorted(unknown)}",
            code="bad_request",
            status=400,
        )
    raw_source = payload.get("source_path")
    raw_destination = payload.get("destination_path")
    if not isinstance(raw_source, str) or not raw_source:
        raise WorkspaceError(
            "source_path is required",
            code="invalid_path",
            status=400,
        )
    if not isinstance(raw_destination, str) or not raw_destination:
        raise WorkspaceError(
            "destination_path is required",
            code="invalid_path",
            status=400,
        )
    root = resolve_workspace_root(session_cwd)
    source_rel, source_normalized = _parse_relative_path(raw_source, required=True)
    destination_rel, destination_normalized = _parse_relative_path(
        raw_destination,
        required=True,
    )
    if source_normalized == destination_normalized:
        raise WorkspaceError(
            "source_path and destination_path must differ",
            code="invalid_path",
            status=400,
        )
    source_parent, source_name = _resolve_write_parent(root, source_rel)
    destination_parent, destination_name = _resolve_write_parent(root, destination_rel)
    _require_parent_writable(source_parent)
    _require_parent_writable(destination_parent)
    source = source_parent / source_name
    destination = destination_parent / destination_name
    try:
        source_stat = source.lstat()
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace source not found",
            code="path_not_found",
            status=404,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace source cannot be inspected: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if stat.S_ISLNK(source_stat.st_mode):
        raise WorkspaceError(
            "symlink sources are not allowed for workspace move",
            code="invalid_path",
            status=400,
        )
    if not (stat.S_ISREG(source_stat.st_mode) or stat.S_ISDIR(source_stat.st_mode)):
        raise WorkspaceError(
            "workspace source must be a regular file or directory",
            code="not_a_file",
            status=400,
        )
    try:
        destination_stat = destination.lstat()
    except FileNotFoundError:
        destination_stat = None
    except OSError as error:
        raise WorkspaceError(
            f"workspace destination cannot be inspected: {error}",
            code="workspace_error",
            status=400,
        ) from error
    if destination_stat is not None:
        raise WorkspaceError(
            "workspace destination already exists",
            code="destination_exists",
            status=409,
        )
    if stat.S_ISDIR(source_stat.st_mode):
        try:
            source_resolved = source.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise WorkspaceError(
                f"workspace source cannot be resolved: {error}",
                code="workspace_error",
                status=400,
            ) from error
        if destination_parent == source_resolved or source_resolved in destination_parent.parents:
            raise WorkspaceError(
                "destination cannot be inside the source directory",
                code="invalid_path",
                status=400,
            )
    try:
        os.replace(source, destination)
    except FileNotFoundError as error:
        raise WorkspaceError(
            "workspace source not found",
            code="path_not_found",
            status=404,
        ) from error
    except PermissionError as error:
        raise WorkspaceError(
            "workspace move is not permitted",
            code="permission_denied",
            status=403,
        ) from error
    except OSError as error:
        raise WorkspaceError(
            f"workspace move failed: {error}",
            code="workspace_error",
            status=400,
        ) from error
    return {
        "root": str(root),
        "source": source_normalized,
        "destination": destination_normalized,
        "source_path": source_normalized,
        "destination_path": destination_normalized,
    }


__all__ = [
    "MAX_WORKSPACE_FILE_BYTES",
    "WorkspaceError",
    "delete_workspace_file",
    "list_workspace_directory",
    "move_workspace_entry",
    "read_workspace_file",
    "resolve_workspace_root",
    "write_workspace_file",
]
