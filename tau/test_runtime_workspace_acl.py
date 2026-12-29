"""tau: archive allowlist ACL coverage for Editor workspace endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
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


def _workspace_url(info: Any, sid: str, suffix: str = "") -> str:
    return str(info.api_url) + f"/api/v1/sessions/{sid}/workspace{suffix}"


async def test_workspace_acl_allowlist_scopes_old_behavior_and_reserved_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "existing.txt").write_text("existing", encoding="utf-8")
    (root / "move-source.txt").write_text("move", encoding="utf-8")
    tokens = {
        "read_allowed": ClientToken(
            "ra",
            "user:ra",
            frozenset({SCOPE_WORKSPACE_READ}),
            archive_ids=frozenset({"legacy"}),
        ),
        "write_allowed": ClientToken(
            "wa",
            "user:wa",
            frozenset({SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
        "both_allowed": ClientToken(
            "ba",
            "user:ba",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
        "read_forbidden": ClientToken(
            "rf",
            "user:rf",
            frozenset({SCOPE_WORKSPACE_READ}),
            archive_ids=frozenset({"arc-a"}),
        ),
        "write_forbidden": ClientToken(
            "wf",
            "user:wf",
            frozenset({SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"arc-a"}),
        ),
        "both_forbidden": ClientToken(
            "bf",
            "user:bf",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"arc-a"}),
        ),
        "reserved": ClientToken(
            "rv",
            "user:rv",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"hellen.catalog"}),
        ),
        "unknown": ClientToken(
            "un",
            "user:un",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"arc-unknown"}),
        ),
        "read_old": ClientToken(
            "ro",
            "user:ro",
            frozenset({SCOPE_WORKSPACE_READ}),
        ),
        "write_old": ClientToken(
            "wo",
            "user:wo",
            frozenset({SCOPE_WORKSPACE_WRITE}),
        ),
        "both_old": ClientToken(
            "bo",
            "user:bo",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
        ),
    }
    runtime = Runtime(tmp_path / "data", client_tokens=tokens)
    info = await runtime.start()
    try:
        sid = await _create_session(info, str(root))
        base = _workspace_url(info, sid)

        # Restricted tokens without configured session archive -> 403 on all routes.
        for token in (
            "read_forbidden",
            "write_forbidden",
            "both_forbidden",
            "reserved",
            "unknown",
        ):
            for method, suffix, payload in (
                ("GET", "", None),
                ("GET", "/file?path=existing.txt", None),
                ("PUT", "/file?path=denied.txt", {"content": "denied"}),
                ("DELETE", "/file?path=existing.txt", None),
                (
                    "POST",
                    "/move",
                    {
                        "source_path": "move-source.txt",
                        "destination_path": "denied-move.txt",
                    },
                ),
            ):
                status, problem = _request(
                    base + suffix,
                    method=method,
                    token=token,
                    payload=payload,
                )
                assert status == 403, (token, method, suffix, problem)
                assert problem["code"] == "forbidden"
                if method == "GET" and token in {"both_forbidden", "reserved", "unknown"}:
                    assert problem["archive_id"] == "legacy"
        assert (root / "existing.txt").read_text(encoding="utf-8") == "existing"
        assert (root / "move-source.txt").read_text(encoding="utf-8") == "move"
        assert not (root / "denied.txt").exists()
        assert not (root / "denied-move.txt").exists()

        # Read-only allowed token: GET allowed; writes require workspace.write.
        for suffix in ("", "/file?path=existing.txt"):
            status, payload = _request(base + suffix, token="read_allowed")
            assert status == 200, payload
        for method, suffix, payload in (
            ("PUT", "/file?path=ro-denied.txt", {"content": "x"}),
            ("DELETE", "/file?path=existing.txt", None),
            (
                "POST",
                "/move",
                {"source_path": "move-source.txt", "destination_path": "ro-move.txt"},
            ),
        ):
            status, problem = _request(
                base + suffix,
                method=method,
                token="read_allowed",
                payload=payload,
            )
            assert status == 403
            assert problem["code"] == "forbidden"
        assert (root / "existing.txt").exists()
        assert (root / "move-source.txt").exists()

        # Write-only allowed token: PUT/DELETE/move allowed; GET requires workspace.read.
        status, created = _request(
            base + "/file?path=write-allowed.txt",
            method="PUT",
            token="write_allowed",
            payload={"content": "write allowed"},
        )
        assert status == 200
        assert (root / "write-allowed.txt").read_text(encoding="utf-8") == "write allowed"
        status, deleted = _request(
            base + "/file?path=write-allowed.txt",
            method="DELETE",
            token="write_allowed",
        )
        assert status == 200
        assert deleted["deleted"] is True
        status, moved = _request(
            base + "/move",
            method="POST",
            token="write_allowed",
            payload={
                "source_path": "move-source.txt",
                "destination_path": "write-moved.txt",
            },
        )
        assert status == 200
        assert (root / "write-moved.txt").read_text(encoding="utf-8") == "move"
        assert not (root / "move-source.txt").exists()
        for suffix in ("", "/file?path=existing.txt"):
            status, problem = _request(
                base + suffix,
                token="write_allowed",
            )
            assert status == 403
            assert problem["code"] == "forbidden"

        # Both scopes allowed: full CRUD works.
        status, listed = _request(base, token="both_allowed")
        assert status == 200
        status, read = _request(
            base + "/file?path=existing.txt",
            token="both_allowed",
        )
        assert status == 200
        assert read["content"] == "existing"
        status, created = _request(
            base + "/file?path=both-created.txt",
            method="PUT",
            token="both_allowed",
            payload={"content": "both"},
        )
        assert status == 200
        status, deleted = _request(
            base + "/file?path=both-created.txt",
            method="DELETE",
            token="both_allowed",
        )
        assert status == 200
        assert deleted["deleted"] is True
        status, moved = _request(
            base + "/move",
            method="POST",
            token="both_allowed",
            payload={
                "source_path": "write-moved.txt",
                "destination_path": "both-moved.txt",
            },
        )
        assert status == 200
        assert (root / "both-moved.txt").read_text(encoding="utf-8") == "move"

        # Old behavior: archive_ids=None remains unrestricted for workspace scopes.
        status, _ = _request(base, token="read_old")
        assert status == 200
        status, _ = _request(
            base + "/file?path=existing.txt",
            token="read_old",
        )
        assert status == 200
        status, _ = _request(
            base + "/file?path=old-denied.txt",
            method="PUT",
            token="read_old",
            payload={"content": "x"},
        )
        assert status == 403
        status, _ = _request(
            base + "/file?path=old-created.txt",
            method="PUT",
            token="write_old",
            payload={"content": "old write"},
        )
        assert status == 200
        status, _ = _request(
            base + "/file?path=old-created.txt",
            method="DELETE",
            token="write_old",
        )
        assert status == 200
        status, _ = _request(base, token="write_old")
        assert status == 403
        status, read = _request(
            base + "/file?path=both-moved.txt",
            token="both_old",
        )
        assert status == 200
        assert read["content"] == "move"
        status, created = _request(
            base + "/file?path=old-both.txt",
            method="PUT",
            token="both_old",
            payload={"content": "old both"},
        )
        assert status == 200
        status, deleted = _request(
            base + "/file?path=old-both.txt",
            method="DELETE",
            token="both_old",
        )
        assert status == 200
        status, moved = _request(
            base + "/move",
            method="POST",
            token="both_old",
            payload={
                "source_path": "both-moved.txt",
                "destination_path": "old-moved.txt",
            },
        )
        assert status == 200
        assert (root / "old-moved.txt").read_text(encoding="utf-8") == "move"

        # Master token remains unrestricted.
        status, _ = _request(base, token=info.token)
        assert status == 200
        status, _ = _request(
            base + "/file?path=old-moved.txt",
            token=info.token,
        )
        assert status == 200
    finally:
        runtime.stop()


async def test_workspace_acl_uses_configured_session_archive_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "file.txt").write_text("configured", encoding="utf-8")
    (root / "move.txt").write_text("move", encoding="utf-8")
    tokens = {
        "allowed": ClientToken(
            "al",
            "user:al",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"arc-session"}),
        ),
        "forbidden": ClientToken(
            "fo",
            "user:fo",
            frozenset({SCOPE_WORKSPACE_READ, SCOPE_WORKSPACE_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
        "read_allowed": ClientToken(
            "ra",
            "user:ra",
            frozenset({SCOPE_WORKSPACE_READ}),
            archive_ids=frozenset({"arc-session"}),
        ),
    }
    runtime = Runtime(
        tmp_path / "data",
        archive_id="arc-session",
        client_tokens=tokens,
    )
    info = await runtime.start()
    try:
        assert runtime.archive_id == "arc-session"
        sid = await _create_session(info, str(root))
        base = _workspace_url(info, sid)

        status, _ = _request(base, token="allowed")
        assert status == 200
        status, read = _request(base + "/file?path=file.txt", token="allowed")
        assert status == 200
        assert read["content"] == "configured"
        status, created = _request(
            base + "/file?path=created.txt",
            method="PUT",
            token="allowed",
            payload={"content": "created"},
        )
        assert status == 200
        status, deleted = _request(
            base + "/file?path=created.txt",
            method="DELETE",
            token="allowed",
        )
        assert status == 200
        status, moved = _request(
            base + "/move",
            method="POST",
            token="allowed",
            payload={"source_path": "move.txt", "destination_path": "moved.txt"},
        )
        assert status == 200
        assert (root / "moved.txt").read_text(encoding="utf-8") == "move"

        # Token allowlisted for legacy but runtime configured arc-session -> forbidden.
        for method, suffix, payload in (
            ("GET", "", None),
            ("GET", "/file?path=file.txt", None),
            ("PUT", "/file?path=forbidden.txt", {"content": "x"}),
            ("DELETE", "/file?path=file.txt", None),
            (
                "POST",
                "/move",
                {"source_path": "moved.txt", "destination_path": "forbidden-moved.txt"},
            ),
        ):
            status, problem = _request(
                base + suffix,
                method=method,
                token="forbidden",
                payload=payload,
            )
            assert status == 403, (method, suffix, problem)
            assert problem["code"] == "forbidden"
            if method == "GET":
                assert problem["archive_id"] == "arc-session"
        assert (root / "file.txt").read_text(encoding="utf-8") == "configured"
        assert (root / "moved.txt").read_text(encoding="utf-8") == "move"
        assert not (root / "forbidden.txt").exists()
        assert not (root / "forbidden-moved.txt").exists()

        # Scope separation still applies for allowed archive.
        status, _ = _request(base + "/file?path=file.txt", token="read_allowed")
        assert status == 200
        status, _ = _request(
            base + "/file?path=read-denied.txt",
            method="PUT",
            token="read_allowed",
            payload={"content": "x"},
        )
        assert status == 403
    finally:
        runtime.stop()
