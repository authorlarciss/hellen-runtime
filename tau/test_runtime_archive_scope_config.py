"""tau: runtime archive_id config/CLI/env, scope wiring and reopen."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.beta import ArchiveId
from hellen_axis.psi.contracts.alpha import EntityId
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime import main as main_module
from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime

ENV_KEYS = (
    "HELLEN_ARCHIVE_ID",
    "HELLEN_MODEL_API_KEY",
    "HELLEN_MODEL_URL",
    "HELLEN_MODEL_MODEL",
    "HELLEN_TOOL_AUDIT_LOG",
    "HELLEN_TOOL_MAX_RESULT_TOKENS",
    "HELLEN_SHELL_MODE",
    "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
    "HELLEN_SHELL_RLIMITS",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_KEYS:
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


def _dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return value


def _card_payload(archive_id: str) -> dict[str, Any]:
    return {
        "archive_id": archive_id,
        "title": f"Card {archive_id}",
        "primary_type_id": "hellen.session",
        "owner": "alice",
        "created_at": "2026-01-01T10:00:00Z",
        "updated_at": "2026-01-01T10:00:00Z",
    }


def _session_ids(body: dict[str, Any]) -> list[str]:
    return [str(item["id"]) for item in body["sessions"]]


def _assert_metadata(
    runtime: Runtime,
    info: Any,
    *,
    expected: str,
) -> None:
    assert runtime.archive_id == expected
    assert runtime.session_engine is not None
    assert runtime.catalog_engine is not None
    assert runtime.session_engine.archive_id == expected
    assert runtime.catalog_engine.archive_id == "hellen.catalog"
    assert runtime.archive_engine is runtime.session_engine
    assert info.archives["session_archive_id"] == expected
    assert info.archives["catalog_archive_id"] == "hellen.catalog"
    ready = ready_payload(info)
    assert _dict(ready["archives"])["session_archive_id"] == expected
    status, caps = _request(info.api_url + "/api/v1/capabilities", token=info.token)
    assert status == 200
    assert _dict(caps["archives"])["session_archive_id"] == expected
    assert _dict(_dict(caps["config"])["archives"])["session_archive_id"] == expected


async def test_archive_id_default_env_arg_precedence_validation_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)

    # Default legacy.
    default_runtime = Runtime(tmp_path / "default")
    default_info = await default_runtime.start()
    try:
        _assert_metadata(default_runtime, default_info, expected="legacy")
        status, created = _request(
            default_info.api_url + "/api/v1/sessions",
            method="POST",
            token=default_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        default_id = str(created["id"])
        entity = await default_runtime.session_engine.get(EntityId(default_id))  # type: ignore[union-attr]
        assert entity is not None
        assert entity.archive_id == "legacy"
        assert await default_runtime.catalog_engine.get(EntityId(default_id)) is None  # type: ignore[union-attr]
    finally:
        default_runtime.stop()

    # Blank env falls back to legacy.
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "   ")
    blank_runtime = Runtime(tmp_path / "blank-env")
    blank_info = await blank_runtime.start()
    try:
        _assert_metadata(blank_runtime, blank_info, expected="legacy")
    finally:
        blank_runtime.stop()

    # Env sets configured archive scope.
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "tenant-env")
    env_runtime = Runtime(tmp_path / "env")
    env_info = await env_runtime.start()
    try:
        _assert_metadata(env_runtime, env_info, expected="tenant-env")
        status, created = _request(
            env_info.api_url + "/api/v1/sessions",
            method="POST",
            token=env_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        env_session_id = str(created["id"])
        entity = await env_runtime.session_engine.get(EntityId(env_session_id))  # type: ignore[union-attr]
        assert entity is not None
        assert entity.archive_id == "tenant-env"
        raw = StorageResolver().make_json_storage(tmp_path / "env" / "ledger")
        assert await raw.get(EntityId(env_session_id), archive_id="legacy") is None
        assert await raw.get(EntityId(env_session_id), archive_id="hellen.catalog") is None
    finally:
        env_runtime.stop()

    # Explicit Runtime arg overrides env; ArchiveId object also accepted.
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "tenant-env")
    arg_runtime = Runtime(tmp_path / "arg", archive_id="tenant-arg")
    arg_info = await arg_runtime.start()
    try:
        _assert_metadata(arg_runtime, arg_info, expected="tenant-arg")
        status, created = _request(
            arg_info.api_url + "/api/v1/sessions",
            method="POST",
            token=arg_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        entity = await arg_runtime.session_engine.get(EntityId(str(created["id"])))  # type: ignore[union-attr]
        assert entity is not None
        assert entity.archive_id == "tenant-arg"
    finally:
        arg_runtime.stop()

    obj_runtime = Runtime(tmp_path / "obj", archive_id=ArchiveId("tenant-obj"))
    obj_info = await obj_runtime.start()
    try:
        _assert_metadata(obj_runtime, obj_info, expected="tenant-obj")
    finally:
        obj_runtime.stop()

    # Invalid archive ids: explicit and env; reserved catalog id rejected.
    monkeypatch.delenv("HELLEN_ARCHIVE_ID", raising=False)
    invalid_ids: list[object] = [
        "",
        " ",
        " bad",
        "bad ",
        "bad/id",
        "bad id",
        "x" * 129,
        123,
        "hellen.catalog",
    ]
    for value in invalid_ids:
        with pytest.raises(ValueError, match="archive_id"):
            Runtime(tmp_path / "invalid", archive_id=value)  # type: ignore[arg-type]
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "bad/path")
    with pytest.raises(ValueError, match="archive_id"):
        Runtime(tmp_path / "invalid-env")
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "hellen.catalog")
    with pytest.raises(ValueError, match="reserved"):
        Runtime(tmp_path / "invalid-reserved-env")
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "tenant-env")

    # CLI parser validates via Agora ArchiveId and reserved catalog id.
    parsed = _parser().parse_args(["--data-dir", str(tmp_path), "--archive-id", "tenant-cli"])
    assert parsed.archive_id == "tenant-cli"
    default_parsed = _parser().parse_args(["--data-dir", str(tmp_path)])
    assert not isinstance(default_parsed.archive_id, str)
    for bad in ("bad/id", "bad id", "", "hellen.catalog"):
        with pytest.raises(SystemExit):
            _parser().parse_args(["--data-dir", str(tmp_path), "--archive-id", bad])

    # CLI --archive-id overrides env when passed into Runtime.
    captured: dict[str, Any] = {}

    class CapturingRuntime:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.args = args

        async def start(self) -> Any:
            raise RuntimeError("stop-after-capture")

    main_any: Any = main_module
    original_runtime = main_any.Runtime
    monkeypatch.setattr(main_module, "Runtime", CapturingRuntime)
    try:
        namespace = _parser().parse_args(
            ["--data-dir", str(tmp_path), "--archive-id", "tenant-cli"]
        )
        with pytest.raises(RuntimeError, match="stop-after-capture"):
            await main_module._run(namespace)
        assert captured["archive_id"] == "tenant-cli"

        captured.clear()
        namespace_env = _parser().parse_args(["--data-dir", str(tmp_path)])
        with pytest.raises(RuntimeError, match="stop-after-capture"):
            await main_module._run(namespace_env)
        assert "archive_id" not in captured
    finally:
        monkeypatch.setattr(main_module, "Runtime", original_runtime)


async def test_configured_archive_scope_sessions_cards_reopen_and_legacy_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HELLEN_ARCHIVE_ID", "tenant-runtime")
    data_dir = tmp_path / "scope"
    runtime = Runtime(data_dir)
    info = await runtime.start()
    configured_session_id = ""
    try:
        _assert_metadata(runtime, info, expected="tenant-runtime")

        # New sessions and entities live in configured archive scope.
        status, created = _request(
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        configured_session_id = str(created["id"])
        entity = await runtime.session_engine.get(EntityId(configured_session_id))  # type: ignore[union-attr]
        assert entity is not None
        assert entity.archive_id == "tenant-runtime"
        assert await runtime.catalog_engine.get(EntityId(configured_session_id)) is None  # type: ignore[union-attr]
        status, sessions = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        assert configured_session_id in _session_ids(sessions)
        status, entities = _request(
            info.api_url + "/api/v1/entities?kind=session&limit=100",
            token=info.token,
        )
        assert status == 200
        assert configured_session_id in [str(item) for item in entities["ids"]]
        assert entities["total"] >= 1

        # Catalog cards stay in hellen.catalog and unaffected by configured scope.
        status, card = _request(
            info.api_url + "/api/v1/archives",
            method="POST",
            token=info.token,
            payload=_card_payload("scope-card"),
        )
        assert status == 201
        card_entity = await runtime.catalog_engine.get(EntityId("scope-card"))  # type: ignore[union-attr]
        assert card_entity is not None
        assert card_entity.archive_id == "hellen.catalog"
        assert await runtime.session_engine.get(EntityId("scope-card")) is None  # type: ignore[union-attr]
        status, archived = _request(
            info.api_url + "/api/v1/archives/scope-card",
            token=info.token,
        )
        assert status == 200
        status, card_entities = _request(
            info.api_url + "/api/v1/entities?kind=archive_card&limit=100",
            token=info.token,
        )
        assert status == 200
        assert card_entities["total"] == 0

        # Session operations still write to configured archive scope.
        status, sent = _request(
            info.api_url + f"/api/v1/sessions/{configured_session_id}/messages",
            method="POST",
            token=info.token,
            payload={"text": "configured archive message"},
        )
        assert status == 200
        assert sent["agent_turn"]["text"] == "echo: configured archive message"
        raw = StorageResolver().make_json_storage(data_dir / "ledger")
        assert await raw.get(EntityId(configured_session_id), archive_id="legacy") is None
    finally:
        runtime.stop()

    # Reopen with same env preserves sessions/cards in their scopes.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        _assert_metadata(reopened, reopened_info, expected="tenant-runtime")
        status, sessions = _request(
            reopened_info.api_url + "/api/v1/sessions",
            token=reopened_info.token,
        )
        assert status == 200
        assert configured_session_id in _session_ids(sessions)
        status, card = _request(
            reopened_info.api_url + "/api/v1/archives/scope-card",
            token=reopened_info.token,
        )
        assert status == 200
        status, entities = _request(
            reopened_info.api_url + "/api/v1/entities?limit=200",
            token=reopened_info.token,
        )
        assert status == 200
        assert configured_session_id in [str(item) for item in entities["ids"]]
        assert "scope-card" not in [str(item) for item in entities["ids"]]
        status, created_after = _request(
            reopened_info.api_url + "/api/v1/sessions",
            method="POST",
            token=reopened_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path / "after")},
        )
        assert status == 201
        after_entity = await reopened.session_engine.get(  # type: ignore[union-attr]
            EntityId(str(created_after["id"]))
        )
        assert after_entity is not None
        assert after_entity.archive_id == "tenant-runtime"
    finally:
        reopened.stop()

    # Default legacy runtime on same data dir isolates configured sessions;
    # catalog cards remain visible in /archives.
    monkeypatch.delenv("HELLEN_ARCHIVE_ID", raising=False)
    legacy = Runtime(data_dir)
    legacy_info = await legacy.start()
    try:
        _assert_metadata(legacy, legacy_info, expected="legacy")
        status, sessions = _request(
            legacy_info.api_url + "/api/v1/sessions",
            token=legacy_info.token,
        )
        assert status == 200
        assert configured_session_id not in _session_ids(sessions)
        status, card = _request(
            legacy_info.api_url + "/api/v1/archives/scope-card",
            token=legacy_info.token,
        )
        assert status == 200
        status, entities = _request(
            legacy_info.api_url + "/api/v1/entities?limit=200",
            token=legacy_info.token,
        )
        assert status == 200
        assert configured_session_id not in [str(item) for item in entities["ids"]]
        status, created_legacy = _request(
            legacy_info.api_url + "/api/v1/sessions",
            method="POST",
            token=legacy_info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path / "legacy-new")},
        )
        assert status == 201
        legacy_entity = await legacy.session_engine.get(  # type: ignore[union-attr]
            EntityId(str(created_legacy["id"]))
        )
        assert legacy_entity is not None
        assert legacy_entity.archive_id == "legacy"
    finally:
        legacy.stop()
