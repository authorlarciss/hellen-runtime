"""tau: optional persistent runtime text index and archive text search API."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.alpha import TextSearchMode

from hellen_runtime.archives import MAX_TEXT_SEARCH_LIMIT
from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_WRITE,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _int_value(value: object) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_TEXT_INDEX_PATH",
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
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    for entity in await runtime.session_engine.list(include_deleted=True):
        if str(entity.kind) == "hellen.session.session":
            return entity
    raise AssertionError("no session template entity")


async def _seed_text_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    title: str,
    deleted: bool = False,
) -> None:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "hellen.session.session_title":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/text/{entity_id}"),)
        else:
            facets[axis] = values
    facets["hellen.session.session_title"] = (TextValue(value=title),)
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors


async def _seed_corpus_impl(runtime: Runtime, info: Any, tmp_path: Path) -> str:
    status, created = _request(
        info.api_url + "/api/v1/sessions",
        method="POST",
        token=info.token,
        payload={"role": "role-assistant", "cwd": str(tmp_path)},
    )
    assert status == 201
    sid = str(created["id"])
    status, _ = _request(
        info.api_url + f"/api/v1/sessions/{sid}/participants",
        method="POST",
        token=info.token,
        payload={
            "participant_id": "alice",
            "kind": "agent",
            "display_name": "Alice Worker",
        },
    )
    assert status == 201
    for archive_id, entity_id, title, deleted in (
        ("legacy", "ru", "Привет, мир! Подстрока для триграмм.", False),
        ("legacy", "en", "prefix_substring_suffix", False),
        ("legacy", "rank-strong", "hello hello hello other words", False),
        ("legacy", "rank-weak", "hello world", False),
        ("legacy", "same", "legacy hello same", False),
        ("legacy", "deleted-doc", "deleted unique token", True),
        ("arc-a", "same", "archive hello same", False),
        ("arc-a", "a-doc", "alpha hello archived", False),
        ("arc-b", "b-doc", "beta archived", False),
    ):
        await _seed_text_entity(
            runtime,
            archive_id=archive_id,
            entity_id=entity_id,
            title=title,
            deleted=deleted,
        )
    return sid


async def _build_indexed_runtime(
    tmp_path: Path,
    client_tokens: dict[str, ClientToken],
) -> tuple[Runtime, Any, str, Path]:
    data_dir = tmp_path / "data"
    index_path = tmp_path / "text-index" / "fts.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    seed_info = await seed_runtime.start()
    try:
        sid = await _seed_corpus_impl(seed_runtime, seed_info, tmp_path)
    finally:
        seed_runtime.stop()
    runtime = Runtime(
        data_dir,
        text_index_path=index_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    return runtime, info, sid, index_path


async def test_text_index_search_modes_axes_ranking_scope_allowlist_and_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "text-index-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "reader"
    reader_a = "reader-a"
    writer = "writer"
    sessions_reader = "sessions-reader"
    settings_writer = "settings-writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        reader_a: ClientToken(
            "ra",
            "user:ra",
            frozenset({SCOPE_ARCHIVE_READ}),
            archive_ids=frozenset({"arc-a"}),
        ),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
    }
    runtime, info, sid, index_path = await _build_indexed_runtime(
        tmp_path,
        client_tokens,
    )
    try:
        assert info.text_index["enabled"] is True
        assert info.text_index["path"] == str(index_path)
        assert info.text_index["backend"] == "sqlite"
        assert _int_value(info.text_index["entries"]) >= 6
        assert _int_value(info.text_index["entities"]) >= 5
        assert "legacy" in info.text_index["archives"]
        assert "arc-a" in info.text_index["archives"]
        assert "arc-b" in info.text_index["archives"]
        assert "hellen.session.session_title" in info.text_index["axes"]
        assert "hellen.session.participant_display_name" in info.text_index["axes"]
        assert "text_index" in info.capabilities
        assert "archives.text_index" in info.capabilities
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=settings_writer,
        )
        assert status == 200
        assert "text_index" in caps["capabilities"]
        assert caps["text_index"]["enabled"] is True
        config = caps["config"]
        assert isinstance(config, dict)
        config_text = config["text_index"]
        assert isinstance(config_text, dict)
        assert config_text["entries"] == info.text_index["entries"]
        ready_text = ready_payload(info)["text_index"]
        assert isinstance(ready_text, dict)
        assert ready_text["enabled"] is True

        base = info.api_url
        search_url = base + "/api/v1/archives/legacy/search/text"
        status, ranked = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "hello"},
        )
        assert status == 200
        assert ranked["archive_id"] == "legacy"
        assert ranked["mode"] == "unicode"
        assert ranked["snippet"] is False
        assert ranked["limit"] == 50
        hits = ranked["hits"]
        assert ranked["count"] == len(hits)
        assert len(hits) >= 3
        assert hits[0]["id"] == "rank-strong"
        assert all(hit["archive_id"] == "legacy" for hit in hits)
        assert all(hit["axis"] == "hellen.session.session_title" for hit in hits)
        assert all(isinstance(hit["score"], float) for hit in hits)
        assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
        assert all(hit["snippet"] is None for hit in hits)
        for hit in hits:
            assert set(hit) == {
                "id",
                "archive_id",
                "axis",
                "text",
                "score",
                "snippet",
            }
        serialized = json.dumps(ranked)
        assert secret not in serialized
        assert "provenance" not in serialized
        assert "artifacts" not in serialized

        # Archive scope isolates same raw ids and archived content.
        status, legacy_archived = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "archived"},
        )
        assert status == 200
        assert legacy_archived["hits"] == []
        status, arc_a = _request(
            base + "/api/v1/archives/arc-a/search/text",
            method="POST",
            token=reader,
            payload={"query": "hello"},
        )
        assert status == 200
        assert {hit["id"] for hit in arc_a["hits"]} == {"same", "a-doc"}
        assert all(hit["archive_id"] == "arc-a" for hit in arc_a["hits"])
        status, arc_b = _request(
            base + "/api/v1/archives/arc-b/query/text",
            method="POST",
            token=reader,
            payload={"query": "archived"},
        )
        assert status == 200
        assert [hit["id"] for hit in arc_b["hits"]] == ["b-doc"]

        # Unicode Cyrillic + trigram substring + snippet.
        status, cyr = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "привет"},
        )
        assert status == 200
        assert [hit["id"] for hit in cyr["hits"]] == ["ru"]
        status, trigram = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "ривет", "mode": "trigram"},
        )
        assert status == 200
        assert [hit["id"] for hit in trigram["hits"]] == ["ru"]
        status, trigram_en = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "substr", "mode": TextSearchMode.TRIGRAM.value},
        )
        assert status == 200
        assert [hit["id"] for hit in trigram_en["hits"]] == ["en"]
        status, unicode_sub = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "substr", "mode": "unicode"},
        )
        assert status == 200
        assert unicode_sub["hits"] == []
        status, snippet = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "привет", "snippet": True},
        )
        assert status == 200
        assert snippet["snippet"] is True
        snippet_hit = snippet["hits"][0]
        assert snippet_hit["snippet"] is not None
        assert "<mark>" in snippet_hit["snippet"]
        assert "привет" in snippet_hit["snippet"].lower()

        # Axes filter: answer on participant display name, not session title.
        status, axes_hit = _request(
            search_url,
            method="POST",
            token=reader,
            payload={
                "query": "worker",
                "axes": ["hellen.session.participant_display_name"],
            },
        )
        assert status == 200
        assert axes_hit["axes"] == ["hellen.session.participant_display_name"]
        assert axes_hit["hits"]
        assert all(
            hit["axis"] == "hellen.session.participant_display_name" for hit in axes_hit["hits"]
        )
        status, axes_miss = _request(
            search_url,
            method="POST",
            token=reader,
            payload={
                "query": "worker",
                "axes": ["hellen.session.session_title"],
            },
        )
        assert status == 200
        assert axes_miss["hits"] == []
        status, axes_hello = _request(
            search_url,
            method="POST",
            token=reader,
            payload={
                "query": "hello",
                "axes": ["hellen.session.participant_display_name"],
            },
        )
        assert status == 200
        assert axes_hello["hits"] == []

        # Limit cap and invalid payloads.
        status, capped = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "hello", "limit": 1000},
        )
        assert status == 200
        assert capped["limit"] == MAX_TEXT_SEARCH_LIMIT
        assert capped["count"] <= MAX_TEXT_SEARCH_LIMIT
        bad_payloads: tuple[dict[str, Any], ...] = (
            {},
            {"query": ""},
            {"query": "   "},
            {"query": 123},
            {"query": "hello", "unknown": 1},
            {"query": "hello", "mode": "porter"},
            {"query": "hello", "mode": 1},
            {"query": "hello", "axes": "hellen.session.session_title"},
            {"query": "hello", "axes": [""]},
            {"query": "hello", "axes": [123]},
            {"query": "hello", "limit": 0},
            {"query": "hello", "limit": -1},
            {"query": "hello", "limit": True},
            {"query": "hello", "limit": "5"},
            {"query": "hello", "snippet": "yes"},
            {"query": "hello", "snippet": 1},
        )
        for payload in bad_payloads:
            status, problem = _request(
                search_url,
                method="POST",
                token=reader,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # Allowlist/scope/reserved/missing/method.
        status, allowed_a = _request(
            base + "/api/v1/archives/arc-a/search/text",
            method="POST",
            token=reader_a,
            payload={"query": "hello"},
        )
        assert status == 200
        assert {hit["id"] for hit in allowed_a["hits"]} == {"same", "a-doc"}
        for archive_id in ("legacy", "arc-b"):
            status, forbidden = _request(
                base + f"/api/v1/archives/{archive_id}/search/text",
                method="POST",
                token=reader_a,
                payload={"query": "hello"},
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        for token in (writer, sessions_reader):
            status, forbidden_scope = _request(
                search_url,
                method="POST",
                token=token,
                payload={"query": "hello"},
            )
            assert status == 403, token
            assert forbidden_scope["code"] == "forbidden"
        status, reserved_master = _request(
            base + "/api/v1/archives/hellen.catalog/search/text",
            method="POST",
            token=info.token,
            payload={"query": "hello"},
        )
        assert status == 404
        assert reserved_master["code"] == "archive_not_found"
        status, missing = _request(
            base + "/api/v1/archives/no-such/search/text",
            method="POST",
            token=reader,
            payload={"query": "hello"},
        )
        assert status == 404
        assert missing["code"] == "archive_not_found"
        status, method_problem = _request(
            search_url,
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"
        # Search does not leak participant/session env.
        assert sid
    finally:
        runtime.stop()


async def test_text_index_disabled_rebuild_reopen_env_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    settings_writer = "settings-writer"
    reader = "reader"
    writer = "writer"
    sessions_reader = "sessions-reader"
    client_tokens = {
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    index_path = tmp_path / "index" / "text.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    seed_info = await seed_runtime.start()
    try:
        await _seed_corpus_impl(seed_runtime, seed_info, tmp_path)
    finally:
        seed_runtime.stop()

    # Disabled (no path) fixed behavior: 409 for search and rebuild.
    disabled_runtime = Runtime(data_dir, client_tokens=client_tokens)
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_info.text_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert "text_index" not in disabled_info.capabilities
        status, caps = _request(
            disabled_info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        assert caps["text_index"]["enabled"] is False
        status, disabled_search = _request(
            disabled_info.api_url + "/api/v1/archives/legacy/search/text",
            method="POST",
            token=reader,
            payload={"query": "hello"},
        )
        assert status == 409
        assert disabled_search["code"] == "text_index_disabled"
        status, disabled_rebuild = _request(
            disabled_info.api_url + "/api/v1/text-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 409
        assert disabled_rebuild["code"] == "text_index_disabled"
    finally:
        disabled_runtime.stop()

    runtime = Runtime(
        data_dir,
        text_index_path=index_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        assert info.text_index["enabled"] is True
        # Direct storage writes are synchronized live by the storage decorator.
        await _seed_text_entity(
            runtime,
            archive_id="legacy",
            entity_id="new-doc",
            title="brandnew unique token",
        )
        base = info.api_url
        search_url = base + "/api/v1/archives/legacy/search/text"
        status, before = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "brandnew"},
        )
        assert status == 200
        assert [hit["id"] for hit in before["hits"]] == ["new-doc"]

        rebuild_url = base + "/api/v1/text-index/rebuild"
        for token in (writer, reader, sessions_reader):
            status, forbidden = _request(
                rebuild_url,
                method="POST",
                token=token,
                payload={},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        status, method_problem = _request(
            rebuild_url,
            method="GET",
            token=settings_writer,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"
        status, rebuilt = _request(
            rebuild_url,
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert rebuilt["enabled"] is True
        assert rebuilt["path"] == str(index_path)
        assert rebuilt["rebuilt"] is True
        assert "legacy" in rebuilt["archives"]
        assert "hellen.session.session_title" in rebuilt["axes"]
        assert _int_value(rebuilt["entries"]) >= _int_value(info.text_index["entries"]) + 1
        status, after = _request(
            search_url,
            method="POST",
            token=reader,
            payload={"query": "brandnew"},
        )
        assert status == 200
        assert [hit["id"] for hit in after["hits"]] == ["new-doc"]
        status, caps = _request(
            base + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        assert caps["text_index"]["entries"] == rebuilt["entries"]
        assert runtime.text_index_metadata["entries"] == rebuilt["entries"]
    finally:
        runtime.stop()
    assert runtime.text_index is None

    # Reopen uses persisted storage rebuild and index path remains usable.
    reopened = Runtime(
        data_dir,
        text_index_path=index_path,
        client_tokens=client_tokens,
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_info.text_index["enabled"] is True
        assert _int_value(reopened_info.text_index["entries"]) >= 1
        status, reopened_hit = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/search/text",
            method="POST",
            token=reader,
            payload={"query": "brandnew"},
        )
        assert status == 200
        assert [hit["id"] for hit in reopened_hit["hits"]] == ["new-doc"]
    finally:
        reopened.stop()

    # Env path resolution and explicit None override.
    env_path = tmp_path / "env-text-index" / "fts.sqlite"
    monkeypatch.setenv("HELLEN_TEXT_INDEX_PATH", str(env_path))
    env_runtime = Runtime(data_dir, client_tokens=client_tokens)
    env_info = await env_runtime.start()
    try:
        assert env_info.text_index["enabled"] is True
        assert env_info.text_index["path"] == str(env_path)
    finally:
        env_runtime.stop()
    override_runtime = Runtime(
        data_dir,
        text_index_path=None,
        client_tokens=client_tokens,
    )
    override_info = await override_runtime.start()
    try:
        assert override_info.text_index["enabled"] is False
        assert override_info.text_index["path"] is None
    finally:
        override_runtime.stop()

    # CLI parser accepts --text-index path and none; ready_payload includes field.
    parser = _parser()
    parsed_path = parser.parse_args(["--data-dir", str(data_dir), "--text-index", str(index_path)])
    assert parsed_path.text_index_path == index_path
    parsed_none = parser.parse_args(["--data-dir", str(data_dir), "--text-index", "none"])
    assert parsed_none.text_index_path is None
    assert "text_index" in ready_payload(override_info)


def test_text_index_invalid_path_fails_fast(tmp_path: Path) -> None:
    directory = tmp_path / "dir"
    directory.mkdir()
    with pytest.raises(ValueError, match="text_index_path"):
        Runtime(tmp_path / "data", text_index_path=directory)
