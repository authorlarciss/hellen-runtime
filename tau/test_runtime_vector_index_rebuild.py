"""tau: live vector index rebuild endpoint."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import (
    ArtifactRef,
    Derivation,
    Entity,
    EntityId,
    TextValue,
)
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_ROLE,
    make_embedding_artifact,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_WRITE,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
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


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    entities = await runtime.session_engine.list(include_deleted=True)
    for entity in entities:
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _seed_embedding(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    vector: tuple[float, ...],
) -> None:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_embedding_artifact(vector)
    errors = await storage.put_artifact(artifact)
    assert not errors, errors
    reference = ArtifactRef(
        content_hash=artifact.content_hash,
        media_type=artifact.media_type,
        size=artifact.size,
        derived_by=Derivation(plugin="clip", version="1", at=NOW),
    )
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/rebuild/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts={EMBEDDING_ROLE: reference},
        archive_id=archive_id,
    )
    errors = await storage.upsert(entity)
    assert not errors, errors


async def test_vector_index_rebuild_scope_live_search_metadata_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "rebuild-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    settings_writer = "settings-writer"
    archive_writer = "archive-writer"
    reader = "archive-reader"
    sessions_reader = "sessions-reader"
    client_tokens = {
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        archive_writer: ClientToken(
            "aw",
            "user:aw",
            frozenset({SCOPE_ARCHIVE_WRITE}),
        ),
        reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
    }
    data_dir = tmp_path / "data"
    index_path = tmp_path / "index" / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_embedding(
            seed_runtime,
            archive_id="legacy",
            entity_id="old",
            vector=(1.0, 0.0),
        )
    finally:
        seed_runtime.stop()

    runtime = Runtime(
        data_dir,
        vector_index_path=index_path,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        base = info.api_url
        rebuild_url = base + "/api/v1/vector-index/rebuild"
        assert info.vector_index["entries"] == 1

        # Direct storage embedding seed is synchronized live by the decorator.
        await _seed_embedding(
            runtime,
            archive_id="legacy",
            entity_id="new",
            vector=(0.9, 0.1),
        )
        status, before_rebuild = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in before_rebuild["hits"]] == ["old", "new"]

        # Scope: settings.write required; archive.write/read/sessions forbidden.
        for token in (archive_writer, reader, sessions_reader):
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

        # Rebuild via settings.write token: new embedding visible without restart.
        status, rebuilt = _request(
            rebuild_url,
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert rebuilt["enabled"] is True
        assert rebuilt["path"] == str(index_path)
        assert rebuilt["entries"] == 2
        assert rebuilt["models"] == 1
        assert rebuilt["archives"] == ["legacy"]
        assert rebuilt["backend"] == "sqlite"
        assert rebuilt["rebuilt"] is True
        assert rebuilt["scanned"] >= 2
        assert rebuilt["indexed"] == 2
        assert rebuilt["skipped"] == 0
        assert rebuilt["skipped_count"] == 0
        assert rebuilt["warnings"] == 0
        assert rebuilt["rebuild"] == {
            "rebuilt": True,
            "scanned": rebuilt["scanned"],
            "indexed": 2,
            "skipped": 0,
            "skipped_count": 0,
            "warnings": 0,
            "warnings_count": 0,
        }
        assert secret not in json.dumps(rebuilt)

        status, after_rebuild = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in after_rebuild["hits"]] == ["old", "new"]
        assert math.isclose(after_rebuild["hits"][0]["score"], 1.0, abs_tol=1e-6)
        assert math.isclose(
            after_rebuild["hits"][1]["score"],
            0.9 / math.sqrt(0.9**2 + 0.1**2),
            abs_tol=1e-6,
        )

        # Metadata/capabilities reflect updated entries.
        status, caps = _request(base + "/api/v1/capabilities", token=reader)
        assert status == 200
        assert caps["vector_index"]["entries"] == 2
        assert caps["vector_index"]["path"] == str(index_path)
        assert caps["config"]["vector_index"]["entries"] == 2
        assert runtime.vector_index_metadata["entries"] == 2
        assert runtime.info is not None
        assert runtime.info.vector_index["entries"] == 2
    finally:
        runtime.stop()

    # Reopen preserves rebuilt index entries and search results.
    reopened = Runtime(
        data_dir,
        vector_index_path=index_path,
        client_tokens=client_tokens,
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_info.vector_index["entries"] == 2
        status, hits = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "new"},
        )
        assert status == 200
        assert [hit["id"] for hit in hits["hits"]] == ["old"]
    finally:
        reopened.stop()


async def test_vector_index_rebuild_disabled_invalid_and_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    settings_writer = "settings-writer"
    client_tokens = {
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
    }
    data_dir = tmp_path / "data"
    disabled = Runtime(data_dir, client_tokens=client_tokens)
    info = await disabled.start()
    try:
        status, problem = _request(
            info.api_url + "/api/v1/vector-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 409
        assert problem["code"] == "vector_index_disabled"
    finally:
        disabled.stop()

    # Invalid path config fails fast (directory / non-sqlite file).
    with pytest.raises(ValueError):
        Runtime(data_dir, vector_index_path=tmp_path)
    bad_file = tmp_path / "not-sqlite.sqlite"
    bad_file.write_text("not sqlite", encoding="utf-8")
    broken = Runtime(data_dir, vector_index_path=bad_file)
    with pytest.raises(ValueError):
        await broken.start()

    # Rebuild failure when configured index became unavailable -> 503.
    index_path = tmp_path / "index.sqlite"
    runtime = Runtime(
        data_dir,
        vector_index_path=index_path,
        client_tokens=client_tokens,
    )
    live_info = await runtime.start()
    try:

        async def close_index() -> None:
            index = runtime.vector_index
            assert index is not None
            close = getattr(index, "close", None)
            assert callable(close)
            close()

        await runtime._call_on_loop(close_index())
        status, problem = _request(
            live_info.api_url + "/api/v1/vector-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 503
        assert problem["code"] == "vector_index_unavailable"
    finally:
        runtime.stop()
