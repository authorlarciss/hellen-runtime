"""tau: optional persistent vector index runtime wiring."""

from __future__ import annotations

import json
import math
from dataclasses import replace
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

from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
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
    plugin: str = "clip",
    version: str = "1",
    deleted: bool = False,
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
        derived_by=Derivation(plugin=plugin, version=version, at=NOW),
    )
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/vec/{entity_id}"),)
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
    if deleted:
        stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
        assert stored is not None
        errors = await storage.upsert(replace(stored, deleted_at=NOW))
        assert not errors, errors


async def test_vector_index_rebuild_search_parity_entity_fallback_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    client_tokens = {
        reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    data_dir = tmp_path / "data"
    index_path = tmp_path / "index" / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    seed_info = await seed_runtime.start()
    try:
        assert seed_info.vector_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert "vector_index" not in seed_info.capabilities
        for entity_id, vector, plugin, deleted in (
            ("sim-a", (1.0, 0.0), "clip", False),
            ("sim-b", (0.8, 0.6), "clip", False),
            ("sim-c", (0.0, 1.0), "clip", False),
            ("model-other", (1.0, 0.0), "other", False),
            ("sim-deleted", (1.0, 0.0), "clip", True),
        ):
            await _seed_embedding(
                seed_runtime,
                archive_id="legacy",
                entity_id=entity_id,
                vector=vector,
                plugin=plugin,
                deleted=deleted,
            )
        await _seed_embedding(
            seed_runtime,
            archive_id="arc-a",
            entity_id="alpha-a",
            vector=(1.0, 0.0),
        )
        await _seed_embedding(
            seed_runtime,
            archive_id="arc-a",
            entity_id="alpha-b",
            vector=(0.0, 1.0),
        )
        await _seed_embedding(
            seed_runtime,
            archive_id="arc-b",
            entity_id="beta-a",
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
        assert index_path.exists()
        assert runtime.vector_index is not None
        assert runtime.vector_index_path == index_path
        assert info.vector_index["enabled"] is True
        assert info.vector_index["path"] == str(index_path)
        assert info.vector_index["entries"] == 7
        assert info.vector_index["models"] == 2
        assert info.vector_index["backend"] == "sqlite"
        assert "vector_index" in info.capabilities
        assert "archives.vector_index" in info.capabilities
        ready = ready_payload(info)
        assert ready["vector_index"] == info.vector_index
        status, caps = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        assert caps["vector_index"] == info.vector_index
        assert caps["config"]["vector_index"] == info.vector_index
        base = info.api_url + "/api/v1/archives"
        storage: Any = runtime.archive_storage
        assert storage is not None

        # Parity with storage-based search for vector payload.
        storage_hits = await storage.similar_to(
            [1.0, 0.0],
            model="clip@1",
            k=10,
            archive_id="legacy",
        )
        status, result = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in result["hits"]] == ["sim-a", "sim-b", "sim-c"]
        assert [hit["id"] for hit in result["hits"]] == [str(hit.id) for hit in storage_hits]
        for api_hit, storage_hit in zip(result["hits"], storage_hits, strict=True):
            assert api_hit["archive_id"] == "legacy"
            assert math.isclose(api_hit["score"], storage_hit.score, abs_tol=1e-6)
        assert result["model"] == "clip@1"
        assert result["k"] == 10

        # k / min_score / model isolation through index.
        status, top1 = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1", "k": 1},
        )
        assert status == 200
        assert [hit["id"] for hit in top1["hits"]] == ["sim-a"]
        status, threshold = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={
                "vector": [1.0, 0.0],
                "model": "clip@1",
                "min_score": 0.5,
            },
        )
        assert status == 200
        assert [hit["id"] for hit in threshold["hits"]] == ["sim-a", "sim-b"]
        status, other = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "other@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in other["hits"]] == ["model-other"]

        # Entity-bound search/exclude_source via index object_id binding.
        status, bound_default = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a"},
        )
        assert status == 200
        assert "sim-a" not in [hit["id"] for hit in bound_default["hits"]]
        assert [hit["id"] for hit in bound_default["hits"]] == ["sim-b", "sim-c"]
        status, bound_all = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "exclude_source": False},
        )
        assert status == 200
        assert bound_all["hits"] == result["hits"]
        status, bound_k1 = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-a", "k": 1},
        )
        assert status == 200
        assert [hit["id"] for hit in bound_k1["hits"]] == ["sim-b"]

        # Archive isolation via index search scope.
        status, alpha = _request(
            base + "/arc-a/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in alpha["hits"]] == ["alpha-a", "alpha-b"]
        assert all(hit["archive_id"] == "arc-a" for hit in alpha["hits"])
        status, beta = _request(
            base + "/arc-b/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in beta["hits"]] == ["beta-a"]
        assert beta["hits"][0]["archive_id"] == "arc-b"

        # Fallback to storage.similar_to when index becomes unavailable.
        async def close_index() -> None:
            index = runtime.vector_index
            assert index is not None
            close = getattr(index, "close", None)
            assert callable(close)
            close()

        await runtime._call_on_loop(close_index())
        status, fallback = _request(
            base + "/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert fallback["hits"] == result["hits"]
    finally:
        runtime.stop()

    # Rebuild after adding new embedding while runtime is stopped/unindexed.
    seed_more = Runtime(data_dir, client_tokens=client_tokens)
    await seed_more.start()
    try:
        await _seed_embedding(
            seed_more,
            archive_id="legacy",
            entity_id="sim-new",
            vector=(0.6, 0.8),
        )
    finally:
        seed_more.stop()

    reopened = Runtime(
        data_dir,
        vector_index_path=index_path,
        client_tokens=client_tokens,
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_info.vector_index["enabled"] is True
        assert reopened_info.vector_index["entries"] == 8
        status, rebuilt = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in rebuilt["hits"]] == [
            "sim-a",
            "sim-b",
            "sim-new",
            "sim-c",
        ]
    finally:
        reopened.stop()

    reopened_again = Runtime(
        data_dir,
        vector_index_path=index_path,
        client_tokens=client_tokens,
    )
    again_info = await reopened_again.start()
    try:
        assert again_info.vector_index["entries"] == 8
        status, again = _request(
            again_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "sim-new"},
        )
        assert status == 200
        assert "sim-new" not in [hit["id"] for hit in again["hits"]]
        assert [hit["id"] for hit in again["hits"]][0] == "sim-b"
    finally:
        reopened_again.stop()


async def test_vector_index_config_env_cli_invalid_path_and_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
    index_path = tmp_path / "env-index.sqlite"

    # Default None: legacy behavior, metadata disabled.
    default_runtime = Runtime(data_dir)
    default_info = await default_runtime.start()
    try:
        assert default_info.vector_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert default_runtime.vector_index is None
        assert default_runtime.vector_index_path is None
        assert "vector_index" not in default_info.capabilities
    finally:
        default_runtime.stop()

    # Env HELLEN_VECTOR_INDEX_PATH enables index.
    monkeypatch.setenv("HELLEN_VECTOR_INDEX_PATH", str(index_path))
    env_runtime = Runtime(data_dir)
    env_info = await env_runtime.start()
    try:
        assert env_info.vector_index["enabled"] is True
        assert env_info.vector_index["path"] == str(index_path)
        assert env_info.vector_index["entries"] == 0
        assert env_runtime.vector_index_path == index_path
        assert index_path.exists()
    finally:
        env_runtime.stop()

    # Explicit None overrides env.
    disabled_runtime = Runtime(data_dir, vector_index_path=None)
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_info.vector_index["enabled"] is False
        assert disabled_info.vector_index["path"] is None
        assert disabled_runtime.vector_index is None
    finally:
        disabled_runtime.stop()

    # CLI parser supports --vector-index path and none.
    parsed_path = _parser().parse_args(["--vector-index", str(index_path)])
    assert parsed_path.vector_index_path == index_path
    parsed_none = _parser().parse_args(["--vector-index", "none"])
    assert parsed_none.vector_index_path is None
    with pytest.raises(SystemExit):
        _parser().parse_args(["--vector-index", ""])

    # Invalid paths fail fast with ValueError.
    with pytest.raises(ValueError):
        Runtime(data_dir, vector_index_path=tmp_path)
    parent_file = tmp_path / "parent-file"
    parent_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        Runtime(data_dir, vector_index_path=parent_file / "index.sqlite")
    bad_file = tmp_path / "not-sqlite.sqlite"
    bad_file.write_text("this is not sqlite", encoding="utf-8")
    broken_runtime = Runtime(data_dir, vector_index_path=bad_file)
    with pytest.raises(ValueError):
        await broken_runtime.start()
