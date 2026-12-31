"""tau: optional HNSW runtime vector index backend wiring."""

from __future__ import annotations

import json
import math
import sys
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
from hellen_storage.psi.contracts.beta import HnswVectorIndex

from hellen_runtime.main import _parser, ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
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
        "HELLEN_HNSW_INDEX_PATH",
        "HELLEN_TEXT_INDEX_PATH",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_TOOL_AUDIT_LOG",
        "HELLEN_SHELL_MODE",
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


def _cosine_distance(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    ln = math.sqrt(sum(a * a for a in left))
    rn = math.sqrt(sum(b * b for b in right))
    if ln == 0.0 or rn == 0.0:
        return 1.0
    return 1.0 - max(-1.0, min(1.0, dot / (ln * rn)))


class FakeIndex:
    def __init__(self, space: str, dim: int) -> None:
        self.space = space
        self.dim = dim
        self.items: dict[int, list[float]] = {}
        self.deleted: set[int] = set()
        self.max_elements = 0
        self.ef = 0

    def init_index(
        self,
        *,
        max_elements: int,
        ef_construction: int = 200,
        M: int = 16,  # noqa: N803
        random_seed: int = 100,
    ) -> None:
        del ef_construction, M, random_seed
        self.max_elements = max_elements

    def resize_index(self, new_size: int) -> None:
        self.max_elements = new_size

    def add_items(self, vectors: list[list[float]], ids: list[int]) -> None:
        for vector, label in zip(vectors, ids, strict=True):
            self.items[int(label)] = [float(value) for value in vector]
            self.deleted.discard(int(label))
            self.max_elements = max(self.max_elements, int(label) + 1)

    def mark_deleted(self, label: int) -> None:
        self.deleted.add(int(label))

    def set_ef(self, value: int) -> None:
        self.ef = value

    def get_current_count(self) -> int:
        return len(set(self.items) - self.deleted)

    def knn_query(
        self,
        vectors: list[list[float]],
        k: int,
    ) -> tuple[list[list[int]], list[list[float]]]:
        query = [float(value) for value in vectors[0]]
        candidates = [
            (label, _cosine_distance(query, vector))
            for label, vector in self.items.items()
            if label not in self.deleted
        ]
        candidates.sort(key=lambda item: (item[1], item[0]))
        selected = candidates[: max(1, min(k, len(candidates)))]
        return (
            [[label for label, _ in selected]],
            [[distance for _, distance in selected]],
        )

    def save_index(self, path: str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "dim": self.dim,
                    "max_elements": self.max_elements,
                    "items": self.items,
                    "deleted": sorted(self.deleted),
                }
            ),
            encoding="utf-8",
        )

    def load_index(self, path: str, max_elements: int = 0) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.items = {int(key): value for key, value in payload["items"].items()}
        self.deleted = {int(value) for value in payload["deleted"]}
        self.max_elements = max(int(payload["max_elements"]), max_elements)


class FakeHnswlib:
    class Index(FakeIndex):
        pass


def fake_hnswlib() -> Any:
    return FakeHnswlib


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    for entity in await runtime.session_engine.list(include_deleted=True):
        if str(entity.kind) == "hellen.session.session":
            return entity
    raise AssertionError("no session template entity")


async def _seed_embedding(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    vector: tuple[float, ...],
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
        derived_by=Derivation(plugin="clip", version="1", at=NOW),
    )
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/hnsw/{entity_id}"),)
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


async def test_hnsw_config_defaults_precedence_invalid_paths_mutual_exclusion_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    data_dir = tmp_path / "data"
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
        assert default_runtime.hnsw_index_path is None
        assert default_runtime.vector_index_backend is None
        assert "vector_index" not in default_info.capabilities
    finally:
        default_runtime.stop()

    hnsw_dir = tmp_path / "hnsw-index"
    monkeypatch.setenv("HELLEN_HNSW_INDEX_PATH", str(hnsw_dir))
    env_runtime = Runtime(data_dir)
    assert env_runtime.hnsw_index_path == hnsw_dir
    assert env_runtime.vector_index_path is None
    assert env_runtime.vector_index_backend == "hnsw"
    # Explicit None disables env HNSW and keeps default metadata exact.
    disabled_runtime = Runtime(data_dir, hnsw_index_path=None)
    disabled_info = await disabled_runtime.start()
    try:
        assert disabled_info.vector_index == {
            "enabled": False,
            "path": None,
            "entries": 0,
        }
        assert disabled_runtime.hnsw_index_path is None
        assert disabled_runtime.vector_index_backend is None
    finally:
        disabled_runtime.stop()

    # CLI --hnsw-index path/none/empty.
    parsed = _parser().parse_args(["--hnsw-index", str(hnsw_dir)])
    assert parsed.hnsw_index_path == hnsw_dir
    parsed_none = _parser().parse_args(["--hnsw-index", "none"])
    assert parsed_none.hnsw_index_path is None
    with pytest.raises(SystemExit):
        _parser().parse_args(["--hnsw-index", ""])

    # HNSW path must be a directory path; file and bad parent fail fast.
    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="hnsw_index_path"):
        Runtime(data_dir, hnsw_index_path=file_path)
    parent_file = tmp_path / "parent-file"
    parent_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="hnsw_index_path"):
        Runtime(data_dir, hnsw_index_path=parent_file / "hnsw")
    with pytest.raises(ValueError, match="hnsw_index_path"):
        Runtime(data_dir, hnsw_index_path="   ")

    # Mutual exclusion fail-fast across explicit/env combinations.
    vector_path = tmp_path / "vectors.sqlite"
    with pytest.raises(ValueError, match="mutually exclusive"):
        Runtime(
            data_dir,
            vector_index_path=vector_path,
            hnsw_index_path=hnsw_dir,
        )
    monkeypatch.delenv("HELLEN_HNSW_INDEX_PATH", raising=False)
    monkeypatch.setenv("HELLEN_VECTOR_INDEX_PATH", str(vector_path))
    with pytest.raises(ValueError, match="mutually exclusive"):
        Runtime(data_dir, hnsw_index_path=hnsw_dir)
    monkeypatch.delenv("HELLEN_VECTOR_INDEX_PATH", raising=False)
    monkeypatch.setenv("HELLEN_HNSW_INDEX_PATH", str(hnsw_dir))
    with pytest.raises(ValueError, match="mutually exclusive"):
        Runtime(data_dir, vector_index_path=vector_path)
    monkeypatch.setenv("HELLEN_VECTOR_INDEX_PATH", str(vector_path))
    with pytest.raises(ValueError, match="mutually exclusive"):
        Runtime(data_dir)
    # Explicit None clears its env side and permits the other backend.
    hnsw_env_runtime = Runtime(data_dir, vector_index_path=None)
    assert hnsw_env_runtime.vector_index_backend == "hnsw"
    assert hnsw_env_runtime.hnsw_index_path == hnsw_dir
    monkeypatch.delenv("HELLEN_HNSW_INDEX_PATH", raising=False)
    sqlite_env_runtime = Runtime(data_dir, hnsw_index_path=None)
    assert sqlite_env_runtime.vector_index_backend == "sqlite"
    assert sqlite_env_runtime.vector_index_path == vector_path
    assert sqlite_env_runtime.hnsw_index_path is None

    # Missing hnswlib fails fast at startup with a clear error.
    monkeypatch.delenv("HELLEN_VECTOR_INDEX_PATH", raising=False)
    monkeypatch.delenv("HELLEN_HNSW_INDEX_PATH", raising=False)
    if not HnswVectorIndex.is_available():
        missing_runtime = Runtime(
            tmp_path / "missing-data",
            hnsw_index_path=tmp_path / "missing-hnsw",
        )
        with pytest.raises(ValueError) as exc_info:
            await missing_runtime.start()
        assert "hnswlib" in str(exc_info.value).lower()
        assert missing_runtime.vector_index is None
        assert missing_runtime.vector_index_backend == "hnsw"
        assert missing_runtime.vector_index_metadata["enabled"] is False
        missing_runtime.stop()


async def test_hnsw_backend_bootstrap_similar_rebuild_metadata_reopen_and_live_embed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "hnswlib", fake_hnswlib())
    reader = "reader"
    writer = "writer"
    settings_writer = "settings-writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
    }
    data_dir = tmp_path / "data"
    hnsw_dir = tmp_path / "hnsw-index"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        for archive_id, entity_id, vector, deleted in (
            ("legacy", "sim-a", (1.0, 0.0), False),
            ("legacy", "sim-b", (0.8, 0.6), False),
            ("legacy", "sim-c", (0.0, 1.0), False),
            ("legacy", "sim-deleted", (1.0, 0.0), True),
            ("arc-a", "alpha-a", (1.0, 0.0), False),
        ):
            await _seed_embedding(
                seed_runtime,
                archive_id=archive_id,
                entity_id=entity_id,
                vector=vector,
                deleted=deleted,
            )
    finally:
        seed_runtime.stop()

    runtime = Runtime(
        data_dir,
        hnsw_index_path=hnsw_dir,
        client_tokens=client_tokens,
    )
    info = await runtime.start()
    try:
        assert hnsw_dir.is_dir()
        assert runtime.hnsw_index_path == hnsw_dir
        assert runtime.vector_index_path is None
        assert runtime.vector_index_backend == "hnsw"
        assert runtime.vector_index is not None
        assert isinstance(runtime.vector_index, HnswVectorIndex)
        assert info.vector_index["enabled"] is True
        assert info.vector_index["path"] == str(hnsw_dir)
        assert info.vector_index["entries"] == 4
        assert info.vector_index["models"] == 1
        assert info.vector_index["model_keys"] == ["clip@1"]
        assert info.vector_index["archives"] == ["arc-a", "legacy"]
        assert info.vector_index["backend"] == "hnsw"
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
        status, similar = _request(
            info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in similar["hits"]] == [
            "sim-a",
            "sim-b",
            "sim-c",
        ]

        # /vector-index/rebuild works with HNSW and keeps backend metadata.
        status, rebuilt = _request(
            info.api_url + "/api/v1/vector-index/rebuild",
            method="POST",
            token=settings_writer,
            payload={},
        )
        assert status == 200
        assert rebuilt["enabled"] is True
        assert rebuilt["path"] == str(hnsw_dir)
        assert rebuilt["backend"] == "hnsw"
        assert rebuilt["entries"] == 4
        assert rebuilt["rebuilt"] is True
        assert runtime.vector_index_metadata["backend"] == "hnsw"
        assert _int_value(runtime.vector_index_metadata["entries"]) == 4
        status, caps_after_rebuild = _request(
            info.api_url + "/api/v1/capabilities",
            token=reader,
        )
        assert status == 200
        assert caps_after_rebuild["vector_index"]["backend"] == "hnsw"
        assert caps_after_rebuild["vector_index"]["path"] == str(hnsw_dir)

        # Live /embed update works through HNSW backend and preserves backend metadata.
        template = await _template_entity(runtime)
        storage: Any = runtime.archive_storage
        assert storage is not None
        facets: dict[str, tuple[Any, ...]] = {}
        for axis, values in template.facets.items():
            if "cwd" in axis:
                facets[axis] = (TextValue(value="/hnsw/new-doc"),)
            else:
                facets[axis] = values
        facets["hellen.session.session_title"] = (TextValue(value="new hnsw doc"),)
        errors = await storage.upsert(
            Entity(
                id=EntityId("new-doc"),
                kind=template.kind,
                provenance=template.provenance,
                capabilities=template.capabilities,
                facets=facets,
                archive_id="legacy",
            )
        )
        assert not errors, errors
        status, embedded = _request(
            info.api_url + "/api/v1/archives/legacy/entities/new-doc/embed",
            method="POST",
            token=writer,
            payload={"text": "new hnsw embedding text"},
        )
        assert status == 200
        assert embedded["indexed"] is True
        assert embedded["warning"] is None
        assert runtime.vector_index_metadata["backend"] == "hnsw"
        assert _int_value(runtime.vector_index_metadata["entries"]) == 5
    finally:
        runtime.stop()

    # Reopen HNSW directory backend.
    reopened = Runtime(
        data_dir,
        hnsw_index_path=hnsw_dir,
        client_tokens=client_tokens,
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_info.vector_index["backend"] == "hnsw"
        assert reopened_info.vector_index["path"] == str(hnsw_dir)
        assert _int_value(reopened_info.vector_index["entries"]) >= 5
        status, reopened_similar = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"vector": [1.0, 0.0], "model": "clip@1"},
        )
        assert status == 200
        assert [hit["id"] for hit in reopened_similar["hits"]] == [
            "sim-a",
            "sim-b",
            "sim-c",
        ]
    finally:
        reopened.stop()


@pytest.mark.skipif(not HnswVectorIndex.is_available(), reason="hnswlib not installed")
async def test_real_hnswlib_runtime_startup_smoke(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path / "data", hnsw_index_path=tmp_path / "hnsw")
    info = await runtime.start()
    try:
        assert info.vector_index["enabled"] is True
        assert info.vector_index["backend"] == "hnsw"
        assert info.vector_index["entries"] == 0
    finally:
        runtime.stop()
