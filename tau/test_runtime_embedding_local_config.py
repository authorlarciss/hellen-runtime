"""tau: local sentence-transformers embedding provider runtime config."""

from __future__ import annotations

import contextlib
import json
import math
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    ClientToken,
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HELLEN_ARCHIVE_ID",
        "HELLEN_VECTOR_INDEX_PATH",
        "HELLEN_TEXT_INDEX_PATH",
        "HELLEN_EMBEDDING_URL",
        "HELLEN_EMBEDDING_MODEL",
        "HELLEN_EMBEDDING_MODEL_KEY",
        "HELLEN_EMBEDDING_PROVIDER_ID",
        "HELLEN_EMBEDDING_API_KEY",
        "HELLEN_EMBEDDING_DIMENSION",
        "HELLEN_EMBEDDING_TIMEOUT",
        "HELLEN_EMBEDDING_NORMALIZED",
        "HELLEN_EMBEDDING_BATCH",
        "HELLEN_EMBEDDING_LOCAL_MODEL",
        "HELLEN_EMBEDDING_LOCAL_MODEL_KEY",
        "HELLEN_EMBEDDING_LOCAL_DIMENSION",
        "HELLEN_EMBEDDING_LOCAL_NORMALIZED",
        "HELLEN_EMBEDDING_LOCAL_DEVICE",
        "HELLEN_EMBEDDING_LOCAL_BATCH",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
        monkeypatch.delenv(name, raising=False)


class FakeLocalModel:
    def __init__(self, dimension: int = 2) -> None:
        self.dimension = dimension
        self.encode_calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        self.encode_calls.append(
            {
                "texts": list(texts),
                "normalize_embeddings": normalize_embeddings,
                "batch_size": batch_size,
            }
        )
        vectors: list[list[float]] = []
        for text in texts:
            if self.dimension == 2:
                raw = [0.0, 1.0] if "other" in text else [1.0, 0.0]
            else:
                raw = [1.0 if index == 0 else 0.0 for index in range(self.dimension)]
            if normalize_embeddings:
                norm = math.sqrt(sum(value * value for value in raw))
                raw = [value / norm for value in raw]
            vectors.append(raw)
        return vectors


class _FakeEmbeddingServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                requests.append(
                    {
                        "path": self.path,
                        "headers": {key.lower(): value for key, value in self.headers.items()},
                        "body": body,
                    }
                )
                texts = body.get("input", [])
                payload = json.dumps(
                    {
                        "data": [
                            {
                                "object": "embedding",
                                "index": index,
                                "embedding": [1.0, 0.0],
                            }
                            for index, _ in enumerate(texts)
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode("utf-8")
        return f"http://{host}:{port}/v1/embeddings"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def __enter__(self) -> _FakeEmbeddingServer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@contextlib.contextmanager
def _fake_embedding_server() -> Iterator[_FakeEmbeddingServer]:
    with _FakeEmbeddingServer() as server:
        yield server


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


async def _seed_entity(runtime: Runtime, entity_id: str, title: str) -> None:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "hellen.session.session_pinned":
            continue
        if axis == "hellen.session.session_title":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/local-embed/{entity_id}"),)
        else:
            facets[axis] = values
    facets["hellen.session.session_title"] = (TextValue(value=title),)
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        archive_id="legacy",
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors


def _int_value(value: object) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


async def test_local_embedding_config_env_explicit_precedence_metadata_and_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    loader_calls: list[dict[str, Any]] = []

    def loader(*args: Any, **kwargs: Any) -> FakeLocalModel:
        loader_calls.append({"args": args, "kwargs": kwargs})
        return FakeLocalModel(dimension=2)

    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_MODEL", "fake/local")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_MODEL_KEY", "local@fake-local")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_DIMENSION", "2")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_NORMALIZED", "false")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_DEVICE", "cuda")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_BATCH", "4")
    env_runtime = Runtime(
        tmp_path / "env",
        client_tokens={},
        embedding_local_loader=loader,
    )
    env_info = await env_runtime.start()
    try:
        assert loader_calls == []
        metadata = env_info.embedding
        assert metadata["enabled"] is True
        assert metadata["provider_id"] is None  # HTTP flattened view disabled
        local = metadata["local"]
        assert isinstance(local, dict)
        assert local == {
            "enabled": True,
            "model_name": "fake/local",
            "model_id": "fake/local",
            "model_key": "local@fake-local",
            "provider_id": "local",
            "dimension": 2,
            "dtype": "float32",
            "normalized": False,
            "device": "cuda",
            "batch": 4,
        }
        assert metadata["providers"] == ["hellen.hash", "local"]
        assert "embedding" in env_info.capabilities
        assert "embedding.local" in env_info.capabilities
        assert "embedding.http" not in env_info.capabilities
        model_keys = metadata["model_keys"]
        assert isinstance(model_keys, list)
        assert "hellen.hash@1" in model_keys
        assert "local@fake-local" in model_keys
        details = metadata["provider_details"]
        assert isinstance(details, list)
        local_details = next(
            item for item in details if isinstance(item, dict) and item["provider_id"] == "local"
        )
        assert local_details["model_key"] == "local@fake-local"
        assert local_details["dimension"] == 2
        assert local_details["kind"] == "local"
        status, caps = _request(
            env_info.api_url + "/api/v1/capabilities",
            token=env_info.token,
        )
        assert status == 200
        assert caps["embedding"] == metadata
        assert caps["config"]["embedding"] == metadata
        ready_text = ready_payload(env_info)["embedding"]
        assert isinstance(ready_text, dict)
        assert ready_text["local"]["model_name"] == "fake/local"
        assert loader_calls == []

        explicit_runtime = Runtime(
            tmp_path / "explicit",
            client_tokens={},
            embedding_local_model="explicit/model",
            embedding_local_model_key="local@explicit",
            embedding_local_dimension=3,
            embedding_local_normalized=True,
            embedding_local_device=None,
            embedding_local_batch=7,
            embedding_local_loader=loader,
        )
        explicit_info = await explicit_runtime.start()
        try:
            explicit_local = explicit_info.embedding["local"]
            assert isinstance(explicit_local, dict)
            assert explicit_local["model_name"] == "explicit/model"
            assert explicit_local["model_key"] == "local@explicit"
            assert explicit_local["dimension"] == 3
            assert explicit_local["normalized"] is True
            assert explicit_local["device"] is None
            assert explicit_local["batch"] == 7
            explicit_keys = explicit_info.embedding["model_keys"]
            assert isinstance(explicit_keys, list)
            assert "local@explicit" in explicit_keys
            assert "local@fake-local" not in explicit_keys
            assert loader_calls == []
        finally:
            explicit_runtime.stop()

        disabled_runtime = Runtime(
            tmp_path / "disabled",
            client_tokens={},
            embedding_local_model=None,
            embedding_local_loader=loader,
        )
        disabled_info = await disabled_runtime.start()
        try:
            assert disabled_info.embedding["enabled"] is False
            local_disabled = disabled_info.embedding["local"]
            assert isinstance(local_disabled, dict)
            assert local_disabled["enabled"] is False
            assert disabled_info.embedding["providers"] == ["hellen.hash"]
            assert disabled_info.embedding["model_keys"] == ["hellen.hash@1"]
            assert "embedding" not in disabled_info.capabilities
            assert "embedding.local" not in disabled_info.capabilities
        finally:
            disabled_runtime.stop()
    finally:
        env_runtime.stop()

    for env_name in (
        "HELLEN_EMBEDDING_LOCAL_MODEL",
        "HELLEN_EMBEDDING_LOCAL_MODEL_KEY",
        "HELLEN_EMBEDDING_LOCAL_DIMENSION",
        "HELLEN_EMBEDDING_LOCAL_NORMALIZED",
        "HELLEN_EMBEDDING_LOCAL_DEVICE",
        "HELLEN_EMBEDDING_LOCAL_BATCH",
    ):
        monkeypatch.delenv(env_name, raising=False)
    invalid_cases: tuple[dict[str, Any], ...] = (
        {"embedding_local_model": ""},
        {"embedding_local_model": "bad model"},
        {"embedding_local_model": "m", "embedding_local_model_key": ""},
        {"embedding_local_model": "m", "embedding_local_model_key": "bad key"},
        {"embedding_local_model": "m", "embedding_local_dimension": 0},
        {"embedding_local_model": "m", "embedding_local_dimension": -1},
        {"embedding_local_model": "m", "embedding_local_dimension": True},
        {"embedding_local_model": "m", "embedding_local_dimension": 1.5},
        {"embedding_local_model": "m", "embedding_local_dimension": "x"},
        {"embedding_local_model": "m", "embedding_local_normalized": "maybe"},
        {"embedding_local_model": "m", "embedding_local_device": "bad device"},
        {"embedding_local_model": "m", "embedding_local_device": ""},
        {"embedding_local_model": "m", "embedding_local_batch": 0},
        {"embedding_local_model": "m", "embedding_local_batch": "x"},
        {"embedding_local_model": "m", "embedding_local_loader": "not-callable"},
    )
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            Runtime(tmp_path / "invalid", **kwargs)

    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_MODEL", "m")
    monkeypatch.setenv("HELLEN_EMBEDDING_LOCAL_DIMENSION", "0")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "env-invalid", embedding_local_loader=loader)


async def test_local_embedding_provider_embed_similar_both_providers_reopen_and_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "reader"
    writer = "writer"
    client_tokens = {
        reader: ClientToken("r", "user:r", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("w", "user:w", frozenset({SCOPE_ARCHIVE_WRITE})),
    }
    data_dir = tmp_path / "data"
    vector_path = tmp_path / "indices" / "vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(seed_runtime, "doc-a", "local provider embedding text")
        await _seed_entity(seed_runtime, "doc-b", "other local text")
    finally:
        seed_runtime.stop()

    loader_calls: list[dict[str, Any]] = []
    model = FakeLocalModel(dimension=2)

    def loader(*args: Any, **kwargs: Any) -> FakeLocalModel:
        loader_calls.append({"args": args, "kwargs": kwargs})
        return model

    with _fake_embedding_server() as server:
        http_secret = "local-http-secret"
        runtime = Runtime(
            data_dir,
            vector_index_path=vector_path,
            client_tokens=client_tokens,
            embedding_url=server.url,
            embedding_model="embed-model",
            embedding_model_key="http@embed-model",
            embedding_api_key=http_secret,
            embedding_dimension=2,
            embedding_local_model="fake/local-embed",
            embedding_local_model_key="local@fake-local-embed",
            embedding_local_dimension=2,
            embedding_local_normalized=True,
            embedding_local_device="cpu",
            embedding_local_batch=3,
            embedding_local_loader=loader,
        )
        info = await runtime.start()
        try:
            assert loader_calls == []
            metadata = info.embedding
            assert metadata["enabled"] is True
            assert metadata["providers"] == ["hellen.hash", "http", "local"]
            assert "embedding" in info.capabilities
            assert "embedding.http" in info.capabilities
            assert "embedding.local" in info.capabilities
            assert http_secret not in json.dumps(metadata)
            assert http_secret not in json.dumps(ready_payload(info))
            local = metadata["local"]
            assert isinstance(local, dict)
            assert local["model_name"] == "fake/local-embed"
            assert local["model_key"] == "local@fake-local-embed"
            assert local["dimension"] == 2
            assert local["device"] == "cpu"
            assert local["batch"] == 3
            base = info.api_url
            status, embedded_a = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "local@fake-local-embed"},
            )
            assert status == 200
            assert embedded_a["provider_id"] == "local"
            assert embedded_a["model_key"] == "local@fake-local-embed"
            assert embedded_a["dimension"] == 2
            assert embedded_a["media_type"] == "application/vnd.hellen.axis.embedding+float32"
            assert embedded_a["size"] == 8
            assert embedded_a["indexed"] is True
            assert embedded_a["warning"] is None
            assert len(loader_calls) == 1
            assert len(model.encode_calls) == 1
            assert model.encode_calls[-1]["texts"] == ["local provider embedding text"]
            assert model.encode_calls[-1]["batch_size"] == 3
            assert model.encode_calls[-1]["normalize_embeddings"] is True
            status, embedded_b = _request(
                base + "/api/v1/archives/legacy/entities/doc-b/embed",
                method="POST",
                token=writer,
                payload={"model_key": "local@fake-local-embed"},
            )
            assert status == 200
            assert len(loader_calls) == 1
            assert len(model.encode_calls) == 2
            assert model.encode_calls[-1]["texts"] == ["other local text"]
            assert server.requests == []
            assert _int_value(runtime.vector_index_metadata["entries"]) == 2
            status, similar = _request(
                base + "/api/v1/archives/legacy/similar",
                method="POST",
                token=reader,
                payload={"entity_id": "doc-a", "k": 10},
            )
            assert status == 200
            assert [hit["id"] for hit in similar["hits"]] == ["doc-b"]
            assert similar["model"] == "local@fake-local-embed"

            # HTTP provider remains independent from local provider.
            status, http_embedded = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "http@embed-model"},
            )
            assert status == 200
            assert http_embedded["provider_id"] == "http"
            assert len(server.requests) == 1
            assert server.requests[0]["headers"]["authorization"] == f"Bearer {http_secret}"

            # Default hash provider remains registered and functional.
            server_calls_before_hash = len(server.requests)
            status, hash_embedded = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "hellen.hash@1", "text": "hash still works"},
            )
            assert status == 200
            assert hash_embedded["provider_id"] == "hellen.hash"
            assert len(server.requests) == server_calls_before_hash

            # Restore doc-a local embedding so reopen similarity has both docs local.
            status, restored = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "local@fake-local-embed"},
            )
            assert status == 200
            assert restored["provider_id"] == "local"
        finally:
            runtime.stop()

        reopened_loader_calls: list[dict[str, Any]] = []
        reopened_model = FakeLocalModel(dimension=2)

        def reopened_loader(*args: Any, **kwargs: Any) -> FakeLocalModel:
            reopened_loader_calls.append({"args": args, "kwargs": kwargs})
            return reopened_model

        reopened = Runtime(
            data_dir,
            vector_index_path=vector_path,
            client_tokens=client_tokens,
            embedding_url=server.url,
            embedding_model="embed-model",
            embedding_model_key="http@embed-model",
            embedding_api_key=http_secret,
            embedding_dimension=2,
            embedding_local_model="fake/local-embed",
            embedding_local_model_key="local@fake-local-embed",
            embedding_local_dimension=2,
            embedding_local_normalized=True,
            embedding_local_device="cpu",
            embedding_local_batch=3,
            embedding_local_loader=reopened_loader,
        )
        reopened_info = await reopened.start()
        try:
            assert reopened_loader_calls == []
            assert reopened_info.embedding["providers"] == ["hellen.hash", "http", "local"]
            status, reopened_similar = _request(
                reopened_info.api_url + "/api/v1/archives/legacy/similar",
                method="POST",
                token=reader,
                payload={"entity_id": "doc-a", "k": 10},
            )
            assert status == 200
            assert [hit["id"] for hit in reopened_similar["hits"]] == ["doc-b"]
            assert reopened_similar["model"] == "local@fake-local-embed"
            assert reopened_loader_calls == []
            status, reopened_embed = _request(
                reopened_info.api_url + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "local@fake-local-embed"},
            )
            assert status == 200
            assert reopened_embed["provider_id"] == "local"
            assert len(reopened_loader_calls) == 1
            assert reopened_embed["indexed"] is True
            assert http_secret not in json.dumps(reopened_embed)
        finally:
            reopened.stop()

    # Dimension omitted stays lazy until first embed (placeholder registration).
    lazy_calls: list[Any] = []

    def lazy_loader(*args: Any, **kwargs: Any) -> FakeLocalModel:
        lazy_calls.append((args, kwargs))
        return FakeLocalModel(dimension=3)

    lazy_runtime = Runtime(
        data_dir,
        client_tokens=client_tokens,
        embedding_local_model="lazy/model",
        embedding_local_model_key="local@lazy",
        embedding_local_loader=lazy_loader,
    )
    lazy_info = await lazy_runtime.start()
    try:
        assert lazy_calls == []
        local_lazy = lazy_info.embedding["local"]
        assert isinstance(local_lazy, dict)
        assert local_lazy["enabled"] is True
        assert local_lazy["dimension"] is None
        assert lazy_runtime.embedding_registry.get("local@lazy") is not None
        assert lazy_calls == []
        status, lazy_embed = _request(
            lazy_info.api_url + "/api/v1/archives/legacy/entities/doc-a/embed",
            method="POST",
            token=writer,
            payload={"model_key": "local@lazy"},
        )
        assert status == 200
        assert lazy_embed["provider_id"] == "local"
        assert lazy_embed["dimension"] == 3
        assert lazy_embed["model_key"] == "local@lazy"
        assert len(lazy_calls) == 1
    finally:
        lazy_runtime.stop()
