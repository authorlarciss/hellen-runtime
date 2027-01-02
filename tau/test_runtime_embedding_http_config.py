"""tau: HTTP embedding provider runtime config, metadata, and /embed integration."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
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

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def _int_value(value: object) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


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
        "HELLEN_MODEL_API_KEY",
        "HELLEN_MODEL_URL",
        "HELLEN_MODEL_MODEL",
        "HELLEN_TOOL_AUDIT_LOG",
        "HELLEN_SHELL_MODE",
        "HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS",
        "HELLEN_SHELL_RLIMITS",
    ):
        monkeypatch.delenv(name, raising=False)


class _FakeEmbeddingServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    body = None
                headers = {key.lower(): value for key, value in self.headers.items()}
                requests.append({"path": self.path, "headers": headers, "body": body})
                texts = body.get("input", []) if isinstance(body, dict) else []
                vectors = []
                for text in texts:
                    if "other" in str(text):
                        vectors.append([0.0, 1.0])
                    else:
                        vectors.append([1.0, 0.0])
                payload = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "object": "embedding",
                                "index": index,
                                "embedding": vector,
                            }
                            for index, vector in enumerate(vectors)
                        ],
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
            facets[axis] = (TextValue(value=f"/embed-http/{entity_id}"),)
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


def _assert_no_secret(surface: str, *secrets: str) -> None:
    for secret in secrets:
        assert secret not in surface
        assert '"api_key":' not in surface


async def test_embedding_http_config_env_explicit_precedence_metadata_and_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    with _fake_embedding_server() as server:
        env_secret = "env-embedding-secret"
        monkeypatch.setenv("HELLEN_EMBEDDING_URL", server.url)
        monkeypatch.setenv("HELLEN_EMBEDDING_MODEL", "env-embed")
        monkeypatch.setenv("HELLEN_EMBEDDING_MODEL_KEY", "env.http@1")
        monkeypatch.setenv("HELLEN_EMBEDDING_PROVIDER_ID", "env.http")
        monkeypatch.setenv("HELLEN_EMBEDDING_API_KEY", env_secret)
        monkeypatch.setenv("HELLEN_EMBEDDING_DIMENSION", "2")
        monkeypatch.setenv("HELLEN_EMBEDDING_TIMEOUT", "1.5")
        monkeypatch.setenv("HELLEN_EMBEDDING_NORMALIZED", "true")
        monkeypatch.setenv("HELLEN_EMBEDDING_BATCH", "4")
        env_runtime = Runtime(tmp_path / "env", client_tokens={})
        env_info = await env_runtime.start()
        try:
            metadata = env_info.embedding
            assert metadata["enabled"] is True
            assert metadata["url"] == server.url
            assert metadata["model"] == "env-embed"
            assert metadata["model_key"] == "env.http@1"
            assert metadata["provider_id"] == "env.http"
            assert metadata["dimension"] == 2
            assert metadata["dtype"] == "float32"
            assert metadata["normalized"] is True
            assert metadata["timeout"] == 1.5
            assert metadata["batch"] == 4
            assert metadata["api_key_set"] is True
            model_keys = metadata["model_keys"]
            assert isinstance(model_keys, list)
            assert "hellen.hash@1" in model_keys
            assert "env.http@1" in model_keys
            assert "embedding" in env_info.capabilities
            assert "embedding.http" in env_info.capabilities
            surfaces = (
                json.dumps(env_info.embedding),
                json.dumps(ready_payload(env_info)),
                json.dumps(env_info.capabilities),
                repr(env_runtime.embedding_config),
                str(env_runtime.embedding_config),
                json.dumps(env_runtime.embedding_metadata),
            )
            for surface in surfaces:
                _assert_no_secret(surface, env_secret)
            status, caps = _request(
                env_info.api_url + "/api/v1/capabilities",
                token=env_info.token,
            )
            assert status == 200
            assert caps["embedding"] == metadata
            assert caps["config"]["embedding"] == metadata
            _assert_no_secret(json.dumps(caps), env_secret)
            assert server.requests == []

            explicit_secret = "explicit-embedding-secret"
            explicit_runtime = Runtime(
                tmp_path / "explicit",
                client_tokens={},
                embedding_url=server.url,
                embedding_model="explicit-embed",
                embedding_model_key="custom.http@2",
                embedding_provider_id="custom.http",
                embedding_api_key=explicit_secret,
                embedding_dimension=2,
                embedding_timeout=3.5,
                embedding_normalized=False,
                embedding_batch=5,
            )
            explicit_info = await explicit_runtime.start()
            try:
                explicit_meta = explicit_info.embedding
                assert explicit_meta["enabled"] is True
                assert explicit_meta["url"] == server.url
                assert explicit_meta["model"] == "explicit-embed"
                assert explicit_meta["model_key"] == "custom.http@2"
                assert explicit_meta["provider_id"] == "custom.http"
                assert explicit_meta["dimension"] == 2
                assert explicit_meta["normalized"] is False
                assert explicit_meta["timeout"] == 3.5
                assert explicit_meta["batch"] == 5
                assert explicit_meta["api_key_set"] is True
                explicit_keys = explicit_meta["model_keys"]
                assert isinstance(explicit_keys, list)
                assert "hellen.hash@1" in explicit_keys
                assert "custom.http@2" in explicit_keys
                assert "env.http@1" not in explicit_keys
                for surface in (
                    json.dumps(explicit_info.embedding),
                    json.dumps(ready_payload(explicit_info)),
                    json.dumps(explicit_info.capabilities),
                    repr(explicit_runtime.embedding_config),
                    str(explicit_runtime.embedding_config),
                ):
                    _assert_no_secret(surface, env_secret, explicit_secret)
            finally:
                explicit_runtime.stop()

            # Explicit None URL overrides env and disables HTTP provider.
            disabled_runtime = Runtime(
                tmp_path / "disabled",
                client_tokens={},
                embedding_url=None,
            )
            disabled_info = await disabled_runtime.start()
            try:
                assert disabled_info.embedding["enabled"] is False
                assert disabled_info.embedding["url"] is None
                assert disabled_info.embedding["model_key"] is None
                assert disabled_info.embedding["provider_id"] is None
                assert disabled_info.embedding["api_key_set"] is False
                assert disabled_info.embedding["model_keys"] == ["hellen.hash@1"]
                assert "embedding" not in disabled_info.capabilities
                assert "embedding.http" not in disabled_info.capabilities
                assert env_secret not in json.dumps(disabled_info.embedding)
            finally:
                disabled_runtime.stop()
        finally:
            env_runtime.stop()

    # Invalid configs fail fast at Runtime construction (clear env first so
    # each case exercises only its explicit args).
    for env_name in (
        "HELLEN_EMBEDDING_URL",
        "HELLEN_EMBEDDING_MODEL",
        "HELLEN_EMBEDDING_MODEL_KEY",
        "HELLEN_EMBEDDING_PROVIDER_ID",
        "HELLEN_EMBEDDING_API_KEY",
        "HELLEN_EMBEDDING_DIMENSION",
        "HELLEN_EMBEDDING_TIMEOUT",
        "HELLEN_EMBEDDING_NORMALIZED",
        "HELLEN_EMBEDDING_BATCH",
    ):
        monkeypatch.delenv(env_name, raising=False)
    invalid_cases: tuple[dict[str, Any], ...] = (
        {"embedding_url": "", "embedding_model": "m"},
        {"embedding_url": "ftp://127.0.0.1/embeddings", "embedding_model": "m"},
        {
            "embedding_url": "http://user:pass@127.0.0.1/embeddings",
            "embedding_model": "m",
        },
        {"embedding_url": "http://127.0.0.1/embeddings"},
        {"embedding_url": "http://127.0.0.1/embeddings", "embedding_model": "bad model"},
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_provider_id": "bad id",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_provider_id": "",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_model_key": "bad key",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_model_key": "",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_dimension": 0,
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_dimension": "x",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_timeout": 0,
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_timeout": "x",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_normalized": "maybe",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_batch": 0,
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_batch": "x",
        },
        {
            "embedding_url": "http://127.0.0.1/embeddings",
            "embedding_model": "m",
            "embedding_api_key": "bad key",
        },
    )
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            Runtime(tmp_path / "invalid", **kwargs)

    # Invalid env values also fail fast.
    monkeypatch.setenv("HELLEN_EMBEDDING_URL", "http://127.0.0.1/embeddings")
    monkeypatch.setenv("HELLEN_EMBEDDING_MODEL", "m")
    monkeypatch.setenv("HELLEN_EMBEDDING_DIMENSION", "0")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "env-invalid")


async def test_embed_via_http_provider_model_key_hash_default_reopen_and_live_index(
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
        await _seed_entity(seed_runtime, "doc-a", "http provider embedding text")
        await _seed_entity(seed_runtime, "doc-b", "other embedding text")
    finally:
        seed_runtime.stop()

    with _fake_embedding_server() as server:
        secret = "http-embedding-secret"
        runtime = Runtime(
            data_dir,
            vector_index_path=vector_path,
            client_tokens=client_tokens,
            embedding_url=server.url,
            embedding_model="embed-model",
            embedding_model_key="http@embed-model",
            embedding_api_key=secret,
            embedding_dimension=2,
            embedding_timeout=2.0,
            embedding_normalized=True,
            embedding_batch=2,
        )
        info = await runtime.start()
        try:
            assert info.embedding["enabled"] is True
            assert info.embedding["model_key"] == "http@embed-model"
            assert info.embedding["api_key_set"] is True
            base = info.api_url
            status, embedded = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "http@embed-model"},
            )
            assert status == 200
            assert embedded["provider_id"] == "http"
            assert embedded["model_id"] == "embed-model"
            assert embedded["model_key"] == "http@embed-model"
            assert embedded["dimension"] == 2
            assert embedded["media_type"] == "application/vnd.hellen.axis.embedding+float32"
            assert embedded["size"] == 8
            assert embedded["indexed"] is True
            assert embedded["warning"] is None
            assert secret not in json.dumps(embedded)
            assert len(server.requests) == 1
            request = server.requests[0]
            assert request["path"] == "/v1/embeddings"
            assert request["headers"]["authorization"] == f"Bearer {secret}"
            assert request["body"] == {
                "model": "embed-model",
                "input": ["http provider embedding text"],
            }
            storage: Any = runtime.archive_storage
            assert storage is not None
            stored = await storage.get(EntityId("doc-a"), archive_id="legacy")
            assert stored is not None
            ref = stored.artifacts["embedding"]
            assert ref.content_hash == embedded["content_hash"]
            assert ref.derived_by is not None
            assert ref.derived_by.plugin == "http"
            assert ref.derived_by.version == "embed-model"
            assert _int_value(runtime.vector_index_metadata["entries"]) == 1

            status, embedded_b = _request(
                base + "/api/v1/archives/legacy/entities/doc-b/embed",
                method="POST",
                token=writer,
                payload={"model_key": "http@embed-model"},
            )
            assert status == 200
            assert embedded_b["indexed"] is True
            assert len(server.requests) == 2
            assert _int_value(runtime.vector_index_metadata["entries"]) == 2
            status, similar = _request(
                base + "/api/v1/archives/legacy/similar",
                method="POST",
                token=reader,
                payload={"entity_id": "doc-a", "k": 10},
            )
            assert status == 200
            assert [hit["id"] for hit in similar["hits"]] == ["doc-b"]

            # Hash provider remains registered as default alongside HTTP provider.
            calls_before_hash = len(server.requests)
            status, hash_embedded = _request(
                base + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={"model_key": "hellen.hash@1", "text": "hash fallback text"},
            )
            assert status == 200
            assert hash_embedded["provider_id"] == "hellen.hash"
            assert hash_embedded["model_key"] == "hellen.hash@1"
            assert hash_embedded["dimension"] == 64
            assert len(server.requests) == calls_before_hash
            # Unknown model key is explicit mismatch.
            status, mismatch = _request(
                base + "/api/v1/archives/legacy/entities/doc-b/embed",
                method="POST",
                token=writer,
                payload={"model_key": "missing.embed@1"},
            )
            assert status == 409
            assert mismatch["code"] == "model_mismatch"
            assert len(server.requests) == calls_before_hash

            # HTTP provider metadata/capabilities never leak api_key.
            status, caps = _request(base + "/api/v1/capabilities", token=reader)
            assert status == 200
            assert caps["embedding"]["enabled"] is True
            assert caps["embedding"]["model_key"] == "http@embed-model"
            assert caps["embedding"]["api_key_set"] is True
            assert "hellen.hash@1" in caps["embedding"]["model_keys"]
            assert "http@embed-model" in caps["embedding"]["model_keys"]
            for surface in (
                json.dumps(caps),
                json.dumps(ready_payload(info)),
                repr(runtime.embedding_config),
                str(runtime.embedding_config),
            ):
                _assert_no_secret(surface, secret)
        finally:
            runtime.stop()

        # Reopen with same explicit HTTP embedding config still works.
        reopened = Runtime(
            data_dir,
            vector_index_path=vector_path,
            client_tokens=client_tokens,
            embedding_url=server.url,
            embedding_model="embed-model",
            embedding_model_key="http@embed-model",
            embedding_api_key=secret,
            embedding_dimension=2,
            embedding_timeout=2.0,
            embedding_normalized=True,
            embedding_batch=2,
        )
        reopened_info = await reopened.start()
        try:
            assert reopened_info.embedding["enabled"] is True
            calls_before = len(server.requests)
            status, reopened_embed = _request(
                reopened_info.api_url + "/api/v1/archives/legacy/entities/doc-a/embed",
                method="POST",
                token=writer,
                payload={
                    "model_key": "http@embed-model",
                    "text": "reopen http embedding text",
                },
            )
            assert status == 200
            assert reopened_embed["provider_id"] == "http"
            assert reopened_embed["model_key"] == "http@embed-model"
            assert reopened_embed["dimension"] == 2
            assert len(server.requests) == calls_before + 1
            assert server.requests[-1]["headers"]["authorization"] == f"Bearer {secret}"
            assert secret not in json.dumps(reopened_embed)
        finally:
            reopened.stop()
