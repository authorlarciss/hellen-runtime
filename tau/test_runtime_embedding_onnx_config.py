"""tau: optional ONNX runtime embedding provider config and lazy fake loaders."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_harness.psi.contracts.alpha import OnnxEmbeddingConfig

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
        "HELLEN_HNSW_INDEX_PATH",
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
        "HELLEN_EMBEDDING_ONNX_MODEL_PATH",
        "HELLEN_EMBEDDING_ONNX_MODEL_ID",
        "HELLEN_EMBEDDING_ONNX_MODEL_KEY",
        "HELLEN_EMBEDDING_ONNX_DIMENSION",
        "HELLEN_EMBEDDING_ONNX_NORMALIZED",
        "HELLEN_EMBEDDING_ONNX_MAX_TOKENS",
        "HELLEN_EMBEDDING_ONNX_BATCH",
        "HELLEN_EMBEDDING_ONNX_INPUT_NAMES",
        "HELLEN_EMBEDDING_ONNX_OUTPUT_NAME",
        "HELLEN_EMBEDDING_ONNX_POOLING",
        "HELLEN_EMBEDDING_ONNX_TOKENIZER_PATH",
        "HELLEN_MODEL_API_KEY",
        "HELLEN_TOOL_AUDIT_LOG",
    ):
        monkeypatch.delenv(name, raising=False)


class FakeEncoding:
    def __init__(
        self,
        ids: list[int],
        attention_mask: list[int] | None = None,
        type_ids: list[int] | None = None,
    ) -> None:
        self.ids = ids
        self.attention_mask = attention_mask if attention_mask is not None else [1] * len(ids)
        self.type_ids = type_ids


class WordTokenizer:
    pad_token_id = 0

    def __init__(self) -> None:
        self.mapping = {
            "hello": 1,
            "world": 2,
            "onnx": 3,
            "a": 1,
            "b": 2,
        }
        self.calls: list[list[str]] = []

    def encode_batch(self, texts: list[str]) -> list[FakeEncoding]:
        self.calls.append(list(texts))
        encodings: list[FakeEncoding] = []
        for text in texts:
            ids = [self.mapping.get(token, 1) for token in text.split() if token]
            encodings.append(FakeEncoding(ids))
        return encodings


class TableSession:
    def __init__(
        self,
        input_names: dict[str, str] | None = None,
        *,
        output_name: str = "last_hidden_state",
        dimension: int | None = 2,
    ) -> None:
        self.input_names = input_names or {
            "input_ids": "input_ids",
            "attention_mask": "attention_mask",
        }
        self.table = {
            0: [0.0, 0.0],
            1: [3.0, 0.0],
            2: [0.0, 4.0],
            3: [1.0, 1.0],
        }
        self.output_name = output_name
        self.dimension = dimension
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: list[str], input_feed: dict[str, Any]) -> Any:
        self.calls.append(
            {
                "output_names": list(output_names),
                "feed": {key: [list(row) for row in value] for key, value in input_feed.items()},
            }
        )
        ids = input_feed[self.input_names["input_ids"]]
        output = []
        for row in ids:
            output.append(
                [list(self.table.get(int(token_id), [float(token_id), 1.0])) for token_id in row]
            )
        return [output]


class FakeLocalModel:
    def __init__(self, dimension: int = 2) -> None:
        self.dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        del normalize_embeddings, batch_size
        vectors: list[list[float]] = []
        for text in texts:
            vector = [1.0, 0.0] if "hello" in text else [0.0, 1.0]
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector])
        return vectors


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
            facets[axis] = (TextValue(value=f"/onnx-embed/{entity_id}"),)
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


def _loaders() -> tuple[
    Any,
    Any,
    list[OnnxEmbeddingConfig],
    list[OnnxEmbeddingConfig],
    TableSession,
    WordTokenizer,
]:
    session_calls: list[OnnxEmbeddingConfig] = []
    tokenizer_calls: list[OnnxEmbeddingConfig] = []
    session = TableSession(dimension=2)
    tokenizer = WordTokenizer()

    def session_loader(config: OnnxEmbeddingConfig) -> TableSession:
        session_calls.append(config)
        return session

    def tokenizer_loader(config: OnnxEmbeddingConfig) -> WordTokenizer:
        tokenizer_calls.append(config)
        return tokenizer

    return (
        session_loader,
        tokenizer_loader,
        session_calls,
        tokenizer_calls,
        session,
        tokenizer,
    )


async def test_onnx_embedding_config_env_explicit_metadata_capabilities_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    (
        session_loader,
        tokenizer_loader,
        session_calls,
        tokenizer_calls,
        _session,
        _tokenizer,
    ) = _loaders()
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_MODEL_PATH", "/models/fake.onnx")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_MODEL_ID", "fake-onnx")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_MODEL_KEY", "onnx@fake-onnx")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_DIMENSION", "2")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_NORMALIZED", "false")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_MAX_TOKENS", "16")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_BATCH", "4")
    monkeypatch.setenv(
        "HELLEN_EMBEDDING_ONNX_INPUT_NAMES",
        '{"input_ids": "ids", "attention_mask": "mask"}',
    )
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_OUTPUT_NAME", "token_embeddings")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_POOLING", "cls")
    monkeypatch.setenv(
        "HELLEN_EMBEDDING_ONNX_TOKENIZER_PATH",
        "/models/tokenizer.json",
    )
    env_runtime = Runtime(
        tmp_path / "env",
        embedding_onnx_session_loader=session_loader,
        embedding_onnx_tokenizer_loader=tokenizer_loader,
    )
    env_info = await env_runtime.start()
    try:
        assert session_calls == []
        assert tokenizer_calls == []
        metadata = env_info.embedding
        assert metadata["enabled"] is True
        assert metadata["providers"] == ["hellen.hash", "onnx"]
        onnx_meta = metadata["onnx"]
        assert isinstance(onnx_meta, dict)
        assert onnx_meta == {
            "enabled": True,
            "model_path": "/models/fake.onnx",
            "model_id": "fake-onnx",
            "model_key": "onnx@fake-onnx",
            "provider_id": "onnx",
            "dimension": 2,
            "dtype": "float32",
            "normalized": False,
            "max_tokens": 16,
            "batch": 4,
            "input_names": {"input_ids": "ids", "attention_mask": "mask"},
            "output_name": "token_embeddings",
            "pooling": "cls",
            "tokenizer_path": "/models/tokenizer.json",
        }
        assert metadata["onnx_model_path"] == "/models/fake.onnx"
        assert metadata["onnx_model_id"] == "fake-onnx"
        assert metadata["onnx_model_key"] == "onnx@fake-onnx"
        assert metadata["onnx_dimension"] == 2
        assert metadata["onnx_normalized"] is False
        assert metadata["onnx_max_tokens"] == 16
        assert metadata["onnx_batch"] == 4
        assert metadata["onnx_input_names"] == {
            "input_ids": "ids",
            "attention_mask": "mask",
        }
        assert metadata["onnx_output_name"] == "token_embeddings"
        assert metadata["onnx_pooling"] == "cls"
        assert metadata["onnx_tokenizer_path"] == "/models/tokenizer.json"
        details = metadata["provider_details"]
        assert isinstance(details, list)
        onnx_details = next(
            item for item in details if isinstance(item, dict) and item["provider_id"] == "onnx"
        )
        assert onnx_details["kind"] == "onnx"
        assert onnx_details["model_key"] == "onnx@fake-onnx"
        assert onnx_details["dimension"] == 2
        assert "embedding" in env_info.capabilities
        assert "embedding.onnx" in env_info.capabilities
        assert "embedding.http" not in env_info.capabilities
        assert "embedding.local" not in env_info.capabilities
        model_keys = metadata["model_keys"]
        assert isinstance(model_keys, list)
        assert "hellen.hash@1" in model_keys
        assert "onnx@fake-onnx" in model_keys
        assert env_runtime.onnx_embedding_config.configured is True
        status, caps = _request(
            env_info.api_url + "/api/v1/capabilities",
            token=env_info.token,
        )
        assert status == 200
        assert caps["embedding"] == metadata
        assert caps["config"]["embedding"] == metadata
        ready = ready_payload(env_info)["embedding"]
        assert isinstance(ready, dict)
        ready_onnx = ready["onnx"]
        assert isinstance(ready_onnx, dict)
        assert ready_onnx["model_key"] == "onnx@fake-onnx"
        assert session_calls == []
        assert tokenizer_calls == []

        # Explicit args override env and accept simple sequence input names.
        explicit_runtime = Runtime(
            tmp_path / "explicit",
            embedding_onnx_model_path="/explicit/model.onnx",
            embedding_onnx_model_id="explicit-id",
            embedding_onnx_model_key="onnx@explicit",
            embedding_onnx_dimension=3,
            embedding_onnx_normalized=True,
            embedding_onnx_max_tokens=32,
            embedding_onnx_batch=2,
            embedding_onnx_input_names=["ids_in", "mask_in", "types_in"],
            embedding_onnx_output_name="out_hidden",
            embedding_onnx_pooling="mean",
            embedding_onnx_tokenizer_path=None,
            embedding_onnx_session_loader=session_loader,
            embedding_onnx_tokenizer_loader=tokenizer_loader,
        )
        explicit_info = await explicit_runtime.start()
        try:
            explicit_onnx = explicit_info.embedding["onnx"]
            assert isinstance(explicit_onnx, dict)
            assert explicit_onnx["model_path"] == "/explicit/model.onnx"
            assert explicit_onnx["model_id"] == "explicit-id"
            assert explicit_onnx["model_key"] == "onnx@explicit"
            assert explicit_onnx["dimension"] == 3
            assert explicit_onnx["normalized"] is True
            assert explicit_onnx["max_tokens"] == 32
            assert explicit_onnx["batch"] == 2
            assert explicit_onnx["input_names"] == {
                "input_ids": "ids_in",
                "attention_mask": "mask_in",
                "token_type_ids": "types_in",
            }
            assert explicit_onnx["output_name"] == "out_hidden"
            assert explicit_onnx["pooling"] == "mean"
            assert explicit_onnx["tokenizer_path"] is None
            explicit_keys = explicit_info.embedding["model_keys"]
            assert isinstance(explicit_keys, list)
            assert "onnx@explicit" in explicit_keys
            assert "onnx@fake-onnx" not in explicit_keys
            assert session_calls == []
            assert tokenizer_calls == []
        finally:
            explicit_runtime.stop()

        # Simple comma-separated names string parses as positional input names.
        names_runtime = Runtime(
            tmp_path / "names",
            embedding_onnx_model_path="/models/names.onnx",
            embedding_onnx_model_id=None,
            embedding_onnx_model_key=None,
            embedding_onnx_dimension=None,
            embedding_onnx_normalized=None,
            embedding_onnx_max_tokens=None,
            embedding_onnx_batch=None,
            embedding_onnx_input_names="input_ids, attention_mask",
            embedding_onnx_output_name=None,
            embedding_onnx_pooling=None,
            embedding_onnx_tokenizer_path=None,
            embedding_onnx_session_loader=session_loader,
            embedding_onnx_tokenizer_loader=tokenizer_loader,
        )
        names_info = await names_runtime.start()
        try:
            names_onnx = names_info.embedding["onnx"]
            assert isinstance(names_onnx, dict)
            assert names_onnx["input_names"] == {
                "input_ids": "input_ids",
                "attention_mask": "attention_mask",
            }
            assert names_onnx["dimension"] is None
            assert names_onnx["pooling"] == "mean"
            assert names_onnx["output_name"] == "last_hidden_state"
            assert names_onnx["model_id"] == "/models/names.onnx"
            assert names_onnx["model_key"] == "onnx@/models/names.onnx"
            assert session_calls == []
            assert tokenizer_calls == []
        finally:
            names_runtime.stop()

        # Explicit None model path disables env ONNX config.
        disabled_runtime = Runtime(
            tmp_path / "disabled",
            embedding_onnx_model_path=None,
            embedding_onnx_session_loader=session_loader,
            embedding_onnx_tokenizer_loader=tokenizer_loader,
        )
        disabled_info = await disabled_runtime.start()
        try:
            assert disabled_info.embedding["enabled"] is False
            disabled_onnx = disabled_info.embedding["onnx"]
            assert isinstance(disabled_onnx, dict)
            assert disabled_onnx["enabled"] is False
            assert disabled_info.embedding["providers"] == ["hellen.hash"]
            assert disabled_info.embedding["model_keys"] == ["hellen.hash@1"]
            assert "embedding" not in disabled_info.capabilities
            assert "embedding.onnx" not in disabled_info.capabilities
        finally:
            disabled_runtime.stop()
    finally:
        env_runtime.stop()

    for env_name in (
        "HELLEN_EMBEDDING_ONNX_MODEL_PATH",
        "HELLEN_EMBEDDING_ONNX_MODEL_ID",
        "HELLEN_EMBEDDING_ONNX_MODEL_KEY",
        "HELLEN_EMBEDDING_ONNX_DIMENSION",
        "HELLEN_EMBEDDING_ONNX_NORMALIZED",
        "HELLEN_EMBEDDING_ONNX_MAX_TOKENS",
        "HELLEN_EMBEDDING_ONNX_BATCH",
        "HELLEN_EMBEDDING_ONNX_INPUT_NAMES",
        "HELLEN_EMBEDDING_ONNX_OUTPUT_NAME",
        "HELLEN_EMBEDDING_ONNX_POOLING",
        "HELLEN_EMBEDDING_ONNX_TOKENIZER_PATH",
    ):
        monkeypatch.delenv(env_name, raising=False)

    invalid_cases: tuple[dict[str, Any], ...] = (
        {"embedding_onnx_model_path": ""},
        {"embedding_onnx_model_path": "   "},
        {"embedding_onnx_model_path": 123},
        {"embedding_onnx_model_path": "/bad\npath.onnx"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_model_id": ""},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_model_id": "bad id"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_model_id": 123},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_model_key": ""},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_model_key": "bad key"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_dimension": 0},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_dimension": -1},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_dimension": True},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_dimension": 1.5},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_dimension": "x"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_normalized": "maybe"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_max_tokens": 0},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_max_tokens": True},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_max_tokens": "x"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_batch": 0},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_batch": True},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_batch": "x"},
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": "{bad json",
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": '{"input_ids": "ids"}',
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": {"foo": "ids"},
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": [],
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": 123,
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": "",
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_input_names": "input_ids",
        },
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_output_name": ""},
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_output_name": "bad name",
        },
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_pooling": ""},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_pooling": "max"},
        {"embedding_onnx_model_path": "/m.onnx", "embedding_onnx_tokenizer_path": ""},
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_tokenizer_path": "/bad\npath",
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_session_loader": "not-callable",
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_tokenizer_loader": "not-callable",
        },
        {
            "embedding_onnx_model_path": "/m.onnx",
            "embedding_onnx_model_key": "hellen.hash@1",
        },
    )
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            Runtime(tmp_path / "invalid", **kwargs)

    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_MODEL_PATH", "/models/env.onnx")
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_DIMENSION", "0")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "env-invalid")
    monkeypatch.delenv("HELLEN_EMBEDDING_ONNX_DIMENSION", raising=False)
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_POOLING", "max")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "env-invalid-pool")
    monkeypatch.delenv("HELLEN_EMBEDDING_ONNX_POOLING", raising=False)
    monkeypatch.setenv("HELLEN_EMBEDDING_ONNX_INPUT_NAMES", "{bad")
    with pytest.raises(ValueError):
        Runtime(tmp_path / "env-invalid-names")
    monkeypatch.delenv("HELLEN_EMBEDDING_ONNX_INPUT_NAMES", raising=False)


async def test_onnx_embedding_provider_fake_loaders_embed_similar_reopen_lazy(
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
        await _seed_entity(seed_runtime, "doc-a", "hello")
        await _seed_entity(seed_runtime, "doc-b", "world")
    finally:
        seed_runtime.stop()

    (
        session_loader,
        tokenizer_loader,
        session_calls,
        tokenizer_calls,
        session,
        tokenizer,
    ) = _loaders()
    runtime = Runtime(
        data_dir,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
        embedding_onnx_model_path="/models/fake.onnx",
        embedding_onnx_model_id="fake-onnx",
        embedding_onnx_model_key="onnx@fake-onnx",
        embedding_onnx_normalized=True,
        embedding_onnx_max_tokens=16,
        embedding_onnx_batch=4,
        embedding_onnx_session_loader=session_loader,
        embedding_onnx_tokenizer_loader=tokenizer_loader,
    )
    info = await runtime.start()
    try:
        assert session_calls == []
        assert tokenizer_calls == []
        metadata = info.embedding
        assert metadata["enabled"] is True
        assert metadata["providers"] == ["hellen.hash", "onnx"]
        assert "embedding" in info.capabilities
        assert "embedding.onnx" in info.capabilities
        onnx_meta = metadata["onnx"]
        assert isinstance(onnx_meta, dict)
        assert onnx_meta["dimension"] is None
        assert runtime.embedding_registry.get("onnx@fake-onnx") is not None
        assert session_calls == []
        assert tokenizer_calls == []
        base = info.api_url
        status, embedded_a = _request(
            base + "/api/v1/archives/legacy/entities/doc-a/embed",
            method="POST",
            token=writer,
            payload={"model_key": "onnx@fake-onnx"},
        )
        assert status == 200
        assert embedded_a["provider_id"] == "onnx"
        assert embedded_a["model_id"] == "fake-onnx"
        assert embedded_a["model_key"] == "onnx@fake-onnx"
        assert embedded_a["dimension"] == 2
        assert embedded_a["media_type"] == "application/vnd.hellen.axis.embedding+float32"
        assert embedded_a["size"] == 8
        assert embedded_a["indexed"] is True
        assert embedded_a["warning"] is None
        assert len(session_calls) == 1
        assert len(tokenizer_calls) == 1
        assert tokenizer.calls[-1] == ["hello"]
        assert _int_value(runtime.vector_index_metadata["entries"]) == 1
        status, embedded_b = _request(
            base + "/api/v1/archives/legacy/entities/doc-b/embed",
            method="POST",
            token=writer,
            payload={"model_key": "onnx@fake-onnx"},
        )
        assert status == 200
        assert embedded_b["provider_id"] == "onnx"
        assert len(session_calls) == 1
        assert len(tokenizer_calls) == 1
        assert tokenizer.calls[-1] == ["world"]
        assert _int_value(runtime.vector_index_metadata["entries"]) == 2
        status, similar = _request(
            base + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "doc-a", "k": 10},
        )
        assert status == 200
        assert [hit["id"] for hit in similar["hits"]] == ["doc-b"]
        assert similar["model"] == "onnx@fake-onnx"
        assert len(session.calls) == 2
        assert session.calls[-1]["output_names"] == ["last_hidden_state"]
    finally:
        runtime.stop()

    (
        reopened_session_loader,
        reopened_tokenizer_loader,
        reopened_session_calls,
        reopened_tokenizer_calls,
        _reopened_session,
        _reopened_tokenizer,
    ) = _loaders()
    reopened = Runtime(
        data_dir,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
        embedding_onnx_model_path="/models/fake.onnx",
        embedding_onnx_model_id="fake-onnx",
        embedding_onnx_model_key="onnx@fake-onnx",
        embedding_onnx_session_loader=reopened_session_loader,
        embedding_onnx_tokenizer_loader=reopened_tokenizer_loader,
    )
    reopened_info = await reopened.start()
    try:
        assert reopened_session_calls == []
        assert reopened_tokenizer_calls == []
        assert reopened_info.embedding["providers"] == ["hellen.hash", "onnx"]
        status, reopened_similar = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/similar",
            method="POST",
            token=reader,
            payload={"entity_id": "doc-a", "k": 10},
        )
        assert status == 200
        assert [hit["id"] for hit in reopened_similar["hits"]] == ["doc-b"]
        assert reopened_similar["model"] == "onnx@fake-onnx"
        assert reopened_session_calls == []
        assert reopened_tokenizer_calls == []
        status, reopened_embed = _request(
            reopened_info.api_url + "/api/v1/archives/legacy/entities/doc-a/embed",
            method="POST",
            token=writer,
            payload={"model_key": "onnx@fake-onnx"},
        )
        assert status == 200
        assert reopened_embed["provider_id"] == "onnx"
        assert reopened_embed["dimension"] == 2
        assert len(reopened_session_calls) == 1
        assert len(reopened_tokenizer_calls) == 1
        assert reopened_embed["indexed"] is True
        assert len(session_calls) == 1
        assert len(tokenizer_calls) == 1
    finally:
        reopened.stop()


async def test_onnx_with_local_and_hash_providers_independent(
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
    data_dir = tmp_path / "multi-data"
    vector_path = tmp_path / "multi-vectors.sqlite"
    seed_runtime = Runtime(data_dir, client_tokens=client_tokens)
    await seed_runtime.start()
    try:
        await _seed_entity(seed_runtime, "doc-l-a", "hello")
        await _seed_entity(seed_runtime, "doc-l-b", "world")
    finally:
        seed_runtime.stop()
    (
        session_loader,
        tokenizer_loader,
        session_calls,
        tokenizer_calls,
        _session,
        _tokenizer,
    ) = _loaders()
    local_calls: list[Any] = []

    def local_loader(*args: Any, **kwargs: Any) -> FakeLocalModel:
        local_calls.append((args, kwargs))
        return FakeLocalModel(dimension=2)

    runtime = Runtime(
        data_dir,
        vector_index_path=vector_path,
        client_tokens=client_tokens,
        embedding_onnx_model_path="/models/fake.onnx",
        embedding_onnx_model_id="fake-onnx",
        embedding_onnx_model_key="onnx@fake-onnx",
        embedding_onnx_dimension=2,
        embedding_onnx_session_loader=session_loader,
        embedding_onnx_tokenizer_loader=tokenizer_loader,
        embedding_local_model="fake/local-embed",
        embedding_local_model_key="local@fake-local-embed",
        embedding_local_dimension=2,
        embedding_local_loader=local_loader,
    )
    info = await runtime.start()
    try:
        assert session_calls == []
        assert tokenizer_calls == []
        assert local_calls == []
        metadata = info.embedding
        assert metadata["enabled"] is True
        assert metadata["providers"] == ["hellen.hash", "local", "onnx"]
        assert "embedding" in info.capabilities
        assert "embedding.local" in info.capabilities
        assert "embedding.onnx" in info.capabilities
        details = metadata["provider_details"]
        assert isinstance(details, list)
        kinds_by_provider = {
            item["provider_id"]: item["kind"] for item in details if isinstance(item, dict)
        }
        assert kinds_by_provider["local"] == "local"
        assert kinds_by_provider["onnx"] == "onnx"
        assert kinds_by_provider["hellen.hash"] == "hash"
        base = info.api_url
        status, local_embed = _request(
            base + "/api/v1/archives/legacy/entities/doc-l-a/embed",
            method="POST",
            token=writer,
            payload={"model_key": "local@fake-local-embed"},
        )
        assert status == 200
        assert local_embed["provider_id"] == "local"
        assert len(local_calls) == 1
        assert session_calls == []
        assert tokenizer_calls == []
        status, onnx_embed = _request(
            base + "/api/v1/archives/legacy/entities/doc-l-b/embed",
            method="POST",
            token=writer,
            payload={"model_key": "onnx@fake-onnx"},
        )
        assert status == 200
        assert onnx_embed["provider_id"] == "onnx"
        assert len(session_calls) == 1
        assert len(tokenizer_calls) == 1
        assert len(local_calls) == 1
        assert _int_value(runtime.vector_index_metadata["entries"]) == 2
        status, hash_embed = _request(
            base + "/api/v1/archives/legacy/entities/doc-l-a/embed",
            method="POST",
            token=writer,
            payload={"model_key": "hellen.hash@1", "text": "hash works"},
        )
        assert status == 200
        assert hash_embed["provider_id"] == "hellen.hash"
        assert len(session_calls) == 1
        assert len(local_calls) == 1
    finally:
        runtime.stop()
