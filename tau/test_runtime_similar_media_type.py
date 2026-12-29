"""tau: embedding artifact media-type validation for entity-bound similarity."""

from __future__ import annotations

import json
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
    make_artifact,
)
from hellen_storage.iota.public.embeddings import (
    EMBEDDING_MEDIA_TYPE,
    EMBEDDING_ROLE,
    encode_embedding,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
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
    for entity in await runtime.session_engine.list(include_deleted=True):
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _seed_with_media(
    runtime: Runtime,
    *,
    entity_id: str,
    vector: tuple[float, ...],
    media_type: str,
) -> None:
    template = await _template_entity(runtime)
    storage: Any = runtime.archive_storage
    assert storage is not None
    artifact = make_artifact(encode_embedding(vector), media_type)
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
            facets[axis] = (TextValue(value=f"/media/{entity_id}"),)
        else:
            facets[axis] = values
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts={EMBEDDING_ROLE: reference},
        archive_id="legacy",
    )
    errors = await storage.upsert(entity)
    assert not errors, errors


async def test_entity_similarity_validates_embedding_media_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken(
                "ar",
                "user:ar",
                frozenset({SCOPE_ARCHIVE_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives/legacy/similar"
        await _seed_with_media(
            runtime,
            entity_id="exact-media",
            vector=(1.0, 0.0),
            media_type=EMBEDDING_MEDIA_TYPE,
        )
        await _seed_with_media(
            runtime,
            entity_id="prefix-media",
            vector=(0.0, 1.0),
            media_type="application/vnd.hellen.axis.embedding+float32-custom",
        )
        await _seed_with_media(
            runtime,
            entity_id="text-media",
            vector=(0.8, 0.6),
            media_type="text/plain",
        )
        await _seed_with_media(
            runtime,
            entity_id="unknown-media",
            vector=(0.6, 0.8),
            media_type="application/octet-stream",
        )
        await _seed_with_media(
            runtime,
            entity_id="no-plus-media",
            vector=(0.5, 0.5),
            media_type="application/vnd.hellen.axis.embedding",
        )

        # Exact float32 media type works.
        status, exact = _request(
            base,
            method="POST",
            token=reader,
            payload={"entity_id": "exact-media", "exclude_source": False},
        )
        assert status == 200
        assert exact["hits"][0]["id"] == "exact-media"
        assert exact["hits"][0]["archive_id"] == "legacy"
        # Prefix embedding+ media type also accepted.
        status, prefix = _request(
            base,
            method="POST",
            token=reader,
            payload={"entity_id": "prefix-media", "exclude_source": False},
        )
        assert status == 200
        assert prefix["hits"][0]["id"] == "prefix-media"

        # Non-embedding/unknown media types are denied as embedding_missing (409).
        for entity_id in ("text-media", "unknown-media", "no-plus-media"):
            status, problem = _request(
                base,
                method="POST",
                token=reader,
                payload={"entity_id": entity_id, "exclude_source": False},
            )
            assert status == 409, (entity_id, problem)
            assert problem["code"] == "embedding_missing"
            assert "media type" in problem["message"]
            serialized = json.dumps(problem)
            for forbidden in ("provenance", "content_hash", "embedding artifact bytes"):
                assert forbidden not in serialized
    finally:
        runtime.stop()
