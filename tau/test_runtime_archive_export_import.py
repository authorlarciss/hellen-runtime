"""tau: archive bundle export/import endpoints and roundtrip."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.alpha import ArchiveTypeManifest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    ArtifactRef,
    AxisDefinition,
    AxisKind,
    DeleteMode,
    Entity,
    EntityId,
    Kind,
    KindPolicy,
    MutationMode,
    OnDelete,
    Provenance,
    RefArchiveScope,
    ReferenceValue,
    TextValue,
    make_artifact,
)

from hellen_runtime import runtime as runtime_module
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
CUSTOM_KIND = Kind("hellen.test.item")
CUSTOM_MANIFEST = ArchiveTypeManifest(
    namespace="hellen",
    type_id="test",
    first_party=True,
    object_kinds=("item",),
    axes=(
        AxisDefinition(
            name="same_ref",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            multi=True,
            ref_archive_scope=RefArchiveScope.SAME,
            on_delete=OnDelete.RETAIN,
        ),
        AxisDefinition(
            name="cross_ref",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            multi=True,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.RETAIN,
        ),
    ),
    kind_policies=(
        KindPolicy(kind=Kind("item"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    ),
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


async def _template_entity(runtime: Runtime) -> Entity:
    assert runtime.session_engine is not None
    entities = await runtime.session_engine.list(include_deleted=True)
    for entity in entities:
        if "session" in str(entity.kind):
            return entity
    raise AssertionError("no session template entity")


async def _seed_session_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    refs: tuple[tuple[str, str | None], ...] = (),
    artifacts: dict[str, ArtifactRef] | None = None,
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/export/{entity_id}"),)
        elif axis == "hellen.session.session_parent" and refs:
            facets[axis] = tuple(
                ReferenceValue(target=EntityId(target), archive_id=target_archive)
                for target, target_archive in refs
            )
        else:
            facets[axis] = values
    if refs and "hellen.session.session_parent" not in facets:
        facets["hellen.session.session_parent"] = tuple(
            ReferenceValue(target=EntityId(target), archive_id=target_archive)
            for target, target_archive in refs
        )
    entity = Entity(
        id=EntityId(entity_id),
        kind=template.kind,
        provenance=template.provenance,
        capabilities=template.capabilities,
        facets=facets,
        artifacts=artifacts or {},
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
    return entity


async def test_archive_export_import_roundtrip_validation_scope_reserved_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "export-import-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    data_dir = tmp_path / "data"
    runtime = Runtime(
        data_dir,
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        assert "archives.export" in info.capabilities
        assert "archives.import" in info.capabilities
        base = info.api_url + "/api/v1/archives"
        storage: Any = runtime.archive_storage
        assert storage is not None
        artifact = make_artifact(b"bundle-artifact-bytes", "text/plain")
        errors = await storage.put_artifact(artifact)
        assert not errors, errors
        artifact_ref = ArtifactRef(
            content_hash=artifact.content_hash,
            media_type=artifact.media_type,
            size=artifact.size,
        )
        await _seed_session_entity(runtime, archive_id="arc-src", entity_id="root")
        await _seed_session_entity(
            runtime,
            archive_id="arc-src",
            entity_id="child",
            refs=(("root", "arc-src"),),
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-src",
            entity_id="gone",
            deleted=True,
        )
        await _seed_session_entity(
            runtime,
            archive_id="arc-src",
            entity_id="with-artifact",
            artifacts={"doc": artifact_ref},
        )
        # Catalog card exists so card leak checks are meaningful.
        status, card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "card-only",
                "title": "Card Only",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201

        # Export scope: archive.read required.
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                base + "/arc-src/export",
                token=token,
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"

        status, exported = _request(
            base + "/arc-src/export",
            token=reader,
        )
        assert status == 200
        assert exported["format"] == "hellen.archive.bundle"
        assert exported["version"] == 1
        assert exported["archive_id"] == "arc-src"
        assert set(exported) >= {
            "format",
            "version",
            "archive_id",
            "schema",
            "entities",
            "artifacts",
        }
        assert len(exported["entities"]) == 4
        assert len(exported["artifacts"]) == 1
        tombstone = next(item for item in exported["entities"] if item["id"] == "gone")
        assert tombstone["deleted_at"] is not None
        assert exported["artifacts"][0]["content_hash"] == artifact.content_hash
        assert isinstance(exported["artifacts"][0]["data"], str)
        serialized_export = json.dumps(exported)
        assert secret not in serialized_export
        # Bundle contains source archive refs before import remap.
        child_bundle = next(item for item in exported["entities"] if item["id"] == "child")
        raw_refs = child_bundle["facets"]["hellen.session.session_parent"]
        assert {ref.get("archive_id") for ref in raw_refs} == {"arc-src"}

        # Export reserved/missing/invalid archive.
        for path in ("/hellen.catalog/export", "/no-such-archive/export"):
            status, problem = _request(base + path, token=reader)
            assert status == 404, path
            assert problem["code"] == "archive_not_found"
            assert "card-only" not in json.dumps(problem)
        status, bad_archive = _request(base + "/bad%20id/export", token=reader)
        assert status == 400
        assert bad_archive["code"] == "bad_request"
        status, method_problem = _request(
            base + "/arc-src/export",
            method="POST",
            token=writer,
            payload={},
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        # Import scope: archive.write required.
        for token in (reader, sessions_reader):
            status, forbidden = _request(
                base + "/import",
                method="POST",
                token=token,
                payload={"bundle": exported, "target_archive_id": "arc-new"},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"

        # Roundtrip: wrapper body with target archive_id.
        status, imported = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "arc-new"},
        )
        assert status == 201
        assert imported["archive_id"] == "arc-new"
        assert imported["target_archive_id"] == "arc-new"
        assert imported["source_archive_id"] == "arc-src"
        assert imported["entity_count"] == 4
        assert imported["tombstone_count"] == 1
        # Artifact bytes are shared global runtime storage and already existed.
        assert imported["artifact_count"] == 0
        assert imported["remapped_reference_count"] == 1
        assert imported["preserved_external_reference_count"] == 0
        assert "entities" not in imported
        assert secret not in json.dumps(imported)

        status, imported_entities = _request(
            base + "/arc-new/entities?include_deleted=true",
            token=reader,
        )
        assert status == 200
        by_id = {item["id"]: item for item in imported_entities["entities"]}
        assert set(by_id) == {"root", "child", "gone", "with-artifact"}
        assert by_id["gone"]["deleted"] is True
        assert all(item["archive_id"] == "arc-new" for item in imported_entities["entities"])
        child_payload = by_id["child"]
        refs = child_payload["facets"]["hellen.session.session_parent"]
        assert len(refs) == 1
        assert all(
            ref.get("kind") == "reference"
            and ref.get("target") == "root"
            and ref.get("archive_id") == "arc-new"
            for ref in refs
        )
        imported_artifact = await storage.get_artifact(artifact.content_hash)
        assert imported_artifact is not None
        assert imported_artifact.data == artifact.data
        target_entities = await storage.list_entities(
            include_deleted=True,
            archive_id="arc-new",
        )
        assert {str(item.id) for item in target_entities} == {
            "root",
            "child",
            "gone",
            "with-artifact",
        }

        # Query target parameter + direct bundle body works too.
        status, imported_query = _request(
            base + "/import?archive_id=arc-query",
            method="POST",
            token=writer,
            payload=exported,
        )
        assert status == 201
        assert imported_query["archive_id"] == "arc-query"
        assert imported_query["source_archive_id"] == "arc-src"
        assert imported_query["entity_count"] == 4

        # Duplicate target -> 409, no partial changes.
        before = await storage.list_entities(
            include_deleted=True,
            archive_id="arc-new",
        )
        before_artifacts = await storage.list_artifacts()
        status, duplicate = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "arc-new"},
        )
        assert status == 409
        assert duplicate["code"] == "archive_not_empty"
        after = await storage.list_entities(
            include_deleted=True,
            archive_id="arc-new",
        )
        assert after == before
        assert await storage.list_artifacts() == before_artifacts

        # Invalid import bodies/targets/bundles -> 400; reserved target -> 404.
        invalid_wrappers: list[dict[str, Any]] = [
            {},
            {"bundle": exported},
            {"bundle": exported, "target_archive_id": ""},
            {"bundle": exported, "target_archive_id": "bad/id"},
            {"bundle": exported, "target_archive_id": "arc-x", "archive_id": "arc-y"},
            {"bundle": exported, "target_archive_id": "arc-x", "unknown": 1},
            {"bundle": [], "target_archive_id": "arc-x"},
            {"target_archive_id": "arc-x"},
            {
                "bundle": {**exported, "format": "bad-format"},
                "target_archive_id": "arc-x",
            },
            {
                "bundle": {**exported, "version": 99},
                "target_archive_id": "arc-x",
            },
            {
                "bundle": {
                    **exported,
                    "entities": [*exported["entities"], exported["entities"][0]],
                },
                "target_archive_id": "arc-x",
            },
            {
                "bundle": {
                    **exported,
                    "artifacts": [
                        {
                            **exported["artifacts"][0],
                            "size": 1,
                        }
                    ],
                },
                "target_archive_id": "arc-x",
            },
        ]
        for invalid in invalid_wrappers:
            status, problem = _request(
                base + "/import",
                method="POST",
                token=writer,
                payload=invalid,
            )
            assert status == 400, invalid
            assert problem["code"] in {"archive_bundle_error", "bad_request"}
        # Conflicting query/body target.
        status, conflict_target = _request(
            base + "/import?target_archive_id=arc-q",
            method="POST",
            token=writer,
            payload={"bundle": exported, "target_archive_id": "arc-b"},
        )
        assert status == 400
        assert conflict_target["code"] == "bad_request"
        # Reserved target -> 404; no catalog card changes/leaks.
        for target in ("hellen.catalog",):
            status, reserved = _request(
                base + "/import",
                method="POST",
                token=writer,
                payload={"bundle": exported, "target_archive_id": target},
            )
            assert status == 404
            assert reserved["code"] == "archive_not_found"
            assert "card-only" not in json.dumps(reserved)
        status, card_get = _request(base + "/card-only", token=reader)
        assert status == 200
        # GET import -> 405.
        status, method_problem = _request(
            base + "/import",
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        # Empty card archive export/import: empty bundle accepted, target remains empty.
        status, empty_card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "empty-card",
                "title": "Empty",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        status, empty_export = _request(base + "/empty-card/export", token=reader)
        assert status == 200
        assert empty_export["entities"] == []
        assert empty_export["artifacts"] == []
        status, empty_import = _request(
            base + "/import",
            method="POST",
            token=writer,
            payload={"bundle": empty_export, "target_archive_id": "empty-target"},
        )
        assert status == 201
        assert empty_import["entity_count"] == 0
        assert empty_import["tombstone_count"] == 0
        assert empty_import["artifact_count"] == 0

        # Imported target export roundtrips again.
        status, new_export = _request(base + "/arc-new/export", token=reader)
        assert status == 200
        assert new_export["archive_id"] == "arc-new"
        assert len(new_export["entities"]) == 4
        assert {item["archive_id"] for item in new_export["entities"]} == {"arc-new"}
    finally:
        runtime.stop()

    # Reopen: imported entities/artifact/export persist.
    reopened = Runtime(
        data_dir,
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
        },
    )
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, exported_again = _request(base + "/arc-new/export", token=reader)
        assert status == 200
        assert exported_again["archive_id"] == "arc-new"
        assert {item["id"] for item in exported_again["entities"]} == {
            "root",
            "child",
            "gone",
            "with-artifact",
        }
        assert len(exported_again["artifacts"]) == 1
        storage = reopened.archive_storage
        assert storage is not None
        artifact_after = await storage.get_artifact(artifact.content_hash)
        assert artifact_after is not None
        assert artifact_after.data == artifact.data
    finally:
        reopened.stop()


async def test_archive_bundle_cross_external_reference_remap_and_preserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime_any: Any = runtime_module
    original_registry = runtime_any.ArchiveTypeRegistry

    class RegistryWithCustom(original_registry):  # type: ignore[misc, valid-type]
        def __init__(self, entry_points_iter: Any = None, **kwargs: Any) -> None:
            builtins = list(kwargs.pop("builtins", ()))
            if not any(item.canonical_type == CUSTOM_MANIFEST.canonical_type for item in builtins):
                builtins.append(CUSTOM_MANIFEST)
            super().__init__(entry_points_iter, builtins=builtins, **kwargs)

    monkeypatch.setattr(runtime_module, "ArchiveTypeRegistry", RegistryWithCustom)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        storage: Any = runtime.archive_storage
        assert storage is not None

        def custom(
            entity_id: str,
            *,
            same: tuple[str, ...] = (),
            cross: tuple[str, ...] = (),
        ) -> Entity:
            facets: dict[str, tuple[Any, ...]] = {}
            if same:
                facets["hellen.test.same_ref"] = tuple(
                    ReferenceValue(target=EntityId(target), archive_id=None) for target in same
                )
            if cross:
                facets["hellen.test.cross_ref"] = tuple(
                    ReferenceValue(target=EntityId(target), archive_id="external-archive")
                    for target in cross
                )
            return Entity(
                id=EntityId(entity_id),
                kind=CUSTOM_KIND,
                provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
                facets=facets,
                archive_id="arc-src",
            )

        root = custom("root")
        assert await storage.upsert(root) == []
        external = Entity(
            id=EntityId("external-target"),
            kind=CUSTOM_KIND,
            provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
            facets={},
            archive_id="external-archive",
        )
        assert await storage.upsert(external) == []
        child = custom("child", same=("root",), cross=("external-target",))
        assert await storage.upsert(child) == []

        status, exported = _request(base + "/arc-src/export", token=info.token)
        assert status == 200
        assert len(exported["entities"]) == 2
        status, imported = _request(
            base + "/import",
            method="POST",
            token=info.token,
            payload={"bundle": exported, "target_archive_id": "arc-relocated"},
        )
        assert status == 201
        assert imported["archive_id"] == "arc-relocated"
        assert imported["source_archive_id"] == "arc-src"
        assert imported["entity_count"] == 2
        assert imported["remapped_reference_count"] == 1
        assert imported["preserved_external_reference_count"] == 1

        imported_entities = await storage.list_entities(
            include_deleted=True,
            archive_id="arc-relocated",
        )
        by_id = {str(item.id): item for item in imported_entities}
        same_ref = by_id["child"].facets["hellen.test.same_ref"][0]
        assert isinstance(same_ref, ReferenceValue)
        assert same_ref.target == EntityId("root")
        assert same_ref.archive_id == "arc-relocated"
        cross_ref = by_id["child"].facets["hellen.test.cross_ref"][0]
        assert isinstance(cross_ref, ReferenceValue)
        assert cross_ref.target == EntityId("external-target")
        assert cross_ref.archive_id == "external-archive"
    finally:
        runtime.stop()
