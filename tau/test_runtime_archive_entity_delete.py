"""tau: archive-scoped entity DELETE with on_delete policies and CAS."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.alpha import ArchiveTypeManifest
from hellen_axis.psi.contracts.alpha import (
    Actor,
    AxisDefinition,
    AxisKind,
    DeleteMode,
    Entity,
    EntityId,
    FacetValue,
    Kind,
    KindPolicy,
    MutationMode,
    OnDelete,
    Provenance,
    RefArchiveScope,
    ReferenceValue,
    TextValue,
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
FORBID_KIND = Kind("hellen.test.forbid")
CUSTOM_MANIFEST = ArchiveTypeManifest(
    namespace="hellen",
    type_id="test",
    first_party=True,
    object_kinds=("item", "forbid"),
    axes=(
        AxisDefinition(
            name="ref_restrict",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            on_delete=OnDelete.RESTRICT,
        ),
        AxisDefinition(
            name="ref_retain",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            on_delete=OnDelete.RETAIN,
        ),
        AxisDefinition(
            name="ref_null",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            on_delete=OnDelete.SET_NULL,
        ),
        AxisDefinition(
            name="ref_null_multi",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            multi=True,
            on_delete=OnDelete.SET_NULL,
        ),
        AxisDefinition(
            name="ref_cascade",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            multi=True,
            on_delete=OnDelete.CASCADE,
        ),
        AxisDefinition(
            name="cross_retain",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.RETAIN,
        ),
        AxisDefinition(
            name="cross_restrict",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.RESTRICT,
        ),
        AxisDefinition(
            name="cross_null",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.SET_NULL,
        ),
        AxisDefinition(
            name="cross_cascade",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.CASCADE,
        ),
    ),
    kind_policies=(
        KindPolicy(kind=Kind("item"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
        KindPolicy(
            kind=Kind("forbid"),
            mutation=MutationMode.MUTABLE,
            delete=DeleteMode.FORBID,
        ),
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


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    cwd: str = "/work",
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if "cwd" in axis:
            facets[axis] = (TextValue(value=cwd),)
        else:
            facets[axis] = values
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
    return entity


async def _seed_custom_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    kind: Kind = CUSTOM_KIND,
    refs: dict[str, tuple[tuple[str, str | None], ...]] | None = None,
) -> Entity:
    facets: dict[str, tuple[FacetValue, ...]] = {}
    for axis, targets in (refs or {}).items():
        facets[f"hellen.test.{axis}"] = tuple(
            ReferenceValue(target=EntityId(target), archive_id=target_archive)
            for target, target_archive in targets
        )
    entity = Entity(
        id=EntityId(entity_id),
        kind=kind,
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets=facets,
        archive_id=archive_id,
    )
    storage: Any = runtime.archive_storage
    assert storage is not None
    errors = await storage.upsert(entity)
    assert not errors, errors
    return entity


async def _raw_get(
    runtime: Runtime,
    archive_id: str,
    entity_id: str,
    *,
    deleted: bool = False,
) -> Entity | None:
    storage: Any = runtime.archive_storage
    assert storage is not None
    if deleted:
        entities = await storage.list_entities(
            include_deleted=True,
            archive_id=archive_id,
        )
        for entity in entities:
            if str(entity.id) == entity_id:
                return cast(Entity, entity)
        return None
    entity = await storage.get(EntityId(entity_id), archive_id=archive_id)
    if entity is None or entity.deleted_at is not None:
        return None
    return cast(Entity, entity)


async def test_entity_delete_basic_scope_validation_reopen_and_archive_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "delete-secret-env-token"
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
        base = info.api_url + "/api/v1/archives"
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="del-basic",
            cwd="/delete/basic",
        )
        await _seed_entity(
            runtime,
            archive_id="arc-b",
            entity_id="del-basic",
            cwd="/delete/b-version",
        )
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="del-cas",
            cwd="/delete/cas",
        )

        # Permission: archive.write required; read/sessions tokens forbidden.
        for token in (reader, sessions_reader):
            status, forbidden = _request(
                base + "/legacy/entities/del-basic",
                method="DELETE",
                token=token,
                payload={},
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
        status, method_problem = _request(
            base + "/legacy/entities/del-basic",
            method="GET",
            token=reader,
        )
        assert status == 405
        assert method_problem["code"] == "method_not_allowed"

        # Invalid ids/payload -> 400.
        for path in (
            "/bad%20id/entities/del-basic",
            "/legacy/entities/bad%20id",
            "/legacy/entities/bad%00id",
            f"/legacy/entities/{'x' * 513}",
        ):
            status, problem = _request(
                base + path,
                method="DELETE",
                token=writer,
                payload={},
            )
            assert status == 400, path
            assert problem["code"] == "bad_request"
        for payload in (
            {"expected_rev": -1},
            {"expected_rev": True},
            {"expected_rev": "1"},
            {"unknown": 1},
        ):
            status, problem = _request(
                base + "/legacy/entities/del-cas",
                method="DELETE",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"

        # Missing archive/entity -> 404; reserved catalog -> 404 no card leak.
        status, missing_archive = _request(
            base + "/no-such-archive/entities/del-basic",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert missing_archive["code"] == "archive_not_found"
        status, missing_entity = _request(
            base + "/legacy/entities/no-such-entity",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert missing_entity["code"] == "entity_not_found"
        status, card = _request(
            base,
            method="POST",
            token=writer,
            payload={
                "archive_id": "card-only",
                "title": "Card",
                "primary_type_id": "hellen.session",
                "created_at": "2026-01-01T10:00:00Z",
                "updated_at": "2026-01-01T10:00:00Z",
            },
        )
        assert status == 201
        status, reserved = _request(
            base + "/hellen.catalog/entities/card-only",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
        assert "card-only" not in json.dumps(reserved)
        status, card_get = _request(base + "/card-only", token=reader)
        assert status == 200

        # Optional expected_rev CAS: stale -> 409, matching -> 200.
        target = await _raw_get(runtime, "legacy", "del-cas")
        assert target is not None
        status, stale = _request(
            base + "/legacy/entities/del-cas",
            method="DELETE",
            token=writer,
            payload={"expected_rev": target.rev - 1},
        )
        assert status == 409
        assert stale["code"] == "entity_conflict"
        assert "rev conflict" in stale["message"]
        assert await _raw_get(runtime, "legacy", "del-cas") is not None

        status, deleted = _request(
            base + "/legacy/entities/del-cas",
            method="DELETE",
            token=writer,
            payload={"expected_rev": target.rev},
        )
        assert status == 200
        assert set(deleted) == {
            "id",
            "kind",
            "archive_id",
            "rev",
            "deleted",
            "updated_at",
            "facets",
            "object_ref",
            "ref",
            "entity",
            "status",
        }
        entity = deleted["entity"]
        assert set(entity) == {
            "id",
            "kind",
            "archive_id",
            "rev",
            "deleted",
            "updated_at",
            "facets",
            "object_ref",
            "ref",
        }
        assert entity["id"] == "del-cas"
        assert entity["archive_id"] == "legacy"
        assert entity["deleted"] is True
        assert entity["rev"] == target.rev + 1
        assert deleted["status"] == "deleted"
        assert deleted["deleted"] is True
        assert deleted["rev"] == entity["rev"]
        assert "provenance" not in entity
        assert secret not in json.dumps(deleted)
        tomb = await _raw_get(runtime, "legacy", "del-cas", deleted=True)
        assert tomb is not None
        assert tomb.deleted_at is not None
        assert tomb.rev == entity["rev"]
        # Default list hides deleted entity; include_deleted exposes tombstone.
        status, listed = _request(
            base + "/legacy/entities?kind=session",
            token=reader,
        )
        assert status == 200
        assert "del-cas" not in [str(item) for item in listed["ids"]]
        status, all_listed = _request(
            base + "/legacy/entities?kind=session&include_deleted=true",
            token=reader,
        )
        assert status == 200
        tomb_item = next(item for item in all_listed["entities"] if item["id"] == "del-cas")
        assert tomb_item["deleted"] is True
        assert tomb_item["archive_id"] == "legacy"

        # Archive isolation: deleting legacy copy leaves arc-b same raw id live.
        status, deleted_basic = _request(
            base + "/legacy/entities/del-basic",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert deleted_basic["archive_id"] == "legacy"
        assert await _raw_get(runtime, "legacy", "del-basic") is None
        still_b = await _raw_get(runtime, "arc-b", "del-basic")
        assert still_b is not None
        assert still_b.archive_id == "arc-b"
    finally:
        runtime.stop()

    # Reopen: tombstone persists, default list hides it, restore still works.
    reopened = Runtime(data_dir)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        status, all_listed = _request(
            base + "/legacy/entities?kind=session&include_deleted=true",
            token=reopened_info.token,
        )
        assert status == 200
        tomb_item = next(item for item in all_listed["entities"] if item["id"] == "del-cas")
        assert tomb_item["deleted"] is True
        status, restored = _request(
            base + "/legacy/entities/del-cas/restore",
            method="POST",
            token=reopened_info.token,
            payload={},
        )
        assert status == 200
        assert restored["entity"]["deleted"] is False
    finally:
        reopened.stop()


async def test_entity_delete_on_delete_policies_and_cross_archive(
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

        # restrict blocks deletion without changes.
        await _seed_custom_entity(runtime, archive_id="arc-p", entity_id="restrict-target")
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="restrict-source",
            refs={"ref_restrict": (("restrict-target", None),)},
        )
        status, blocked = _request(
            base + "/arc-p/entities/restrict-target",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 409
        assert blocked["code"] == "reference_in_use"
        assert "incoming references" in blocked["message"]
        assert await _raw_get(runtime, "arc-p", "restrict-target") is not None
        assert await _raw_get(runtime, "arc-p", "restrict-source") is not None

        # retain deletes target, leaves source and reference intact.
        await _seed_custom_entity(runtime, archive_id="arc-p", entity_id="retain-target")
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="retain-source",
            refs={"ref_retain": (("retain-target", None),)},
        )
        source_before = await _raw_get(runtime, "arc-p", "retain-source")
        assert source_before is not None
        status, retained = _request(
            base + "/arc-p/entities/retain-target",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert retained["deleted"] is True
        retained_tomb = await _raw_get(runtime, "arc-p", "retain-target", deleted=True)
        assert retained_tomb is not None and retained_tomb.deleted_at is not None
        source_after = await _raw_get(runtime, "arc-p", "retain-source")
        assert source_after is not None
        assert source_after.facets == source_before.facets
        assert source_after.rev == source_before.rev

        # set_null removes reference from source and bumps source rev.
        await _seed_custom_entity(runtime, archive_id="arc-p", entity_id="null-target")
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="null-source",
            refs={"ref_null": (("null-target", None),)},
        )
        null_before = await _raw_get(runtime, "arc-p", "null-source")
        assert null_before is not None
        assert "hellen.test.ref_null" in null_before.facets
        status, nulled = _request(
            base + "/arc-p/entities/null-target",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert nulled["deleted"] is True
        null_after = await _raw_get(runtime, "arc-p", "null-source")
        assert null_after is not None
        assert "hellen.test.ref_null" not in null_after.facets
        assert null_after.rev == null_before.rev + 1

        # cascade tombstones target, child and grandchild.
        await _seed_custom_entity(runtime, archive_id="arc-p", entity_id="cascade-target")
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="cascade-child",
            refs={"ref_cascade": (("cascade-target", None),)},
        )
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="cascade-grandchild",
            refs={"ref_cascade": (("cascade-child", None),)},
        )
        status, cascaded = _request(
            base + "/arc-p/entities/cascade-target",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert cascaded["deleted"] is True
        for entity_id in ("cascade-target", "cascade-child", "cascade-grandchild"):
            tomb = await _raw_get(runtime, "arc-p", entity_id, deleted=True)
            assert tomb is not None, entity_id
            assert tomb.deleted_at is not None, entity_id

        # Forbidden kind delete policy -> 409 conflict.
        await _seed_custom_entity(
            runtime,
            archive_id="arc-p",
            entity_id="forbidden-entity",
            kind=FORBID_KIND,
        )
        status, forbidden_kind = _request(
            base + "/arc-p/entities/forbidden-entity",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 409
        assert forbidden_kind["code"] == "entity_conflict"
        assert "does not allow deletion" in forbidden_kind["message"]
        assert await _raw_get(runtime, "arc-p", "forbidden-entity") is not None

        # Cross-archive non-retain policies fail safe; retain works.
        for axis in ("cross_restrict", "cross_null", "cross_cascade"):
            target_id = f"{axis}-target"
            source_id = f"{axis}-source"
            await _seed_custom_entity(runtime, archive_id="arc-a", entity_id=target_id)
            await _seed_custom_entity(
                runtime,
                archive_id="arc-b",
                entity_id=source_id,
                refs={axis: ((target_id, "arc-a"),)},
            )
            status, problem = _request(
                base + f"/arc-a/entities/{target_id}",
                method="DELETE",
                token=info.token,
                payload={},
            )
            assert status == 409, axis
            assert problem["code"] == "reference_in_use"
            assert "cross_archive" in problem["message"]
            assert await _raw_get(runtime, "arc-a", target_id) is not None
            assert await _raw_get(runtime, "arc-b", source_id) is not None
        await _seed_custom_entity(runtime, archive_id="arc-a", entity_id="cross-retain-target")
        await _seed_custom_entity(
            runtime,
            archive_id="arc-b",
            entity_id="cross-retain-source",
            refs={"cross_retain": (("cross-retain-target", "arc-a"),)},
        )
        status, cross_retained = _request(
            base + "/arc-a/entities/cross-retain-target",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert cross_retained["deleted"] is True
        assert cross_retained["archive_id"] == "arc-a"
        cross_source = await _raw_get(runtime, "arc-b", "cross-retain-source")
        assert cross_source is not None
        assert "hellen.test.cross_retain" in cross_source.facets
    finally:
        runtime.stop()
