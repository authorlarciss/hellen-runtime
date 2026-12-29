"""tau: archive tombstone purge endpoint (hard delete)."""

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
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import (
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
)

from hellen_runtime import runtime as runtime_module
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    SCOPE_SETTINGS_WRITE,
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
            name="cross_ref",
            kind=AxisKind.REFERENCE,
            target=CUSTOM_KIND,
            ref_archive_scope=RefArchiveScope.ANY,
            on_delete=OnDelete.RETAIN,
        ),
    ),
    kind_policies=(
        KindPolicy(
            kind=Kind("item"),
            mutation=MutationMode.MUTABLE,
            delete=DeleteMode.TOMBSTONE,
        ),
    ),
)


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


async def _seed_entity(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    parents: tuple[str, ...] = (),
    deleted: bool = False,
) -> Entity:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "core.parent":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/purge/{entity_id}"),)
        else:
            facets[axis] = values
    if parents:
        facets["core.parent"] = tuple(ReferenceValue(target=EntityId(parent)) for parent in parents)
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


async def _tombstone(runtime: Runtime, archive_id: str, entity_id: str) -> Entity:
    storage: Any = runtime.archive_storage
    assert storage is not None
    stored = await storage.get(EntityId(entity_id), archive_id=archive_id)
    assert stored is not None
    errors = await storage.upsert(replace(stored, deleted_at=NOW))
    assert not errors, errors
    entities = await storage.list_entities(include_deleted=True, archive_id=archive_id)
    stored = next(entity for entity in entities if str(entity.id) == entity_id)
    assert stored.deleted_at is not None
    return cast(Entity, stored)


async def _raw_exists(runtime: Runtime, archive_id: str, entity_id: str) -> bool:
    storage: Any = runtime.archive_storage
    assert storage is not None
    entities = await storage.list_entities(include_deleted=True, archive_id=archive_id)
    return any(str(entity.id) == entity_id for entity in entities)


async def _raw_rev(runtime: Runtime, archive_id: str, entity_id: str) -> int:
    storage: Any = runtime.archive_storage
    assert storage is not None
    entities = await storage.list_entities(include_deleted=True, archive_id=archive_id)
    return int(next(entity.rev for entity in entities if str(entity.id) == entity_id))


async def test_purge_tombstone_cas_scope_allowlist_reserved_methods_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    reader = "archive-reader"
    writer = "archive-writer"
    settings_writer = "settings-writer"
    sessions_reader = "sessions-reader"
    restricted_legacy = "restricted-legacy"
    restricted_other = "restricted-other"
    client_tokens = {
        reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
        writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
        settings_writer: ClientToken(
            "sw",
            "user:sw",
            frozenset({SCOPE_SETTINGS_WRITE}),
        ),
        sessions_reader: ClientToken(
            "sr",
            "user:sr",
            frozenset({SCOPE_SESSIONS_READ}),
        ),
        restricted_legacy: ClientToken(
            "rl",
            "user:rl",
            frozenset({SCOPE_ARCHIVE_WRITE}),
            archive_ids=frozenset({"legacy"}),
        ),
        restricted_other: ClientToken(
            "ro",
            "user:ro",
            frozenset({SCOPE_ARCHIVE_WRITE}),
            archive_ids=frozenset({"arc-other"}),
        ),
    }
    data_dir = tmp_path / "data"
    runtime = Runtime(data_dir, client_tokens=client_tokens)
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        await _seed_entity(runtime, archive_id="legacy", entity_id="gone", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="cas", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="cas-query", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="live")
        await _seed_entity(runtime, archive_id="legacy", entity_id="method-tomb", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="allow-tomb", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="reopen-tomb", deleted=True)
        await _seed_entity(runtime, archive_id="legacy", entity_id="reopen-keep", deleted=True)

        # Scope: archive.write only; reader/settings/sessions forbidden.
        for token in (reader, settings_writer, sessions_reader):
            status, forbidden = _request(
                base + "/legacy/entities/gone/purge",
                method="DELETE",
                token=token,
                payload={},
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        assert await _raw_exists(runtime, "legacy", "gone")

        # Successful tombstone purge.
        status, purged = _request(
            base + "/legacy/entities/gone/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert set(purged) == {"archive_id", "entity_id", "purged"}
        assert purged == {
            "archive_id": "legacy",
            "entity_id": "gone",
            "purged": True,
        }
        assert not await _raw_exists(runtime, "legacy", "gone")
        status, graph_missing = _request(
            base + "/legacy/entities/gone/parents",
            token=reader,
        )
        assert status == 404
        assert graph_missing["code"] == "entity_not_found"

        # Missing / visible / missing archive.
        status, again = _request(
            base + "/legacy/entities/gone/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert again["code"] == "entity_not_found"
        status, missing = _request(
            base + "/legacy/entities/no-such/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert missing["code"] == "entity_not_found"
        status, visible = _request(
            base + "/legacy/entities/live/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 409
        assert visible["code"] == "entity_conflict"
        assert await _raw_exists(runtime, "legacy", "live")
        status, missing_archive = _request(
            base + "/no-such-archive/entities/gone/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 404
        assert missing_archive["code"] == "archive_not_found"

        # CAS: stale -> 409, invalid -> 400, matching body/query -> 200.
        cas_rev = await _raw_rev(runtime, "legacy", "cas")
        status, stale = _request(
            base + "/legacy/entities/cas/purge",
            method="DELETE",
            token=writer,
            payload={"expected_rev": cas_rev - 1},
        )
        assert status == 409
        assert stale["code"] == "entity_conflict"
        assert await _raw_exists(runtime, "legacy", "cas")
        for payload in (
            {"expected_rev": -1},
            {"expected_rev": True},
            {"expected_rev": "1"},
            {"unknown": 1},
        ):
            status, problem = _request(
                base + "/legacy/entities/cas/purge",
                method="DELETE",
                token=writer,
                payload=payload,
            )
            assert status == 400, payload
            assert problem["code"] == "bad_request"
        status, cas_ok = _request(
            base + "/legacy/entities/cas/purge",
            method="DELETE",
            token=writer,
            payload={"expected_rev": cas_rev},
        )
        assert status == 200
        assert cas_ok["purged"] is True
        cas_query_rev = await _raw_rev(runtime, "legacy", "cas-query")
        status, cas_query_ok = _request(
            base + f"/legacy/entities/cas-query/purge?expected_rev={cas_query_rev}",
            method="DELETE",
            token=writer,
        )
        assert status == 200
        assert cas_query_ok["purged"] is True

        # Allowlist enforcement.
        status, forbidden_acl = _request(
            base + "/legacy/entities/allow-tomb/purge",
            method="DELETE",
            token=restricted_other,
            payload={},
        )
        assert status == 403
        assert forbidden_acl["code"] == "forbidden"
        assert await _raw_exists(runtime, "legacy", "allow-tomb")
        status, allowed_acl = _request(
            base + "/legacy/entities/allow-tomb/purge",
            method="DELETE",
            token=restricted_legacy,
            payload={},
        )
        assert status == 200
        assert allowed_acl["purged"] is True

        # Reserved catalog -> 404 (master); invalid ids -> 400.
        status, reserved = _request(
            base + "/hellen.catalog/entities/gone/purge",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 404
        assert reserved["code"] == "archive_not_found"
        for path in (
            "/bad%20id/entities/gone/purge",
            "/legacy/entities/bad%20id/purge",
            f"/legacy/entities/{'x' * 513}/purge",
        ):
            status, problem = _request(
                base + path,
                method="DELETE",
                token=info.token,
                payload={},
            )
            assert status == 400, path
            assert problem["code"] == "bad_request"

        # Non-DELETE methods -> 405 with the corresponding scope (target remains).
        for method, tokens in (
            ("GET", (reader, info.token)),
            ("POST", (writer, info.token)),
            ("PUT", (writer, info.token)),
            ("PATCH", (writer, info.token)),
        ):
            for token in tokens:
                status, problem = _request(
                    base + "/legacy/entities/method-tomb/purge",
                    method=method,
                    token=token,
                    payload={},
                )
                assert status == 405, (method, token, problem)
                assert problem["code"] == "method_not_allowed"
        assert await _raw_exists(runtime, "legacy", "method-tomb")
    finally:
        runtime.stop()

    # Reopen: purge persisted, remaining tombstones can still be purged.
    reopened = Runtime(data_dir, client_tokens=client_tokens)
    reopened_info = await reopened.start()
    try:
        base = reopened_info.api_url + "/api/v1/archives"
        assert not await _raw_exists(reopened, "legacy", "gone")
        assert await _raw_exists(reopened, "legacy", "reopen-tomb")
        assert await _raw_exists(reopened, "legacy", "reopen-keep")
        status, reopened_purge = _request(
            base + "/legacy/entities/reopen-tomb/purge",
            method="DELETE",
            token=writer,
            payload={},
        )
        assert status == 200
        assert reopened_purge["purged"] is True
        assert not await _raw_exists(reopened, "legacy", "reopen-tomb")
    finally:
        reopened.stop()


async def test_purge_blocked_by_same_deleted_and_cross_archive_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    runtime = Runtime(tmp_path / "data")
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        # Same-archive live incoming core.parent reference blocks purge.
        await _seed_entity(runtime, archive_id="legacy", entity_id="target")
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="child",
            parents=("target",),
        )
        await _tombstone(runtime, "legacy", "target")
        status, blocked = _request(
            base + "/legacy/entities/target/purge",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 409
        assert blocked["code"] == "reference_in_use"
        assert "incoming references" in blocked["message"]
        assert await _raw_exists(runtime, "legacy", "target")
        assert await _raw_exists(runtime, "legacy", "child")

        # Deleted source reference also blocks purge.
        await _seed_entity(runtime, archive_id="legacy", entity_id="target2")
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="child2",
            parents=("target2",),
        )
        await _tombstone(runtime, "legacy", "child2")
        await _tombstone(runtime, "legacy", "target2")
        status, blocked_deleted = _request(
            base + "/legacy/entities/target2/purge",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 409
        assert blocked_deleted["code"] == "reference_in_use"
        assert await _raw_exists(runtime, "legacy", "target2")

        # Outgoing references do not block purge.
        await _seed_entity(runtime, archive_id="legacy", entity_id="root")
        await _seed_entity(
            runtime,
            archive_id="legacy",
            entity_id="outgoing-tomb",
            parents=("root",),
            deleted=True,
        )
        status, outgoing_ok = _request(
            base + "/legacy/entities/outgoing-tomb/purge",
            method="DELETE",
            token=info.token,
            payload={},
        )
        assert status == 200
        assert outgoing_ok["purged"] is True
    finally:
        runtime.stop()

    # Cross-archive incoming reference (custom ANY axis) blocks purge.
    runtime_any: Any = runtime_module
    original_registry = runtime_any.ArchiveTypeRegistry

    class RegistryWithCustom(original_registry):  # type: ignore[misc, valid-type]
        def __init__(self, entry_points_iter: Any = None, **kwargs: Any) -> None:
            builtins = list(kwargs.pop("builtins", ()))
            if not any(item.canonical_type == CUSTOM_MANIFEST.canonical_type for item in builtins):
                builtins.append(CUSTOM_MANIFEST)
            super().__init__(entry_points_iter, builtins=builtins, **kwargs)

    monkeypatch.setattr(runtime_module, "ArchiveTypeRegistry", RegistryWithCustom)
    custom_runtime = Runtime(tmp_path / "custom-data")
    custom_info = await custom_runtime.start()
    try:
        storage: Any = custom_runtime.archive_storage
        assert storage is not None
        target = Entity(
            id=EntityId("target"),
            kind=CUSTOM_KIND,
            provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
            archive_id="arc-a",
        )
        errors = await storage.upsert(target)
        assert not errors, errors
        source = Entity(
            id=EntityId("external-source"),
            kind=CUSTOM_KIND,
            provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
            facets={
                "hellen.test.cross_ref": (
                    ReferenceValue(target=EntityId("target"), archive_id="arc-a"),
                )
            },
            archive_id="arc-b",
        )
        errors = await storage.upsert(source)
        assert not errors, errors
        stored_target = await storage.get(EntityId("target"), archive_id="arc-a")
        assert stored_target is not None
        errors = await storage.upsert(replace(stored_target, deleted_at=NOW))
        assert not errors, errors
        status, cross_blocked = _request(
            custom_info.api_url + "/api/v1/archives/arc-a/entities/target/purge",
            method="DELETE",
            token=custom_info.token,
            payload={},
        )
        assert status == 409
        assert cross_blocked["code"] == "reference_in_use"
        assert await _raw_exists(custom_runtime, "arc-a", "target")
        assert await _raw_exists(custom_runtime, "arc-b", "external-source")
    finally:
        custom_runtime.stop()
