"""tau: archive entity parents/children graph endpoint."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_agora.psi.contracts.alpha import ObjectRef
from hellen_axis.psi.contracts.alpha import Entity, EntityId, ReferenceValue, TextValue

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
ENTITY_KIND = "hellen.session.session"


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
    parents: tuple[str, ...] = (),
    deleted: bool = False,
) -> None:
    template = await _template_entity(runtime)
    facets: dict[str, tuple[Any, ...]] = {}
    for axis, values in template.facets.items():
        if axis == "core.parent":
            continue
        if "cwd" in axis:
            facets[axis] = (TextValue(value=f"/graph/{entity_id}"),)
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


def _expected_uri(archive_id: str, kind: str, entity_id: str) -> str:
    return ObjectRef(archive_id=archive_id, kind=kind, object_id=entity_id).to_uri()


def _assert_no_internal(payload: dict[str, Any]) -> None:
    for forbidden in (
        "provenance",
        "owners",
        "derived_by",
        "artifacts",
        "origin",
        "capabilities",
    ):
        assert forbidden not in payload


async def test_entity_graph_parents_children_multiple_roots_empty_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "graph-secret-env-token"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader = "archive-reader"
    writer = "archive-writer"
    sessions_reader = "sessions-reader"
    restricted_reader = "restricted-reader"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader: ClientToken("ar", "user:ar", frozenset({SCOPE_ARCHIVE_READ})),
            writer: ClientToken("aw", "user:aw", frozenset({SCOPE_ARCHIVE_WRITE})),
            sessions_reader: ClientToken(
                "sr",
                "user:sr",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
            restricted_reader: ClientToken(
                "rr",
                "user:rr",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a"}),
            ),
        },
    )
    info = await runtime.start()
    try:
        base = info.api_url + "/api/v1/archives"
        for entity_id, parents in (
            ("root1", ()),
            ("root2", ()),
            ("child", ("root1", "root2")),
            ("grandchild", ("child",)),
            ("empty", ()),
            ("deleted", ()),
            ("same-root", ()),
            ("same-child", ("same-root",)),
        ):
            await _seed_entity(
                runtime,
                archive_id="arc-b" if entity_id.startswith("same-") else "arc-a",
                entity_id=entity_id,
                parents=parents,
                deleted=entity_id == "deleted",
            )
        await _seed_entity(runtime, archive_id="arc-a", entity_id="same-root")
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="same-child",
            parents=("same-root",),
        )
        await _seed_entity(
            runtime,
            archive_id="arc-a",
            entity_id="deleted-child",
            parents=("root1",),
            deleted=True,
        )
        # Same ids/parents in arc-b for cross-archive isolation.
        await _seed_entity(runtime, archive_id="arc-b", entity_id="root1")
        await _seed_entity(
            runtime,
            archive_id="arc-b",
            entity_id="child",
            parents=("root1",),
        )

        # Child graph: two parents, one live child (deleted child excluded).
        status, graph = _request(
            base + "/arc-a/entities/child/parents",
            token=reader,
        )
        assert status == 200
        assert graph["archive_id"] == "arc-a"
        assert graph["id"] == graph["entity_id"] == "child"
        assert graph["kind"] == ENTITY_KIND
        child_uri = _expected_uri("arc-a", ENTITY_KIND, "child")
        assert graph["object_ref"] == graph["ref"] == child_uri
        assert graph["entity"]["id"] == "child"
        assert graph["entity"]["object_ref"] == child_uri
        assert graph["entity"]["ref"] == child_uri
        _assert_no_internal(graph["entity"])
        assert [parent["id"] for parent in graph["parents"]] == ["root1", "root2"]
        for parent, expected_id in zip(graph["parents"], ("root1", "root2"), strict=True):
            assert parent == {
                "id": expected_id,
                "kind": ENTITY_KIND,
                "archive_id": "arc-a",
                "object_ref": _expected_uri("arc-a", ENTITY_KIND, expected_id),
                "ref": _expected_uri("arc-a", ENTITY_KIND, expected_id),
            }
            _assert_no_internal(parent)
        assert [child["id"] for child in graph["children"]] == ["grandchild"]
        grandchild = graph["children"][0]
        grandchild_uri = _expected_uri("arc-a", ENTITY_KIND, "grandchild")
        assert grandchild["id"] == "grandchild"
        assert grandchild["kind"] == ENTITY_KIND
        assert grandchild["archive_id"] == "arc-a"
        assert grandchild["object_ref"] == grandchild["ref"] == grandchild_uri
        assert grandchild["deleted"] is False
        assert "rev" in grandchild
        assert "facets" in grandchild
        assert "updated_at" in grandchild
        _assert_no_internal(grandchild)
        assert graph["parent_count"] == 2
        assert graph["children_count"] == 1
        assert graph["counts"] == {"parents": 2, "children": 1}
        assert secret not in json.dumps(graph)

        # /graph alias returns same payload.
        status, alias = _request(
            base + "/arc-a/entities/child/graph",
            token=reader,
        )
        assert status == 200
        assert alias == graph

        # Root with child (deleted child excluded), root with no links, leaf.
        status, root1 = _request(
            base + "/arc-a/entities/root1/parents",
            token=reader,
        )
        assert status == 200
        assert root1["parents"] == []
        assert root1["parent_count"] == 0
        assert [child["id"] for child in root1["children"]] == ["child"]
        assert root1["counts"] == {"parents": 0, "children": 1}
        status, root2 = _request(
            base + "/arc-a/entities/root2/parents",
            token=reader,
        )
        assert status == 200
        assert [child["id"] for child in root2["children"]] == ["child"]
        status, empty = _request(
            base + "/arc-a/entities/empty/parents",
            token=reader,
        )
        assert status == 200
        assert empty["parents"] == []
        assert empty["children"] == []
        assert empty["parent_count"] == empty["children_count"] == 0
        status, leaf = _request(
            base + "/arc-a/entities/grandchild/parents",
            token=reader,
        )
        assert status == 200
        assert [parent["id"] for parent in leaf["parents"]] == ["child"]
        assert leaf["children"] == []

        # Cross-archive same raw ids stay scoped to requested archive.
        status, same_a = _request(
            base + "/arc-a/entities/same-root/parents",
            token=reader,
        )
        assert status == 200
        assert [child["id"] for child in same_a["children"]] == ["same-child"]
        assert same_a["children"][0]["archive_id"] == "arc-a"
        assert same_a["children"][0]["object_ref"] == _expected_uri(
            "arc-a",
            ENTITY_KIND,
            "same-child",
        )
        status, same_b = _request(
            base + "/arc-b/entities/same-root/parents",
            token=info.token,
        )
        assert status == 200
        assert [child["id"] for child in same_b["children"]] == ["same-child"]
        assert same_b["children"][0]["archive_id"] == "arc-b"
        assert same_b["children"][0]["object_ref"] == _expected_uri(
            "arc-b",
            ENTITY_KIND,
            "same-child",
        )
        assert same_a["children"][0]["object_ref"] != same_b["children"][0]["object_ref"]
        status, child_b = _request(
            base + "/arc-b/entities/child/parents",
            token=info.token,
        )
        assert status == 200
        assert [parent["id"] for parent in child_b["parents"]] == ["root1"]
        assert all(parent["archive_id"] == "arc-b" for parent in child_b["parents"])
        assert [child["id"] for child in child_b["children"]] == []

        # Missing/deleted entity/archive, reserved, invalid ids.
        for path, code in (
            ("/arc-a/entities/missing-parents/parents", "entity_not_found"),
            ("/arc-a/entities/deleted/parents", "entity_not_found"),
            ("/no-such-archive/entities/child/parents", "archive_not_found"),
            ("/hellen.catalog/entities/child/parents", "archive_not_found"),
        ):
            status, problem = _request(base + path, token=info.token)
            assert status == 404, (path, problem)
            assert problem["code"] == code
        for path in (
            "/bad%20id/entities/child/parents",
            "/arc-a/entities/bad%20id/parents",
            f"/arc-a/entities/{'x' * 513}/parents",
        ):
            status, problem = _request(base + path, token=reader)
            assert status == 400, (path, problem)
            assert problem["code"] == "bad_request"

        # Scope and allowlist enforcement.
        for token in (writer, sessions_reader):
            status, forbidden = _request(
                base + "/arc-a/entities/child/parents",
                token=token,
            )
            assert status == 403, token
            assert forbidden["code"] == "forbidden"
        status, allowed_restricted = _request(
            base + "/arc-a/entities/child/parents",
            token=restricted_reader,
        )
        assert status == 200
        status, denied_restricted = _request(
            base + "/arc-b/entities/child/parents",
            token=restricted_reader,
        )
        assert status == 403
        assert denied_restricted["code"] == "forbidden"

        # Non-GET methods -> 405 (even with read token).
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            for token in (reader, info.token):
                status, problem = _request(
                    base + "/arc-a/entities/child/parents",
                    method=method,
                    token=token,
                    payload={},
                )
                assert status == 405, (method, token, problem)
                assert problem["code"] == "method_not_allowed"
    finally:
        runtime.stop()
