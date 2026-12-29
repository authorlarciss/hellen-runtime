"""tau: cross-archive entity graph parents/children with allowlist gating."""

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
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import (
    Entity,
    EntityId,
    Kind,
    Provenance,
    ReferenceValue,
    TextValue,
)

from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_ARCHIVE_WRITE,
    SCOPE_SESSIONS_READ,
    ClientToken,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
SESSION_KIND = "hellen.session.session"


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


async def _seed(
    runtime: Runtime,
    *,
    archive_id: str,
    entity_id: str,
    parents: tuple[tuple[str, str | None], ...] = (),
    deleted: bool = False,
) -> None:
    facets: dict[str, tuple[Any, ...]] = {
        "hellen.session.session_cwd": (TextValue(value=f"/cross/{entity_id}"),)
    }
    if parents:
        facets["core.parent"] = tuple(
            ReferenceValue(target=EntityId(parent), archive_id=parent_archive)
            for parent, parent_archive in parents
        )
    entity = Entity(
        id=EntityId(entity_id),
        kind=Kind(SESSION_KIND),
        provenance=Provenance(actor=Actor.USER, source="cross-test", at=NOW),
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


def _uri(archive_id: str, entity_id: str, kind: str = SESSION_KIND) -> str:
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


async def _graph(
    info: Any,
    token: str,
    archive_id: str,
    entity_id: str,
    *,
    alias: bool = False,
) -> tuple[int, dict[str, Any]]:
    suffix = "graph" if alias else "parents"
    return _request(
        info.api_url + f"/api/v1/archives/{archive_id}/entities/{entity_id}/{suffix}",
        token=token,
    )


async def test_cross_archive_graph_parents_children_same_id_allowlist_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    secret = "graph-cross-secret-env"
    monkeypatch.setenv("HELLEN_MODEL_API_KEY", secret)
    reader_all = "reader-all"
    reader_ab = "reader-ab"
    reader_a = "reader-a"
    reader_b = "reader-b"
    writer = "writer"
    sessions = "sessions"
    runtime = Runtime(
        tmp_path / "data",
        client_tokens={
            reader_all: ClientToken(
                "ra",
                "user:ra",
                frozenset({SCOPE_ARCHIVE_READ}),
            ),
            reader_ab: ClientToken(
                "rab",
                "user:rab",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a", "arc-b"}),
            ),
            reader_a: ClientToken(
                "ra1",
                "user:ra1",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-a"}),
            ),
            reader_b: ClientToken(
                "rb1",
                "user:rb1",
                frozenset({SCOPE_ARCHIVE_READ}),
                archive_ids=frozenset({"arc-b"}),
            ),
            writer: ClientToken(
                "wr",
                "user:wr",
                frozenset({SCOPE_ARCHIVE_WRITE}),
            ),
            sessions: ClientToken(
                "ss",
                "user:ss",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        # Cross-archive parent: arc-b child c-b -> arc-a parent p-a.
        await _seed(runtime, archive_id="arc-a", entity_id="p-a")
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="c-b",
            parents=(("p-a", "arc-a"),),
        )
        # Multi parents same + cross: arc-a multi -> root-a (None=current), root-b (arc-b).
        await _seed(runtime, archive_id="arc-a", entity_id="root-a")
        await _seed(runtime, archive_id="arc-b", entity_id="root-b")
        await _seed(
            runtime,
            archive_id="arc-a",
            entity_id="multi",
            parents=(("root-a", None), ("root-b", "arc-b")),
        )
        # Same raw ids across archives with cross child.
        await _seed(runtime, archive_id="arc-a", entity_id="same-root")
        await _seed(runtime, archive_id="arc-b", entity_id="same-root")
        await _seed(
            runtime,
            archive_id="arc-a",
            entity_id="same-child-a",
            parents=(("same-root", None),),
        )
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="same-child-b",
            parents=(("same-root", "arc-a"),),
        )
        # Deleted parent, missing parent, deleted child, cross cycle.
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="del-parent",
            deleted=True,
        )
        await _seed(
            runtime,
            archive_id="arc-a",
            entity_id="child-del-parent",
            parents=(("del-parent", "arc-b"),),
        )
        await _seed(runtime, archive_id="arc-b", entity_id="ghost-parent")
        await _seed(
            runtime,
            archive_id="arc-a",
            entity_id="child-ghost",
            parents=(("ghost-parent", "arc-b"),),
        )
        storage: Any = runtime.archive_storage
        assert storage is not None
        assert await storage.delete(
            EntityId("ghost-parent"),
            archive_id="arc-b",
        )
        await _seed(runtime, archive_id="arc-a", entity_id="p-del-child")
        await _seed(
            runtime,
            archive_id="arc-b",
            entity_id="del-child",
            parents=(("p-del-child", "arc-a"),),
            deleted=True,
        )
        await _seed(runtime, archive_id="arc-a", entity_id="cyc-a")
        await _seed(runtime, archive_id="arc-b", entity_id="cyc-b")
        cyc_a = await storage.get(EntityId("cyc-a"), archive_id="arc-a")
        cyc_b = await storage.get(EntityId("cyc-b"), archive_id="arc-b")
        assert cyc_a is not None and cyc_b is not None
        errors = await storage.upsert(
            replace(
                cyc_a,
                facets={
                    **cyc_a.facets,
                    "core.parent": (
                        ReferenceValue(
                            target=EntityId("cyc-b"),
                            archive_id="arc-b",
                        ),
                    ),
                },
            )
        )
        assert not errors, errors
        errors = await storage.upsert(
            replace(
                cyc_b,
                facets={
                    **cyc_b.facets,
                    "core.parent": (
                        ReferenceValue(
                            target=EntityId("cyc-a"),
                            archive_id="arc-a",
                        ),
                    ),
                },
            )
        )
        assert not errors, errors

        # Cross parent appears with canonical archive ref (both /parents and /graph).
        for alias in (False, True):
            status, graph = await _graph(
                info,
                reader_all,
                "arc-b",
                "c-b",
                alias=alias,
            )
            assert status == 200
            assert graph["archive_id"] == "arc-b"
            assert graph["entity_id"] == "c-b"
            assert graph["parents"] == [
                {
                    "id": "p-a",
                    "kind": SESSION_KIND,
                    "archive_id": "arc-a",
                    "object_ref": _uri("arc-a", "p-a"),
                    "ref": _uri("arc-a", "p-a"),
                }
            ]
            assert graph["parent_count"] == 1
            assert graph["children"] == []
            assert graph["children_count"] == 0
            _assert_no_internal(graph["entity"])
            for parent in graph["parents"]:
                _assert_no_internal(parent)
            assert secret not in json.dumps(graph)

        # Cross child appears in parent archive with safe entity payload from source archive.
        status, children = await _graph(info, reader_all, "arc-a", "p-a")
        assert status == 200
        assert children["parents"] == []
        assert [child["id"] for child in children["children"]] == ["c-b"]
        child_payload = children["children"][0]
        assert child_payload["archive_id"] == "arc-b"
        assert child_payload["kind"] == SESSION_KIND
        assert child_payload["object_ref"] == _uri("arc-b", "c-b")
        assert child_payload["ref"] == _uri("arc-b", "c-b")
        _assert_no_internal(child_payload)
        assert secret not in json.dumps(children)

        # Multi-parent same + cross shows both with correct archive ids.
        status, multi = await _graph(info, reader_all, "arc-a", "multi")
        assert status == 200
        assert [(p["archive_id"], p["id"]) for p in multi["parents"]] == [
            ("arc-a", "root-a"),
            ("arc-b", "root-b"),
        ]
        assert [p["object_ref"] for p in multi["parents"]] == [
            _uri("arc-a", "root-a"),
            _uri("arc-b", "root-b"),
        ]
        assert multi["parent_count"] == 2

        # Allowlist: multi target arc-a with only arc-a allowed drops cross root-b.
        status, multi_a = await _graph(info, reader_a, "arc-a", "multi")
        assert status == 200
        assert [(p["archive_id"], p["id"]) for p in multi_a["parents"]] == [("arc-a", "root-a")]
        assert multi_a["parent_count"] == 1
        assert "root-b" not in json.dumps(multi_a["parents"])
        assert "arc-b" not in json.dumps(multi_a["parents"])
        # Both allowed includes both.
        status, multi_ab = await _graph(info, reader_ab, "arc-a", "multi")
        assert status == 200
        assert [p["id"] for p in multi_ab["parents"]] == ["root-a", "root-b"]

        # Cross child omitted when source archive not allowed.
        status, p_a_restricted = await _graph(info, reader_a, "arc-a", "p-a")
        assert status == 200
        assert p_a_restricted["children"] == []
        assert p_a_restricted["children_count"] == 0
        assert "c-b" not in json.dumps(p_a_restricted["children"])
        assert "arc-b" not in json.dumps(p_a_restricted["children"])
        assert "arc-b" not in json.dumps(p_a_restricted)
        status, p_a_allowed = await _graph(info, reader_ab, "arc-a", "p-a")
        assert status == 200
        assert [c["id"] for c in p_a_allowed["children"]] == ["c-b"]

        # Cross parent omitted when parent archive not allowed.
        status, c_b_restricted = await _graph(info, reader_b, "arc-b", "c-b")
        assert status == 200
        assert c_b_restricted["parents"] == []
        assert c_b_restricted["parent_count"] == 0
        assert "p-a" not in json.dumps(c_b_restricted["parents"])
        assert "arc-a" not in json.dumps(c_b_restricted["parents"])
        assert "arc-a" not in json.dumps(c_b_restricted)
        assert "p-a" not in json.dumps(c_b_restricted)
        status, c_b_allowed = await _graph(info, reader_ab, "arc-b", "c-b")
        assert status == 200
        assert [p["id"] for p in c_b_allowed["parents"]] == ["p-a"]

        # Target archive itself not in allowlist -> 403, no leak.
        for token, archive_id, entity_id in (
            (reader_a, "arc-b", "c-b"),
            (reader_b, "arc-a", "p-a"),
        ):
            status, forbidden = await _graph(
                info,
                token,
                archive_id,
                entity_id,
            )
            assert status == 403
            assert forbidden["code"] == "forbidden"
            assert "forbidden" in json.dumps(forbidden).lower()

        # Same raw id across archives: children distinguish archive + canonical URI.
        status, same_children = await _graph(info, reader_all, "arc-a", "same-root")
        assert status == 200
        assert [(c["archive_id"], c["id"]) for c in same_children["children"]] == [
            ("arc-a", "same-child-a"),
            ("arc-b", "same-child-b"),
        ]
        assert [c["object_ref"] for c in same_children["children"]] == [
            _uri("arc-a", "same-child-a"),
            _uri("arc-b", "same-child-b"),
        ]
        status, same_a_restricted = await _graph(
            info,
            reader_a,
            "arc-a",
            "same-root",
        )
        assert status == 200
        assert [c["id"] for c in same_a_restricted["children"]] == ["same-child-a"]

        # Missing/deleted parents and deleted children are skipped safely.
        status, del_parent = await _graph(
            info,
            reader_all,
            "arc-a",
            "child-del-parent",
        )
        assert status == 200
        assert del_parent["parents"] == []
        assert "hellen.unknown" not in json.dumps(del_parent["parents"])
        status, ghost_parent = await _graph(
            info,
            reader_all,
            "arc-a",
            "child-ghost",
        )
        assert status == 200
        assert ghost_parent["parents"] == []
        status, p_del_child = await _graph(
            info,
            reader_all,
            "arc-a",
            "p-del-child",
        )
        assert status == 200
        assert p_del_child["children"] == []
        status, deleted_target = await _graph(
            info,
            reader_all,
            "arc-b",
            "del-child",
        )
        assert status == 404
        assert deleted_target["code"] == "entity_not_found"

        # Cross-archive cycle: direct parents/children only, no recursive traversal.
        status, cyc = await _graph(info, reader_all, "arc-a", "cyc-a")
        assert status == 200
        assert [p["id"] for p in cyc["parents"]] == ["cyc-b"]
        assert [c["id"] for c in cyc["children"]] == ["cyc-b"]
        assert cyc["parent_count"] == 1
        assert cyc["children_count"] == 1

        # Scope enforcement unchanged.
        for token in (writer, sessions):
            status, forbidden = await _graph(info, token, "arc-a", "multi")
            assert status == 403
            assert forbidden["code"] == "forbidden"
    finally:
        runtime.stop()
