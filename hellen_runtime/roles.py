"""Roles API: canonical role fields over AgentRuntime.list_roles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hellen_axis.psi.contracts.alpha import Entity
from hellen_harness.beta.public.identity import archive_policy_from_entity
from hellen_harness.psi.contracts.alpha import ArchiveAccessPolicy, RoleSpec
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.psi.contracts.iota import facet_to_data


class RoleApiError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


class RoleNotFoundError(RoleApiError):
    code = "role_not_found"
    http_status = 404


class RoleServiceApi:
    """Serialize and write role entities for runtime UI/API."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime

    async def list_roles(self) -> list[dict[str, object]]:
        return [_role_payload(role) for role in await self._runtime.list_roles()]

    async def get_role(self, role_id: str) -> dict[str, object]:
        for entity in await self._runtime.list_roles():
            if str(entity.id) == role_id:
                return _role_payload(entity)
        raise RoleNotFoundError(f"role {role_id!r} not found")

    async def create(self, payload: dict[str, object]) -> dict[str, object]:
        policy = (
            _parse_archive_policy(payload["archive_policy"])
            if "archive_policy" in payload
            else None
        )
        spec = _role_spec(payload, path_id=None, archive_policy=policy)
        entity = await self._runtime.put_role(spec)
        return _role_payload(entity)

    async def update(self, role_id: str, payload: dict[str, object]) -> dict[str, object]:
        if "archive_policy" in payload:
            policy = _parse_archive_policy(payload["archive_policy"])
        else:
            existing = next(
                (
                    entity
                    for entity in await self._runtime.list_roles()
                    if str(entity.id) == role_id
                ),
                None,
            )
            if existing is None:
                policy = None
            else:
                try:
                    policy = archive_policy_from_entity(existing)
                except ValueError as error:
                    raise RoleApiError(f"invalid existing role archive_policy: {error}") from error
        spec = _role_spec(payload, path_id=role_id, archive_policy=policy)
        entity = await self._runtime.put_role(spec)
        return _role_payload(entity)


ROLE_FIELDS = frozenset(
    {
        "id",
        "model",
        "tools",
        "max_depth",
        "interrupt",
        "budget_turns",
        "budget_tokens",
        "persona",
        "cwd",
        "role_version",
        "extends",
        "archive_policy",
    }
)


def _parse_archive_policy(value: object) -> ArchiveAccessPolicy | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise RoleApiError("archive_policy must be an object or null")
    try:
        return ArchiveAccessPolicy.from_dict(value)
    except (TypeError, ValueError) as error:
        raise RoleApiError(f"invalid archive_policy: {error}") from error


def _role_spec(
    payload: dict[str, object],
    *,
    path_id: str | None,
    archive_policy: ArchiveAccessPolicy | None = None,
) -> RoleSpec:
    if not isinstance(payload, dict):
        raise RoleApiError("role body must be an object")
    unknown = set(payload) - ROLE_FIELDS
    if unknown:
        raise RoleApiError(f"unknown role fields: {sorted(unknown)}")
    if path_id is not None:
        body_id = payload.get("id")
        if body_id is not None and body_id != path_id:
            raise RoleApiError("role id mismatch", code="id_mismatch")
        role_id = path_id
    else:
        raw_id = payload.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise RoleApiError("id must be a non-empty string")
        role_id = raw_id
    if not role_id.strip():
        raise RoleApiError("id must be a non-empty string")
    raw_model = payload.get("model")
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise RoleApiError("model must be a non-empty string")
    tools = _tools(payload.get("tools", ()))
    max_depth = _non_negative_int(payload.get("max_depth", 0), "max_depth")
    interrupt = payload.get("interrupt", True)
    if not isinstance(interrupt, bool):
        raise RoleApiError("interrupt must be a boolean")
    budget_turns = _optional_positive_int(payload.get("budget_turns"), "budget_turns")
    budget_tokens = _optional_positive_int(payload.get("budget_tokens"), "budget_tokens")
    persona = _string(payload.get("persona", ""), "persona")
    cwd = _string(payload.get("cwd", ""), "cwd")
    role_version = payload.get("role_version", "1")
    if not isinstance(role_version, str) or not role_version.strip():
        raise RoleApiError("role_version must be a non-empty string")
    extends = payload.get("extends")
    if extends is not None and not isinstance(extends, str):
        raise RoleApiError("extends must be a string or null")
    try:
        return RoleSpec(
            id=role_id,
            model=raw_model,
            tools=tools,
            max_depth=max_depth,
            interrupt=interrupt,
            budget_turns=budget_turns,
            budget_tokens=budget_tokens,
            persona=persona,
            cwd=cwd,
            role_version=role_version,
            extends=extends,
            archive_policy=archive_policy,
        )
    except (TypeError, ValueError) as error:
        raise RoleApiError(str(error)) from error


def _tools(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise RoleApiError("tools must be a list of strings")
    tools: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise RoleApiError("tools must contain non-empty strings")
        tools.append(item)
    return tuple(tools)


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RoleApiError(f"{name} must be a non-negative integer")
    return value


def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RoleApiError(f"{name} must be a positive integer or null")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise RoleApiError(f"{name} must be a string")
    return value


def _role_payload(entity: Entity) -> dict[str, object]:
    facets = entity.facets
    return {
        "id": str(entity.id),
        "role_id": str(entity.id),
        "kind": _enum_value(entity.kind),
        "address": str(entity.address),
        "rev": entity.rev,
        "capabilities": sorted(_enum_value(item) for item in entity.capabilities),
        "facets": {
            axis: [facet_to_data(value) for value in values] for axis, values in facets.items()
        },
        "model": _text(facets, "model"),
        "tools": _categoricals(facets, "tool"),
        "max_depth": _integer(facets, "max_depth"),
        "interrupt": _bool(facets, "interrupt"),
        "budget_turns": _integer(facets, "budget_turns"),
        "budget_tokens": _integer(facets, "budget_tokens"),
        "persona": _text(facets, "persona"),
        "cwd": _text(facets, "cwd"),
        "role_version": _text(facets, "role_version"),
        "extends": _text(facets, "extends"),
        "archive_policy": _policy_payload(entity),
    }


def _policy_payload(entity: Entity) -> dict[str, object] | None:
    try:
        policy = archive_policy_from_entity(entity)
    except ValueError:
        return None
    return policy.to_dict() if policy is not None else None


def _enum_value(value: object) -> str:
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _text(facets: Mapping[str, Sequence[object]], axis: str) -> str | None:
    for value in facets.get(axis, ()):
        if _enum_value(getattr(value, "kind", "")) == "text":
            return _enum_value(getattr(value, "value", ""))
    return None


def _categoricals(facets: Mapping[str, Sequence[object]], axis: str) -> list[str]:
    values: list[str] = []
    for value in facets.get(axis, ()):
        if _enum_value(getattr(value, "kind", "")) == "categorical":
            values.append(_enum_value(getattr(value, "value", "")))
    return values


def _integer(facets: Mapping[str, Sequence[object]], axis: str) -> int | None:
    for value in facets.get(axis, ()):
        if _enum_value(getattr(value, "kind", "")) == "measurable":
            raw = getattr(value, "value", None)
            if isinstance(raw, int | float) and not isinstance(raw, bool):
                return int(raw)
    return None


def _bool(facets: Mapping[str, Sequence[object]], axis: str) -> bool | None:
    values = _categoricals(facets, axis)
    if not values:
        return None
    return values[0] == "true"


__all__ = ["ROLE_FIELDS", "RoleApiError", "RoleNotFoundError", "RoleServiceApi"]
