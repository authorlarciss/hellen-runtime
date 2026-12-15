"""Roles API: canonical role fields over AgentRuntime.list_roles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hellen_axis.psi.contracts.alpha import Entity
from hellen_harness.psi.core import AgentRuntime
from hellen_storage.psi.contracts.iota import facet_to_data


class RoleServiceApi:
    """Serialize role entities for runtime UI/API."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime

    async def list_roles(self) -> list[dict[str, object]]:
        return [_role_payload(role) for role in await self._runtime.list_roles()]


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
    }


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


__all__ = ["RoleServiceApi"]
