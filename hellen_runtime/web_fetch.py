"""Opt-in runtime WebFetchTool configuration and safe metadata."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from hellen_harness.psi.contracts.beta import WebFetchTool

DEFAULT_WEB_MAX_BYTES = 200_000
DEFAULT_WEB_TIMEOUT = 30.0


class WebFetchConfigError(ValueError):
    """Invalid web.fetch runtime configuration."""


def parse_web_hosts(raw: object, *, name: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",")]
        allow_empty_parts = True
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        parts = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise WebFetchConfigError(f"web.fetch {name} must contain non-empty strings")
            parts.append(item.strip())
        allow_empty_parts = False
    else:
        raise WebFetchConfigError(f"web.fetch {name} must be a comma-list or string list")
    hosts: list[str] = []
    for part in parts:
        if not part:
            if allow_empty_parts:
                continue
            raise WebFetchConfigError(f"web.fetch {name} must contain non-empty strings")
        value = part.strip().lower().rstrip(".")
        if not value or any(ch.isspace() for ch in value) or "/" in value or "://" in value:
            raise WebFetchConfigError(f"web.fetch {name} contains invalid host {part!r}")
        if value not in hosts:
            hosts.append(value)
    return tuple(hosts)


def parse_web_max_bytes(value: object, *, name: str = "web max_bytes") -> int:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise WebFetchConfigError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except ValueError as error:
        raise WebFetchConfigError(f"{name} must be a positive integer") from error
    if number < 1:
        raise WebFetchConfigError(f"{name} must be a positive integer")
    return number


def parse_web_timeout(value: object, *, name: str = "web timeout") -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise WebFetchConfigError(f"{name} must be a positive finite number")
    try:
        number = float(value)
    except ValueError as error:
        raise WebFetchConfigError(f"{name} must be a positive finite number") from error
    if not math.isfinite(number) or number <= 0:
        raise WebFetchConfigError(f"{name} must be a positive finite number")
    return number


@dataclass(frozen=True, slots=True)
class WebFetchConfig:
    enabled: bool = False
    allowed_hosts: tuple[str, ...] = ()
    blocked_hosts: tuple[str, ...] = ()
    max_bytes: int = DEFAULT_WEB_MAX_BYTES
    timeout: float = DEFAULT_WEB_TIMEOUT

    def make_tool(self) -> WebFetchTool | None:
        if not self.enabled:
            return None
        return WebFetchTool(
            timeout_s=self.timeout,
            max_bytes=self.max_bytes,
            allowed_hosts=self.allowed_hosts or None,
            blocked_hosts=self.blocked_hosts or None,
        )

    def metadata(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "allowed_hosts": list(self.allowed_hosts),
            "blocked_hosts": list(self.blocked_hosts),
            "max_bytes": self.max_bytes,
            "timeout": self.timeout,
            "approval_policy": "allowlist_first",
            "empty_allowlist_requires_approval": True,
            "ssrf_protection": True,
        }


__all__ = [
    "DEFAULT_WEB_MAX_BYTES",
    "DEFAULT_WEB_TIMEOUT",
    "WebFetchConfig",
    "WebFetchConfigError",
    "parse_web_hosts",
    "parse_web_max_bytes",
    "parse_web_timeout",
]
