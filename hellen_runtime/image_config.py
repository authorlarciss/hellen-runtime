"""Optional Forge image backend configuration (env + explicit overrides)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from hellen_harness.psi.contracts.alpha import ImageBackend
from hellen_harness.psi.contracts.delta import AgentResolver

DEFAULT_IMAGE_TIMEOUT = 60.0


@dataclass(frozen=True, slots=True)
class ImageConfig:
    url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    timeout: float = DEFAULT_IMAGE_TIMEOUT

    @property
    def configured(self) -> bool:
        return bool(self.url)

    @classmethod
    def from_sources(
        cls,
        env: Mapping[str, str],
        *,
        image_url: str | None = None,
        image_api_key: str | None = None,
        image_timeout: float | None = None,
    ) -> ImageConfig:
        raw_url = image_url if image_url is not None else env.get("HELLEN_IMAGE_URL")
        url = _optional_text(raw_url)
        if url is not None:
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("image url must be an http(s) URL")
            if parsed.query or parsed.fragment:
                raise ValueError("image url must not contain query/fragment")
        raw_key = image_api_key if image_api_key is not None else env.get("HELLEN_IMAGE_API_KEY")
        api_key = _optional_text(raw_key)
        raw_timeout = (
            image_timeout if image_timeout is not None else env.get("HELLEN_IMAGE_TIMEOUT")
        )
        timeout = _positive_float(raw_timeout)
        return cls(url=url, api_key=api_key, timeout=timeout)

    def make_backend(self) -> ImageBackend:
        if not self.configured:
            raise ValueError("image backend requires image url")
        assert self.url is not None
        return AgentResolver().make_forge_image_backend(
            self.url,
            self.timeout,
            api_key=self.api_key,
        )


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    stripped = value.strip()
    return stripped if stripped else None


def _positive_float(value: object) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_IMAGE_TIMEOUT
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError("image timeout must be a positive number")
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError("image timeout must be a positive number") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError("image timeout must be a positive number")
    return number


__all__ = ["DEFAULT_IMAGE_TIMEOUT", "ImageConfig"]
