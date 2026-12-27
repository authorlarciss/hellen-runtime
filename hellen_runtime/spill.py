"""Private blob-backed spill sink for truncated tool results."""

from __future__ import annotations

import json
from typing import Any

from hellen_harness.psi.contracts.alpha import ToolResult
from hellen_storage.psi.contracts.alpha import BlobRef, IBlobStore

SPILL_MEDIA_TYPE = "application/json"


def spill_metadata(
    *,
    enabled: bool,
    max_result_tokens: int | None,
) -> dict[str, object]:
    return {
        "enabled": enabled,
        "storage": "blob_store",
        "private": True,
        "media_type": SPILL_MEDIA_TYPE,
        "max_result_tokens": max_result_tokens,
        "error_fallback": "spill_failed",
        "content_addressed": True,
    }


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)
    return value


def tool_result_artifact_payload(result: ToolResult) -> dict[str, object]:
    return {
        "call_id": result.call_id,
        "name": result.name,
        "ok": result.ok,
        "output": _json_safe(result.output),
        "error": result.error,
        "status": result.status.value,
        "error_code": result.error_code,
    }


def serialize_tool_result(result: ToolResult) -> bytes:
    payload = tool_result_artifact_payload(result)
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _blob_ref_dict(ref: BlobRef) -> dict[str, object]:
    return {
        "sha256": ref.sha256,
        "media_type": ref.media_type,
        "size": ref.size,
    }


class RuntimeSpillSink:
    """Store full ToolResult JSON in private blob storage and return BlobRef dict."""

    def __init__(self, blob_store: IBlobStore) -> None:
        if blob_store is None:
            raise ValueError("runtime spill sink requires blob_store")
        self._blob_store = blob_store

    @property
    def blob_store(self) -> IBlobStore:
        return self._blob_store

    async def spill(self, result: ToolResult) -> dict[str, object]:
        data = serialize_tool_result(result)
        ref = await self._blob_store.put(data, SPILL_MEDIA_TYPE)
        return _blob_ref_dict(ref)

    async def __call__(self, result: ToolResult) -> dict[str, object]:
        return await self.spill(result)


class BlobSpillSink(RuntimeSpillSink):
    """Compatibility alias for runtime blob spill sink."""


__all__ = [
    "BlobSpillSink",
    "RuntimeSpillSink",
    "SPILL_MEDIA_TYPE",
    "serialize_tool_result",
    "spill_metadata",
    "tool_result_artifact_payload",
]
