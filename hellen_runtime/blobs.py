"""Runtime blob API service over IBlobStore."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping

from hellen_storage.psi.contracts.alpha import (
    BlobRef,
    IBlobStore,
    validate_media_type,
    validate_sha256,
)
from hellen_storage.psi.contracts.delta import BlobError, BlobIntegrityError, BlobQuotaError

MAX_BLOB_BYTES = 10 * 1024 * 1024
BLOB_FIELDS = frozenset({"media_type", "data_base64"})


class BlobApiError(Exception):
    code = "bad_request"
    http_status = 400

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.http_status = status

    def to_problem(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


class BlobService:
    def __init__(self, store: IBlobStore, *, max_bytes: int = MAX_BLOB_BYTES) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self._store = store
        self._max_bytes = max_bytes

    async def put(self, payload: Mapping[str, object]) -> dict[str, object]:
        if not isinstance(payload, dict):
            raise BlobApiError("blob body must be an object")
        unknown = set(payload) - BLOB_FIELDS
        if unknown:
            raise BlobApiError(f"unknown blob fields: {sorted(unknown)}")
        media_type = payload.get("media_type")
        data_base64 = payload.get("data_base64")
        if not isinstance(media_type, str) or not media_type.strip():
            raise BlobApiError("media_type is required")
        if not isinstance(data_base64, str):
            raise BlobApiError("data_base64 is required")
        try:
            validate_media_type(media_type)
        except ValueError as error:
            raise BlobApiError(str(error)) from error
        try:
            data = base64.b64decode(data_base64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise BlobApiError("data_base64 is not valid base64") from error
        if len(data) > self._max_bytes:
            raise BlobApiError(
                f"blob size {len(data)} exceeds limit {self._max_bytes}",
                code="blob_too_large",
                status=413,
            )
        try:
            ref = await self._store.put(data, media_type)
        except BlobQuotaError as error:
            raise BlobApiError(str(error), code="blob_too_large", status=413) from error
        except BlobIntegrityError as error:
            raise BlobApiError(str(error), code="blob_conflict", status=409) from error
        except (BlobError, ValueError) as error:
            raise BlobApiError(str(error)) from error
        return _blob_payload(ref)

    async def meta(self, sha256: str) -> dict[str, object]:
        key = _validate_sha(sha256)
        try:
            ref = await self._store.stat(key)
        except BlobIntegrityError as error:
            raise BlobApiError(str(error), code="blob_integrity_error", status=409) from error
        except (BlobError, ValueError) as error:
            raise BlobApiError(str(error)) from error
        if ref is None:
            raise BlobApiError(f"blob {key!r} not found", code="not_found", status=404)
        return _blob_payload(ref)

    async def get(self, sha256: str) -> tuple[BlobRef, bytes]:
        key = _validate_sha(sha256)
        try:
            ref = await self._store.stat(key)
            if ref is None:
                raise BlobApiError(f"blob {key!r} not found", code="not_found", status=404)
            data = await self._store.get(key)
        except BlobApiError:
            raise
        except BlobIntegrityError as error:
            raise BlobApiError(str(error), code="blob_integrity_error", status=409) from error
        except (BlobError, ValueError) as error:
            raise BlobApiError(str(error)) from error
        if data is None:
            raise BlobApiError(f"blob {key!r} not found", code="not_found", status=404)
        return ref, bytes(data)


def _validate_sha(sha256: str) -> str:
    try:
        return validate_sha256(sha256)
    except ValueError as error:
        raise BlobApiError(str(error)) from error


def _blob_payload(ref: BlobRef) -> dict[str, object]:
    return {"sha256": ref.sha256, "media_type": ref.media_type, "size": ref.size}


__all__ = ["BLOB_FIELDS", "BlobApiError", "BlobService", "MAX_BLOB_BYTES"]
