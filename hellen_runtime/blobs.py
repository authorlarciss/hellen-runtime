"""Runtime blob API service over IBlobStore."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping, Sequence

from hellen_storage.psi.contracts.alpha import (
    BlobRef,
    IBlobStore,
    validate_media_type,
    validate_sha256,
)
from hellen_storage.psi.contracts.delta import BlobError, BlobIntegrityError, BlobQuotaError

MAX_BLOB_BYTES = 10 * 1024 * 1024
BLOB_FIELDS = frozenset({"media_type", "data_base64"})
BLOB_GC_FIELDS = frozenset({"protected_hashes", "dry_run"})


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

    async def stats(self) -> dict[str, object]:
        try:
            stats = await self._store.stats()
        except BlobIntegrityError as error:
            raise BlobApiError(
                str(error),
                code="blob_integrity_error",
                status=409,
            ) from error
        except (BlobError, ValueError) as error:
            raise BlobApiError(str(error)) from error
        return {
            "count": stats.count,
            "total_bytes": stats.total_bytes,
            "limits": {
                "max_blob_size": stats.max_blob_size,
                "max_total_size": stats.max_total_size,
                "max_blobs": stats.max_blobs,
            },
        }

    def parse_gc_payload(self, payload: Mapping[str, object]) -> tuple[tuple[str, ...], bool]:
        if not isinstance(payload, Mapping):
            raise BlobApiError("blob gc body must be an object")
        unknown = set(payload) - BLOB_GC_FIELDS
        if unknown:
            raise BlobApiError(f"unknown blob gc fields: {sorted(unknown)}")
        raw_protected = payload.get("protected_hashes", ())
        if raw_protected is None:
            raw_protected = ()
        if isinstance(raw_protected, str | bytes | bytearray) or not isinstance(
            raw_protected,
            Sequence,
        ):
            raise BlobApiError("protected_hashes must be a list of sha256 strings")
        protected: list[str] = []
        seen: set[str] = set()
        for item in raw_protected:
            if not isinstance(item, str):
                raise BlobApiError("protected_hashes must be a list of sha256 strings")
            try:
                key = validate_sha256(item)
            except ValueError as error:
                raise BlobApiError(f"invalid protected hash: {error}") from error
            if key not in seen:
                protected.append(key)
                seen.add(key)
        raw_dry_run = payload.get("dry_run", True)
        if not isinstance(raw_dry_run, bool):
            raise BlobApiError("dry_run must be bool")
        return tuple(protected), raw_dry_run

    async def gc(self, payload: Mapping[str, object]) -> dict[str, object]:
        protected_hashes, dry_run = self.parse_gc_payload(payload)
        return await self.gc_with_hashes(protected_hashes, dry_run=dry_run)

    async def gc_with_hashes(
        self,
        protected_hashes: Sequence[str],
        *,
        dry_run: bool = True,
    ) -> dict[str, object]:
        if not isinstance(dry_run, bool):
            raise BlobApiError("dry_run must be bool")
        validated: list[str] = []
        for item in protected_hashes:
            if not isinstance(item, str):
                raise BlobApiError("protected_hashes must be a list of sha256 strings")
            try:
                validated.append(validate_sha256(item))
            except ValueError as error:
                raise BlobApiError(f"invalid protected hash: {error}") from error
        try:
            report = await self._store.gc(validated, dry_run=dry_run)
        except BlobIntegrityError as error:
            raise BlobApiError(
                str(error),
                code="blob_integrity_error",
                status=409,
            ) from error
        except (BlobError, ValueError) as error:
            raise BlobApiError(str(error)) from error
        return {
            "scanned": report.scanned,
            "deleted": report.deleted,
            "skipped": report.skipped,
            "bytes_freed": report.bytes_freed,
            "dry_run": report.dry_run,
            "candidates": report.candidates,
        }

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


__all__ = [
    "BLOB_FIELDS",
    "BLOB_GC_FIELDS",
    "BlobApiError",
    "BlobService",
    "MAX_BLOB_BYTES",
]
