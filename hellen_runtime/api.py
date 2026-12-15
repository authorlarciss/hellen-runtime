"""Минимальный runtime HTTP API на runtime event loop."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
from dataclasses import asdict
from urllib.parse import parse_qs, urlparse

from hellen_runtime.lease import LeaseError, SessionLease, SessionLeaseManager

API_VERSION = "1"
API_HEADER = "X-Hellen-Api"
MAX_REQUEST_BYTES = 64 * 1024


class RuntimeApi:
    """HTTP API runtime: health, capabilities и session lease."""

    def __init__(
        self,
        leases: SessionLeaseManager,
        *,
        token: str,
        instance_id: str,
        capabilities: tuple[str, ...],
    ) -> None:
        self._leases = leases
        self._token = token
        self._instance_id = instance_id
        self._capabilities = capabilities
        self._server: asyncio.Server | None = None
        self.port: int | None = None

    async def start(self, host: str) -> int:
        self._server = await asyncio.start_server(self._handle, host, 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            self.port = None

    # --- HTTP plumbing -------------------------------------------------
    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            request = await self._read_request(reader)
            if request is None:
                await self._write_json(writer, 400, {"code": "bad_request"})
                return
            method, path, query, headers, body = request
            status, payload = await self._route(method, path, query, headers, body)
        except Exception:
            status, payload = 500, {"code": "internal_error"}
        try:
            await self._write_json(writer, status, payload)
        except (ConnectionError, BrokenPipeError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError, BrokenPipeError):
                await writer.wait_closed()

    async def _read_request(
        self,
        reader: asyncio.StreamReader,
    ) -> tuple[str, str, dict[str, list[str]], dict[str, str], bytes] | None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            return None
        lines = head.decode("latin-1").split("\r\n")
        if not lines or len(lines[0].split()) < 2:
            return None
        parts = lines[0].split()
        method, target = parts[0], parts[1]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            if ":" not in line:
                return None
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length", "0"))
        if length < 0 or length > MAX_REQUEST_BYTES:
            return None
        body = await reader.readexactly(length) if length else b""
        parsed = urlparse(target)
        return method, parsed.path, parse_qs(parsed.query), headers, body

    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, object],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        reason = {
            200: "OK",
            201: "Created",
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
            409: "Conflict",
            500: "Internal Server Error",
        }.get(status, "Error")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"{API_HEADER}: {API_VERSION}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(head + body)
        await writer.drain()

    # --- routing -------------------------------------------------------
    async def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, dict[str, object]]:
        if path == "/health":
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            return 200, {
                "status": "ok",
                "instance_id": self._instance_id,
                "api_version": API_VERSION,
                "ready": True,
            }

        if not path.startswith("/api/v1/"):
            return 404, {"code": "not_found"}
        auth_error = self._check_auth(headers)
        if auth_error is not None:
            return auth_error
        version_error = self._check_version(headers)
        if version_error is not None:
            return version_error

        if path == "/api/v1/capabilities":
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            return 200, {
                "api_version": API_VERSION,
                "instance_id": self._instance_id,
                "capabilities": list(self._capabilities),
            }

        if path == "/api/v1/sessions" or path.startswith("/api/v1/sessions/"):
            return await self._route_sessions(method, path, query, body)

        return 404, {"code": "not_found"}

    def _check_auth(self, headers: dict[str, str]) -> tuple[int, dict[str, object]] | None:
        value = headers.get("authorization", "")
        if not value.startswith("Bearer "):
            return 401, {"code": "unauthorized", "message": "Bearer token required"}
        token = value[7:]
        if not hmac.compare_digest(token, self._token):
            return 401, {"code": "unauthorized", "message": "invalid token"}
        return None

    def _check_version(self, headers: dict[str, str]) -> tuple[int, dict[str, object]] | None:
        value = headers.get(API_HEADER.lower())
        if value != API_VERSION:
            return 400, {
                "code": "unsupported_api_version",
                "message": f"{API_HEADER}: {API_VERSION} required",
            }
        return None

    async def _route_sessions(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
    ) -> tuple[int, dict[str, object]]:
        parts = [part for part in path.split("/") if part]
        # /api/v1/sessions/{session_id}[/lease[/heartbeat]]
        if len(parts) < 4 or parts[2] != "sessions":
            return 404, {"code": "not_found"}
        session_id = parts[3]
        tail = parts[4:]

        if tail == []:
            if method != "GET":
                return 405, {"code": "method_not_allowed"}
            lease = await self._leases.status(session_id)
            return 200, {"session_id": session_id, "lease": _lease_payload(lease)}

        if tail == ["lease"]:
            if method == "GET":
                lease = await self._leases.status(session_id)
                return 200, {"session_id": session_id, "lease": _lease_payload(lease)}
            if method == "POST":
                return await self._acquire(session_id, body)
            if method == "DELETE":
                return await self._release(session_id, query)
            return 405, {"code": "method_not_allowed"}

        if tail == ["lease", "heartbeat"]:
            if method != "POST":
                return 405, {"code": "method_not_allowed"}
            return await self._heartbeat(session_id, body)

        return 404, {"code": "not_found"}

    async def _acquire(self, session_id: str, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = _json_body(body)
            lease = await self._leases.acquire(
                session_id,
                str(payload["owner_id"]),
                owner=str(payload.get("owner", "client")),
                ttl_seconds=_optional_float(payload.get("ttl_seconds")),
            )
        except LeaseError as error:
            return error.http_status, error.to_problem()
        except (KeyError, TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}
        return 201, {"lease": _lease_payload(lease)}

    async def _heartbeat(self, session_id: str, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = _json_body(body)
            lease = await self._leases.heartbeat(
                session_id,
                str(payload["lease_id"]),
                ttl_seconds=_optional_float(payload.get("ttl_seconds")),
            )
        except LeaseError as error:
            return error.http_status, error.to_problem()
        except (KeyError, TypeError, ValueError) as error:
            return 400, {"code": "bad_request", "message": str(error)}
        return 200, {"lease": _lease_payload(lease)}

    async def _release(
        self,
        session_id: str,
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, object]]:
        values = query.get("lease_id", [])
        if not values:
            return 400, {"code": "bad_request", "message": "lease_id is required"}
        try:
            released = await self._leases.release(session_id, values[0])
        except LeaseError as error:
            return error.http_status, error.to_problem()
        return 200, {"released": released}


def _json_body(body: bytes) -> dict[str, object]:
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JSON object expected")
    return value


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ValueError("number expected")


def _lease_payload(lease: SessionLease | None) -> dict[str, object] | None:
    if lease is None:
        return None
    return asdict(lease)


__all__ = ["API_HEADER", "API_VERSION", "RuntimeApi"]
