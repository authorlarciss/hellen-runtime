"""Stdlib-only fake MCP Streamable HTTP server for runtime tests."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlsplit


@dataclass
class FakeMcpHttpState:
    server_id: str = "fake-http"
    tools: list[dict[str, Any]] = field(default_factory=list)
    instructions: str | None = "HTTP server instructions"
    server_info: dict[str, Any] = field(
        default_factory=lambda: {"name": "fake-http", "version": "1.0"}
    )
    session_id: str = "sess-http-1"
    requests: list[dict[str, Any]] = field(default_factory=list)
    deleted_sessions: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeMcpHttp/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def state(self) -> FakeMcpHttpState:
        return cast(FakeMcpHttpState, self.server.state)  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def _record(self, method: str, body: Any = None) -> None:
        with self.state.lock:
            self.state.requests.append(
                {
                    "method": method,
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": body,
                }
            )

    def _send_json(
        self,
        payload: Any,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_empty(self, status: int = 202) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()
        try:
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_DELETE(self) -> None:
        self._record("DELETE")
        session_id = self.headers.get("Mcp-Session-Id")
        if session_id:
            with self.state.lock:
                self.state.deleted_sessions.append(session_id)
        self._send_empty(204)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else None
        except json.JSONDecodeError:
            body = None
        self._record("POST", body)
        if parsed.path != "/mcp" or not isinstance(body, dict):
            self._send_json({"error": "not found"}, status=404)
            return
        method = body.get("method")
        request_id = body.get("id")
        if method == "initialize":
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": self.state.server_info,
                        "instructions": self.state.instructions,
                    },
                },
                headers={"Mcp-Session-Id": self.state.session_id},
            )
            return
        if method == "notifications/initialized":
            self._send_empty(202)
            return
        if method == "tools/list":
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": self.state.tools},
                }
            )
            return
        if method == "tools/call":
            params = body.get("params") or {}
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            descriptor = next(
                (item for item in self.state.tools if item.get("name") == tool_name),
                {},
            )
            if not descriptor:
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"unknown tool {tool_name}"},
                    }
                )
                return
            text = str(arguments.get("text", tool_name))
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": f"echo: {text}"}],
                        "isError": False,
                    },
                }
            )
            return
        self._send_json(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"unknown method {method}"},
            }
        )


class FakeMcpHttpServer:
    def __init__(self, tools: list[dict[str, Any]] | None = None) -> None:
        self.state = FakeMcpHttpState(
            tools=tools
            if tools is not None
            else [
                {
                    "name": "echo",
                    "description": "HTTP echo tool",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                }
            ]
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.state = self.state  # type: ignore[attr-defined]
        host_raw, port = self.server.server_address[:2]
        host = host_raw.decode("utf-8") if isinstance(host_raw, bytes) else str(host_raw)
        self.base_url = f"http://{host}:{port}"
        self.url = self.base_url + "/mcp"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> FakeMcpHttpServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
