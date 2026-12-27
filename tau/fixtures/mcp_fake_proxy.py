"""Stdlib fake HTTP proxy supporting absolute-form HTTP and CONNECT."""

from __future__ import annotations

import base64
import select
import socket
import socketserver
import threading
from typing import Any
from urllib.parse import urlsplit


class FakeProxyState:
    def __init__(self, expected_auth: str | None = None) -> None:
        self.expected_auth = expected_auth
        self.requests: list[dict[str, Any]] = []
        self.connects: list[dict[str, Any]] = []
        self.lock = threading.Lock()


class _ProxyHandler(socketserver.BaseRequestHandler):
    def _send(self, sock: socket.socket, data: bytes) -> None:
        try:
            sock.sendall(data)
        except OSError:
            return

    def handle(self) -> None:
        sock = self.request
        sock.settimeout(5.0)
        state: FakeProxyState = self.server.proxy_state  # type: ignore[attr-defined]
        raw = b""
        try:
            while b"\r\n\r\n" not in raw:
                chunk = sock.recv(65536)
                if not chunk:
                    return
                raw += chunk
                if len(raw) > 1024 * 1024:
                    return
        except OSError:
            return
        head, rest = raw.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _version = lines[0].split()
        except ValueError:
            return
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        record = {
            "line": lines[0],
            "method": method,
            "target": target,
            "headers": headers,
        }
        with state.lock:
            state.requests.append(record)
            if method == "CONNECT":
                state.connects.append(record)
        if (
            state.expected_auth is not None
            and headers.get("proxy-authorization") != state.expected_auth
        ):
            got = headers.get("proxy-authorization", "")
            body = f"proxy auth required got {got}".encode()
            response = (
                "HTTP/1.1 407 Proxy Authentication Required\r\n"
                "Content-Type: text/plain\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1") + body
            self._send(sock, response)
            return
        if method == "CONNECT":
            self._handle_connect(sock, target, rest)
            return
        self._handle_http(sock, method, target, headers, rest)

    def _handle_connect(self, sock: socket.socket, target: str, rest: bytes) -> None:
        if target.startswith("["):
            host, _, port_text = target[1:].partition("]:")
        else:
            host, _, port_text = target.partition(":")
        try:
            port = int(port_text)
            upstream = socket.create_connection((host, port), timeout=5.0)
        except (OSError, ValueError):
            self._send(sock, b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            return
        upstream.settimeout(5.0)
        try:
            self._send(sock, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            sockets = [sock, upstream]
            while True:
                ready, _, _ = select.select(sockets, [], [], 10.0)
                if not ready:
                    return
                for source in ready:
                    data = source.recv(65536)
                    if not data:
                        return
                    destination = upstream if source is sock else sock
                    destination.sendall(data)
        except OSError:
            return
        finally:
            upstream.close()

    def _handle_http(
        self,
        sock: socket.socket,
        method: str,
        target: str,
        headers: dict[str, str],
        rest: bytes,
    ) -> None:
        parsed = urlsplit(target)
        host = parsed.hostname
        if parsed.scheme.lower() != "http" or host is None:
            self._send(sock, b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
            return
        port = parsed.port or 80
        content_length = int(headers.get("content-length", "0") or "0")
        body = rest
        while len(body) < content_length:
            try:
                chunk = sock.recv(min(65536, content_length - len(body)))
            except OSError:
                return
            if not chunk:
                break
            body += chunk
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        upstream_headers = {
            key: value
            for key, value in headers.items()
            if key not in {"proxy-authorization", "proxy-connection", "connection", "host"}
        }
        upstream_headers["host"] = f"{host}:{port}" if parsed.port is not None else host
        upstream_headers["connection"] = "close"
        request_lines = [
            f"{method} {path} HTTP/1.1",
            *(f"{key}: {value}" for key, value in upstream_headers.items()),
            "",
            "",
        ]
        try:
            upstream = socket.create_connection((host, port), timeout=5.0)
            upstream.settimeout(5.0)
        except OSError:
            self._send(sock, b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            return
        try:
            upstream.sendall("\r\n".join(request_lines).encode("latin-1") + body)
            chunks: list[bytes] = []
            while True:
                chunk = upstream.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            self._send(sock, b"".join(chunks))
        except OSError:
            return
        finally:
            upstream.close()


class FakeProxyServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, state: FakeProxyState) -> None:
        super().__init__(("127.0.0.1", 0), _ProxyHandler)
        self.proxy_state = state
        self._thread: threading.Thread | None = None

    def start(self) -> FakeProxyServer:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    @property
    def authority(self) -> str:
        return f"127.0.0.1:{self.server_address[1]}"

    @property
    def url(self) -> str:
        return f"http://{self.authority}"


def start_fake_proxy(state: FakeProxyState | None = None) -> FakeProxyServer:
    return FakeProxyServer(state or FakeProxyState()).start()


def basic_auth(username: str, password: str) -> str:
    raw = base64.b64encode(f"{username}:{password}".encode()).decode()
    return f"Basic {raw}"


__all__ = [
    "FakeProxyServer",
    "FakeProxyState",
    "basic_auth",
    "start_fake_proxy",
]
