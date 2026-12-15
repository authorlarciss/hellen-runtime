"""HTTP-сервер для ArchiveApi (read-only архив)."""

from __future__ import annotations

import asyncio
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

from hellen_agora.gamma.public.archive_api import ArchiveApi

logger = logging.getLogger(__name__)


class ArchiveHandler(BaseHTTPRequestHandler):
    """Тонкая обёртка: логика — в ArchiveApi."""

    api: ClassVar[ArchiveApi]

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def _dispatch(self, method: str) -> None:
        headers = dict(self.headers.items())
        response = asyncio.run(self.api.handle(method, self.path, headers))
        payload = json.dumps(response.body, ensure_ascii=False).encode("utf-8")
        self.send_response(response.status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        for key, value in response.headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)


def serve_archive(
    api: ArchiveApi,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    handler = type("BoundArchiveHandler", (ArchiveHandler,), {"api": api})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


__all__ = ["ArchiveHandler", "serve_archive"]
