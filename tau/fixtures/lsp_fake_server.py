"""Minimal stdlib fake stdio LSP server for runtime tests."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any


class FakeLsp:
    def __init__(self, pid_file: str, log_file: str) -> None:
        self.pid_file = pid_file
        self.log_file = log_file
        self.root_uri: str | None = None
        self.root_path: str | None = None
        self.write_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.documents: dict[str, str] = {}

    def log(self, payload: dict[str, Any]) -> None:
        if not self.log_file:
            return
        entry = {"at": time.time(), **payload}
        with self.log_lock, Path(self.log_file).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        with self.write_lock:
            try:
                sys.stdout.buffer.write(framed)
                sys.stdout.buffer.flush()
            except (BrokenPipeError, OSError):
                return

    def respond(self, request_id: Any, result: Any) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _uri(self, relative: str) -> str:
        base = self.root_uri.rstrip("/") if self.root_uri else "file:///workspace"
        return f"{base}/{relative.lstrip('/')}"

    def handle(self, message: dict[str, Any]) -> bool:
        if "method" not in message:
            return True
        method = str(message.get("method"))
        is_request = "id" in message
        self.log(
            {
                "kind": "request" if is_request else "notification",
                "method": method,
                "id": message.get("id"),
                "params": message.get("params"),
            }
        )
        raw_params = message.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        if method == "initialize":
            self.root_uri = params.get("rootUri")
            self.root_path = params.get("rootPath")
            self.respond(
                message.get("id"),
                {
                    "capabilities": {
                        "textDocumentSync": 1,
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "hoverProvider": True,
                        "diagnosticProvider": {
                            "interFileDependencies": False,
                            "workspaceDiagnostics": False,
                        },
                    },
                    "serverInfo": {"name": "runtime-fake-lsp", "version": "1.0"},
                },
            )
            return True
        if method == "initialized":
            return True
        if method == "shutdown":
            self.respond(message.get("id"), None)
            return True
        if method == "exit":
            return False
        if method == "textDocument/didOpen":
            document = params.get("textDocument") or {}
            uri = str(document.get("uri", ""))
            if uri:
                self.documents[uri] = str(document.get("text", ""))
            return True
        if method == "textDocument/didClose":
            document = params.get("textDocument") or {}
            self.documents.pop(str(document.get("uri", "")), None)
            return True
        if method == "textDocument/definition":
            self.respond(
                message.get("id"),
                [
                    {
                        "uri": self._uri("main.py"),
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 0, "character": 4},
                        },
                    }
                ],
            )
            return True
        if method == "textDocument/references":
            self.respond(
                message.get("id"),
                [
                    {
                        "uri": self._uri("main.py"),
                        "range": {
                            "start": {"line": 1, "character": 0},
                            "end": {"line": 1, "character": 4},
                        },
                    }
                ],
            )
            return True
        if method == "textDocument/hover":
            self.respond(
                message.get("id"),
                {
                    "contents": {"kind": "markdown", "value": "fake hover"},
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 0, "character": 4},
                    },
                },
            )
            return True
        if method in {"textDocument/diagnostic", "textDocument/diagnostics"}:
            self.respond(
                message.get("id"),
                {
                    "kind": "full",
                    "items": [
                        {
                            "range": {
                                "start": {"line": 0, "character": 0},
                                "end": {"line": 0, "character": 1},
                            },
                            "severity": 1,
                            "message": "fake diagnostic",
                            "source": "runtime-fake-lsp",
                        }
                    ],
                },
            )
            return True
        if method == "workspace/symbol":
            query = str(params.get("query", ""))
            self.respond(
                message.get("id"),
                [
                    {
                        "name": query,
                        "kind": 12,
                        "location": {
                            "uri": self._uri("main.py"),
                            "range": {
                                "start": {"line": 0, "character": 0},
                                "end": {"line": 0, "character": 4},
                            },
                        },
                    }
                ],
            )
            return True
        if is_request:
            self.send(
                {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {"code": -32601, "message": f"method not found: {method}"},
                }
            )
        return True

    def serve(self) -> int:
        if self.pid_file:
            Path(self.pid_file).write_text(str(os.getpid()), encoding="utf-8")
        stream = sys.stdin.buffer
        while True:
            headers: dict[str, str] = {}
            while True:
                line = stream.readline()
                if not line:
                    return 0
                if line in {b"\r\n", b"\n"}:
                    break
                key, _, value = line.decode("ascii", errors="replace").partition(":")
                headers[key.strip().lower()] = value.strip()
            length_raw = headers.get("content-length")
            if length_raw is None:
                continue
            try:
                length = int(length_raw)
            except ValueError:
                return 1
            body = stream.read(length)
            if len(body) != length:
                return 0
            try:
                message = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                return 1
            if not isinstance(message, dict):
                continue
            if not self.handle(message):
                return 0


def main(argv: list[str]) -> int:
    pid_file = argv[1] if len(argv) > 1 else ""
    log_file = argv[2] if len(argv) > 2 else ""
    return FakeLsp(pid_file, log_file).serve()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
