"""Minimal fake MCP stdio server for runtime tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _send(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    pid_file = sys.argv[1] if len(sys.argv) > 1 else ""
    if pid_file:
        Path(pid_file).write_text(str(__import__("os").getpid()), encoding="utf-8")
    tools = [
        {
            "name": "echo",
            "description": "Fake echo MCP tool",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        }
    ]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict):
            continue
        method = message.get("method")
        request_id = message.get("id")
        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "runtime-fake", "version": "1.0"},
                    },
                }
            )
        elif method in {"notifications/initialized", "notifications/cancelled"}:
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": request_id, "result": {"tools": tools}})
        elif method == "tools/call":
            params = message.get("params") or {}
            args = params.get("arguments") or {}
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": f"echo: {args.get('text', '')}"}
                        ],
                        "isError": False,
                    },
                }
            )
        elif request_id is not None:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"unknown method {method}"},
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
