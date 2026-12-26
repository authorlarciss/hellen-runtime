"""CLI: поднять sidecar и напечатать URL для shell."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path

from hellen_runtime.dsh_import import DSHImportError, import_dsh
from hellen_runtime.runtime import Runtime, RuntimeInfo


def _default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "hellen"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-runtime")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--description-model",
        default=None,
        help="opt-in tool description model (provider/model or model key)",
    )
    parser.add_argument("--description-max-chars", type=int, default=None)
    parser.add_argument("--description-timeout", type=float, default=None)
    return parser


def _import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-runtime import-dsh")
    parser.add_argument("path", type=Path, help="path to session.v4.jsonl.zstd")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--role", default=None)
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument(
        "--with-reasoning",
        action="store_true",
        help="save DSH reasoning blocks as separate tool steps",
    )
    return parser


def ready_payload(info: RuntimeInfo) -> dict[str, object]:
    """Additive ready JSON; старые url/token/data_dir сохранены."""
    return {
        "url": info.url,
        "token": info.token,
        "data_dir": str(info.data_dir),
        "api_url": info.api_url,
        "instance_id": info.instance_id,
        "api_version": info.api_version,
        "capabilities": list(info.capabilities),
        "models": list(info.models),
        "tools": list(info.tools),
        "max_agent_depth": info.max_agent_depth,
        "description_generator": dict(info.description_generator),
    }


async def _run(namespace: argparse.Namespace) -> int:
    runtime = Runtime(
        namespace.data_dir,
        host=namespace.host,
        description_model=namespace.description_model,
        description_max_chars=namespace.description_max_chars,
        description_timeout=namespace.description_timeout,
    )
    info = await runtime.start()
    print(json.dumps(ready_payload(info)), flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        runtime.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "import-dsh":
        import_namespace = _import_parser().parse_args(args[1:])
        try:
            result = asyncio.run(
                import_dsh(
                    import_namespace.path,
                    import_namespace.data_dir,
                    role=import_namespace.role,
                    cwd=import_namespace.cwd,
                    project=import_namespace.project,
                    with_reasoning=import_namespace.with_reasoning,
                )
            )
        except (DSHImportError, OSError) as error:
            print(f"hellen-runtime import-dsh: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result.to_dict(), ensure_ascii=False), flush=True)
        return 0
    namespace = _parser().parse_args(args)
    try:
        return asyncio.run(_run(namespace))
    except ValueError as error:
        print(f"hellen-runtime: configuration error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
