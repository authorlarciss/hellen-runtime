"""CLI: поднять sidecar и напечатать URL для shell."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
from pathlib import Path

from hellen_runtime.runtime import Runtime


def _default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "hellen"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-runtime")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--host", default="127.0.0.1")
    return parser


async def _run(namespace: argparse.Namespace) -> int:
    runtime = Runtime(namespace.data_dir, host=namespace.host)
    info = await runtime.start()
    print(json.dumps({"url": info.url, "token": info.token}), flush=True)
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
    namespace = _parser().parse_args(argv)
    return asyncio.run(_run(namespace))


if __name__ == "__main__":
    raise SystemExit(main())
