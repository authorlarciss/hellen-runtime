"""tau: выделенный runtime event loop."""

from __future__ import annotations

import threading

from hellen_runtime.worker import RuntimeWorker


async def _thread_and_loop() -> int:
    import asyncio

    return threading.get_ident() if asyncio.get_running_loop() is not None else -1


async def test_worker_runs_on_dedicated_thread() -> None:
    worker = RuntimeWorker()
    worker.start()
    try:
        current = threading.get_ident()
        result = await worker.run(_thread_and_loop())
        assert result == worker.thread_id
        assert result != current
    finally:
        worker.stop()
