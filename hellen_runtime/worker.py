"""Выделенный asyncio loop/worker для runtime-задач."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class RuntimeWorker:
    """Один поток с одним asyncio event loop.

    Runtime-задачи (lease manager, будущие long-lived агенты) должны жить
    здесь, а не внутри HTTP-запроса.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run,
            name="hellen-runtime-loop",
            daemon=True,
        )
        self._ready = threading.Event()
        self._started = False

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.close()

    def start(self) -> None:
        if self._started:
            return
        self._thread.start()
        self._ready.wait(timeout=5)
        if not self._ready.is_set():
            raise RuntimeError("runtime event loop failed to start")
        self._started = True

    def submit(self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        if not self._started:
            coro.close()
            raise RuntimeError("runtime event loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def run(self, coro: Coroutine[Any, Any, T]) -> T:
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self._loop:
            return await coro
        future = self.submit(coro)
        return await asyncio.wrap_future(future)

    def stop(self) -> None:
        if not self._started:
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._started = False

    @property
    def thread_id(self) -> int | None:
        return self._thread.ident if self._started else None

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop


__all__ = ["RuntimeWorker"]
