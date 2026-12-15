"""Runtime async event bus for SSE."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimeEvent:
    """Событие runtime: стабильные поля event_id/type/data."""

    event_id: str
    type: str
    data: dict[str, object]

    def to_payload(self) -> dict[str, object]:
        return {"event_id": self.event_id, "type": self.type, "data": self.data}


class Subscription:
    """Ограниченная очередь событий одного SSE-подписчика."""

    def __init__(self, max_queue_size: int) -> None:
        self._queue: asyncio.Queue[RuntimeEvent | None] = asyncio.Queue(maxsize=max_queue_size)
        self._closed = False
        self.dropped = 0

    def _put(self, event: RuntimeEvent) -> None:
        if self._closed:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:  # pragma: no cover - defensive
                pass
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:  # pragma: no cover - defensive
            self.dropped += 1

    async def get(self) -> RuntimeEvent | None:
        """Вернуть следующее событие; None — подписка закрыта."""
        item = await self._queue.get()
        return item

    def __aiter__(self) -> AsyncIterator[RuntimeEvent]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[RuntimeEvent]:
        while True:
            item = await self.get()
            if item is None:
                return
            yield item

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(None)


class RuntimeEventBus:
    """Async pub/sub с ограниченными очередями подписчиков.

    Публикация не блокируется: при переполнении очереди подписчика
    отбрасывается самое старое событие. Секреты в события не кладём.
    """

    def __init__(self, *, max_queue_size: int = 64) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self._max_queue_size = max_queue_size
        self._subscribers: set[Subscription] = set()
        self._seq = 0

    async def subscribe(self) -> Subscription:
        subscription = Subscription(self._max_queue_size)
        self._subscribers.add(subscription)
        return subscription

    async def unsubscribe(self, subscription: Subscription) -> None:
        self._subscribers.discard(subscription)
        await subscription.aclose()

    async def publish(self, event_type: str, data: dict[str, object]) -> RuntimeEvent:
        if not event_type.strip():
            raise ValueError("event type must be non-empty")
        self._seq += 1
        event = RuntimeEvent(
            event_id=f"evt-{self._seq}",
            type=event_type,
            data=dict(data),
        )
        for subscription in tuple(self._subscribers):
            subscription._put(event)
        return event

    async def close(self) -> None:
        subscribers = tuple(self._subscribers)
        self._subscribers.clear()
        for subscription in subscribers:
            await subscription.aclose()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


__all__ = ["RuntimeEvent", "RuntimeEventBus", "Subscription"]
