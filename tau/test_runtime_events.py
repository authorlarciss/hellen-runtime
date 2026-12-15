"""tau: runtime event bus and SSE endpoint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_runtime.events import RuntimeEventBus
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import SCOPE_EVENTS_READ, SCOPE_SESSIONS_READ, ClientToken


def _blocking_request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"X-Hellen-Api": "1"} if token is not None else {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def _open_sse(
    api_url: str, token: str | None
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, bytes]:
    parsed = urlsplit(api_url)
    assert parsed.hostname is not None and parsed.port is not None
    reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    headers = ["GET /api/v1/events HTTP/1.1", f"Host: {parsed.netloc}"]
    if token is not None:
        headers.append(f"Authorization: Bearer {token}")
        headers.append("X-Hellen-Api: 1")
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii"))
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3)
    return reader, writer, head


async def _read_sse_frame(reader: asyncio.StreamReader, timeout: float = 3.0) -> bytes:
    return await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=timeout)


async def test_event_bus_fields_and_bounded_queue() -> None:
    bus = RuntimeEventBus(max_queue_size=2)
    subscription = await bus.subscribe()
    first = await bus.publish("session.created", {"session_id": "s1"})
    assert first.event_id
    assert first.to_payload() == {
        "event_id": first.event_id,
        "type": "session.created",
        "data": {"session_id": "s1"},
    }
    second = await bus.publish("session.created", {"session_id": "s2"})
    third = await bus.publish("session.created", {"session_id": "s3"})
    assert second.event_id != first.event_id
    assert subscription.dropped == 1

    event = await subscription.get()
    assert event is not None
    assert event.event_id == second.event_id
    event = await subscription.get()
    assert event is not None
    assert event.event_id == third.event_id
    await subscription.aclose()
    assert await subscription.get() is None


async def test_sse_session_created_event_and_heartbeat(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path, sse_heartbeat_s=0.05)
    info = await runtime.start()
    reader, writer, head = await _open_sse(info.api_url, info.token)
    try:
        assert b"200 OK" in head
        assert b"text/event-stream" in head
        assert b"X-Hellen-Api: 1" in head
        connected = await _read_sse_frame(reader)
        assert connected == b": connected\n\n"
        heartbeat = await _read_sse_frame(reader)
        assert heartbeat == b": heartbeat\n\n"

        status, created = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/sessions",
            method="POST",
            token=info.token,
            payload={"role": "role-assistant", "cwd": str(tmp_path)},
        )
        assert status == 201
        session_id = created["id"]

        frame = await _read_sse_frame(reader, timeout=3)
        while frame.startswith(b":"):
            frame = await _read_sse_frame(reader, timeout=3)
        lines = frame.decode("utf-8").strip().split("\n")
        event_line = next(line for line in lines if line.startswith("event: "))
        data_line = next(line for line in lines if line.startswith("data: "))
        payload = json.loads(data_line.removeprefix("data: "))
        assert event_line.removeprefix("event: ") == "session.created"
        assert payload["type"] == "session.created"
        assert payload["event_id"]
        assert payload["data"]["id"] == session_id
    finally:
        writer.close()
        await writer.wait_closed()
        runtime.stop()


async def test_sse_auth_and_scope(tmp_path: Path) -> None:
    events_token = "events-reader"
    sessions_token = "sessions-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            events_token: ClientToken("events", "user:events", frozenset({SCOPE_EVENTS_READ})),
            sessions_token: ClientToken(
                "sessions",
                "user:sessions",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        status, unauthorized = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/events",
        )
        assert status == 401
        assert unauthorized["code"] == "unauthorized"

        status, forbidden = await asyncio.to_thread(
            _blocking_request,
            info.api_url + "/api/v1/events",
            token=sessions_token,
        )
        assert status == 403
        assert forbidden["code"] == "forbidden"

        reader, writer, head = await _open_sse(info.api_url, events_token)
        try:
            assert b"200 OK" in head
            assert b"text/event-stream" in head
            connected = await _read_sse_frame(reader)
            assert connected == b": connected\n\n"
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        runtime.stop()
