"""tau: sidecar поднимает три сервера и отдаёт один URL."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

from hellen_runtime.runtime import Runtime


async def test_runtime_health_and_archive(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert info.url.startswith("http://127.0.0.1:")
        with urlopen(info.url + "health", timeout=5) as response:
            assert response.status == 200
            health = json.load(response)
        assert health["status"] == "ok"

        with urlopen(info.url + "api/v1/entities?limit=1", timeout=5) as response:
            assert response.status == 200
            payload = json.load(response)
        assert "entities" in payload

        with urlopen(info.url + "api/v1/entities?kind=session&limit=5", timeout=5) as response:
            sessions = json.load(response)
        assert sessions["entities"]
    finally:
        runtime.stop()
