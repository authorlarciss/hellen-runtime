"""tau: authenticated archive entities served by RuntimeApi."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.main import ready_payload
from hellen_runtime.runtime import Runtime
from hellen_runtime.tokens import (
    SCOPE_ARCHIVE_READ,
    SCOPE_SESSIONS_READ,
    ClientToken,
)


def _request_full(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    api_header: str = "X-Hellen-Api",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, object] | None]:
    request_headers = dict(headers or {})
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    if api_header:
        request_headers[api_header] = "1"
    request = Request(url, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            raw = response.read()
            payload = json.loads(raw.decode("utf-8")) if raw else None
            return (
                response.status,
                {key.lower(): value for key, value in response.headers.items()},
                payload,
            )
    except HTTPError as error:
        raw = error.read()
        payload = json.loads(raw.decode("utf-8")) if raw else None
        return (
            error.code,
            {key.lower(): value for key, value in error.headers.items()},
            payload,
        )


async def test_archive_entities_and_etag_via_runtime(tmp_path: Path) -> None:
    runtime = Runtime(tmp_path)
    info = await runtime.start()
    try:
        assert info.archive_url == info.api_url
        assert len(runtime._servers) == 1  # only UI server; no separate archive server
        ready = ready_payload(info)
        assert ready["archive_url"] == info.api_url
        assert "archive" in info.capabilities
        assert "archive.entities" in info.capabilities

        status, _, listing = _request_full(
            info.api_url + "/api/v1/entities?kind=session&limit=1&offset=0",
            token=info.token,
        )
        assert status == 200
        assert isinstance(listing, dict)
        assert listing["limit"] == 1
        assert listing["offset"] == 0
        total = listing["total"]
        assert isinstance(total, int)
        assert total >= 1
        ids = listing["ids"]
        assert isinstance(ids, list)
        assert ids
        entities = listing["entities"]
        assert isinstance(entities, list)
        entity = entities[0]
        assert isinstance(entity, dict)
        assert entity["id"] == ids[0]
        assert entity["kind"] == "hellen.agent.session"
        address = entity["address"]
        assert isinstance(address, str)
        assert address.startswith("hellen://axis/entity/")
        assert isinstance(entity["rev"], int)
        assert isinstance(entity["facets"], dict)
        assert "provenance" in entity
        provenance = entity["provenance"]
        assert isinstance(provenance, dict)
        assert provenance["actor"]

        entity_id = str(ids[0])
        status, headers, detail = _request_full(
            info.api_url + f"/api/v1/entities/{entity_id}",
            token=info.token,
        )
        assert status == 200
        assert isinstance(detail, dict)
        assert detail["id"] == entity_id
        etag = headers.get("etag")
        assert etag is not None and etag.startswith('"r')
        assert headers.get("x-hellen-api") == "1"

        status, headers, cached = _request_full(
            info.api_url + f"/api/v1/entities/{entity_id}",
            token=info.token,
            headers={"If-None-Match": etag},
        )
        assert status == 304
        assert headers.get("etag") == etag
        assert cached is None

        status, _, missing = _request_full(
            info.api_url + "/api/v1/entities/missing",
            token=info.token,
        )
        assert status == 404
        assert isinstance(missing, dict)
        assert missing["code"] == "not_found"
        assert missing["error"]["code"] == "not_found"  # type: ignore[index]

        status, _, readonly = _request_full(
            info.api_url + "/api/v1/entities",
            method="POST",
            token=info.token,
        )
        assert status == 405
        assert isinstance(readonly, dict)
        assert readonly["code"] == "readonly"
    finally:
        runtime.stop()


async def test_archive_entities_scopes_auth_and_ui_header(tmp_path: Path) -> None:
    archive_token = "archive-reader"
    sessions_token = "sessions-reader"
    runtime = Runtime(
        tmp_path,
        client_tokens={
            archive_token: ClientToken(
                "archive",
                "user:archive",
                frozenset({SCOPE_ARCHIVE_READ}),
            ),
            sessions_token: ClientToken(
                "sessions",
                "user:sessions",
                frozenset({SCOPE_SESSIONS_READ}),
            ),
        },
    )
    info = await runtime.start()
    try:
        status, _, payload = _request_full(
            info.api_url + "/api/v1/entities?kind=session&limit=5",
            token=archive_token,
        )
        assert status == 200
        assert isinstance(payload, dict)
        assert "entities" in payload

        # UI archive proxy uses X-Agora-Api header; runtime accepts it on entities.
        status, _, ui_payload = _request_full(
            info.api_url + "/api/v1/entities?kind=session&limit=5",
            token=info.token,
            api_header="X-Agora-Api",
        )
        assert status == 200
        assert isinstance(ui_payload, dict)
        assert "entities" in ui_payload

        status, _, forbidden = _request_full(
            info.api_url + "/api/v1/entities",
            token=sessions_token,
        )
        assert status == 403
        assert isinstance(forbidden, dict)
        assert forbidden["code"] == "forbidden"

        status, _, unauthorized = _request_full(info.api_url + "/api/v1/entities")
        assert status == 401
        assert isinstance(unauthorized, dict)
        assert unauthorized["code"] == "unauthorized"

        status, _, unauthorized = _request_full(
            info.api_url + "/api/v1/entities",
            token="wrong",
        )
        assert status == 401
    finally:
        runtime.stop()
