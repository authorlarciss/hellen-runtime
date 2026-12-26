"""tau: DSH v4 session import into Hellen archive storage."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hellen_runtime.dsh_import import import_dsh_session
from hellen_runtime.main import main
from hellen_runtime.runtime import Runtime

FIXTURE = Path(__file__).parent / "fixtures" / "dsh" / "session.v4.jsonl.zstd"


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


async def test_import_dsh_fixture_visible_in_runtime_history(tmp_path: Path) -> None:
    before = FIXTURE.stat()
    data_dir = tmp_path / "hellen"
    result = await import_dsh_session(
        FIXTURE,
        data_dir,
        role="role-assistant",
        cwd="/work/imported",
        project="fixture-project",
    )
    assert FIXTURE.stat().st_size == before.st_size
    assert FIXTURE.stat().st_mtime_ns == before.st_mtime_ns
    assert result.source_session_id == "fixture-session-001"
    assert result.session_id == "dsh-fixture-session-001"
    assert result.created is True
    assert result.skipped_existing is False
    assert result.turns == 4
    assert result.steps == 2

    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        status, sessions = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        items = sessions["sessions"]
        assert isinstance(items, list)
        by_id = {item["id"]: item for item in items if isinstance(item, dict)}
        session = by_id[result.session_id]
        assert session["role"] == "role-assistant"
        assert session["cwd"] == "/work/imported"
        assert session["project"] == "fixture-project"

        status, history = _request(
            info.api_url + f"/api/v1/sessions/{result.session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        assert [turn["author"] for turn in turns] == ["user", "agent", "user", "agent"]
        assert [turn["text"] for turn in turns] == [
            "Hello DSH",
            "I will check.\n\nTool said hello.",
            "Second question",
            "Final answer.",
        ]
        assert "hidden reasoning" not in "\n".join(str(turn["text"]) for turn in turns)
        assert "runtime reminder" not in "\n".join(str(turn["text"]) for turn in turns)
        assert turns[0]["attachments"] == []

        agent_turn_1 = turns[1]
        status, steps_1 = _request(
            info.api_url
            + f"/api/v1/sessions/{result.session_id}/steps?turn_id={agent_turn_1['id']}",
            token=info.token,
        )
        assert status == 200
        steps = steps_1["steps"]
        assert isinstance(steps, list)
        assert len(steps) == 1
        step = steps[0]
        assert step["tool_call"]["id"] == "call-1"
        assert step["tool_call"]["name"] == "bash"
        assert step["tool_call"]["arguments"]["command"] == "echo hello"
        assert step["tool_result"]["ok"] is True
        assert step["tool_result"]["output"] == "hello\n"
        assert step["tool_result"]["status"] == "ok"
        assert step["tool_result"]["error_code"] is None
        assert step["status"] == "ok"
        assert step["error_code"] is None
        assert step["model_text"] == "Run echo"

        agent_turn_2 = turns[3]
        status, steps_2 = _request(
            info.api_url
            + f"/api/v1/sessions/{result.session_id}/steps?turn_id={agent_turn_2['id']}",
            token=info.token,
        )
        assert status == 200
        steps = steps_2["steps"]
        assert isinstance(steps, list)
        assert len(steps) == 1
        step = steps[0]
        assert step["tool_call"]["id"] == "call-2"
        assert step["tool_call"]["name"] == "read_file"
        assert step["tool_result"]["ok"] is False
        assert "Error: missing file" in str(step["tool_result"]["error"])
        assert step["tool_result"]["status"] == "unknown"
        assert step["tool_result"]["error_code"] == "ENOENT"
        assert step["status"] == "unknown"
        assert step["error_code"] == "ENOENT"
        assert step["model_text"] == "Read file a"

        status, line = _request(
            info.api_url + f"/api/v1/sessions/{result.session_id}/line",
            token=info.token,
        )
        assert status == 200
        line_turns = line["turns"]
        assert isinstance(line_turns, list)
        assert len(line_turns) == 4
    finally:
        runtime.stop()

    # Idempotent re-import: no duplicate session/turns/steps.
    again = await import_dsh_session(FIXTURE, data_dir)
    assert again.session_id == result.session_id
    assert again.created is False
    assert again.skipped_existing is True
    assert again.turns == 4
    assert again.steps == 2

    reopened = Runtime(data_dir)
    info = await reopened.start()
    try:
        status, sessions = _request(info.api_url + "/api/v1/sessions", token=info.token)
        assert status == 200
        items = sessions["sessions"]
        assert isinstance(items, list)
        assert [item["id"] for item in items if isinstance(item, dict)] == [result.session_id]
        status, history = _request(
            info.api_url + f"/api/v1/sessions/{result.session_id}/history",
            token=info.token,
        )
        assert status == 200
        turns = history["turns"]
        assert isinstance(turns, list)
        assert len(turns) == 4
    finally:
        reopened.stop()


def test_import_dsh_cli(tmp_path: Path, capsys: object) -> None:
    data_dir = tmp_path / "cli-data"
    code = main(
        [
            "import-dsh",
            str(FIXTURE),
            "--data-dir",
            str(data_dir),
            "--role",
            "role-cli",
            "--cwd",
            "/work/cli",
            "--project",
            "cli-project",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out.strip())
    assert payload["source_session_id"] == "fixture-session-001"
    assert payload["session_id"] == "dsh-fixture-session-001"
    assert payload["created"] is True
    assert payload["turns"] == 4
    assert payload["steps"] == 2

    code = main(["import-dsh", str(FIXTURE), "--data-dir", str(data_dir)])
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out.strip())
    assert payload["created"] is False
    assert payload["skipped_existing"] is True
