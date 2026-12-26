"""tau: DSH importer incremental resume, partial recovery and reasoning."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_agora.beta.public.archive_engine import ArchiveEngine
from hellen_agora.beta.public.archive_registry import ArchiveTypeRegistry
from hellen_agora.delta.public.axis_storage import StorageAdapter
from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ContextMode,
    Session,
    SessionId,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_runtime.dsh_import import import_dsh_session
from hellen_runtime.main import main
from hellen_runtime.runtime import Runtime, RuntimeInfo

FIXTURE = Path(__file__).parent / "fixtures" / "dsh" / "session.v4.jsonl"
FIXTURE_ZSTD = FIXTURE.with_name(FIXTURE.name + ".zstd")
SESSION_ID = "dsh-fixture-session-001"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _write_zstd(path: Path, lines: list[str]) -> Path:
    data = "".join(lines).encode("utf-8")
    proc = subprocess.run(
        ["zstd", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    path.write_bytes(proc.stdout)
    return path


def _continuation_events() -> list[dict[str, object]]:
    base = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    del base
    return [
        {"type": "turn/start", "seq": 100, "time": 1760000000400, "data": {"turn": 3}},
        {"type": "step/start", "seq": 101, "time": 1760000000410, "data": {"turn": 3, "step": 1}},
        {
            "type": "user/message",
            "seq": 102,
            "time": 1760000000420,
            "data": {
                "content": [{"type": "text", "text": "Third question"}],
                "source": {"kind": "user"},
                "role": "user",
            },
        },
        {
            "type": "assistant/message",
            "seq": 103,
            "time": 1760000000430,
            "data": {
                "turn": 3,
                "step": 1,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": "third hidden"},
                        {
                            "type": "tool-call",
                            "id": "call-3",
                            "name": "echo",
                            "arguments": json.dumps({"text": "third", "description": "Echo third"}),
                        },
                    ],
                },
            },
        },
        {
            "type": "tool/call",
            "seq": 104,
            "time": 1760000000440,
            "data": {
                "turn": 3,
                "step": 1,
                "callId": "call-3",
                "name": "echo",
                "arguments": json.dumps({"text": "third", "description": "Echo third"}),
            },
        },
        {
            "type": "tool/result",
            "seq": 105,
            "time": 1760000000450,
            "data": {
                "turn": 3,
                "step": 1,
                "message": {
                    "role": "tool",
                    "toolCallId": "call-3",
                    "content": [{"type": "text", "text": "third result"}],
                    "isError": False,
                },
            },
        },
        {"type": "step/end", "seq": 106, "time": 1760000000460, "data": {"turn": 3, "step": 1}},
        {"type": "step/start", "seq": 107, "time": 1760000000470, "data": {"turn": 3, "step": 2}},
        {
            "type": "assistant/message",
            "seq": 108,
            "time": 1760000000480,
            "data": {
                "turn": 3,
                "step": 2,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Third answer."}],
                },
            },
        },
        {"type": "step/end", "seq": 109, "time": 1760000000490, "data": {"turn": 3, "step": 2}},
        {"type": "turn/end", "seq": 110, "time": 1760000000500, "data": {"turn": 3}},
    ]


def _archive_store(data_dir: Path) -> ArchiveSessionStore:
    ledger = data_dir / "ledger"
    ledger.mkdir(parents=True, exist_ok=True)
    storage = StorageResolver().make_json_storage(ledger)
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine)


async def _history_texts(runtime_info: RuntimeInfo, token: str) -> list[str]:
    from urllib.request import Request, urlopen

    url = runtime_info.api_url + f"/api/v1/sessions/{SESSION_ID}/history"
    request = Request(
        url,
        headers={"Authorization": f"Bearer {token}", "X-Hellen-Api": "1"},
    )
    with urlopen(request, timeout=5) as response:
        payload = json.load(response)
    return [str(turn["text"]) for turn in payload["turns"]]


async def test_incremental_reimport_after_dsh_continuation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    first = await import_dsh_session(FIXTURE_ZSTD, data_dir)
    assert first.created is True
    assert first.turns == 4
    assert first.steps == 2

    original_lines = FIXTURE.read_text(encoding="utf-8").splitlines(keepends=True)
    continuation = _write_zstd(
        tmp_path / "session.v4.jsonl.zstd",
        [
            *original_lines,
            *(json.dumps(item) + "\n" for item in _continuation_events()),
        ],
    )
    resumed = await import_dsh_session(continuation, data_dir)
    assert resumed.session_id == first.session_id
    assert resumed.created is False
    assert resumed.skipped_existing is False
    assert resumed.resumed is True
    assert resumed.turns_added == 2
    assert resumed.steps_added == 1
    assert resumed.turns == 6
    assert resumed.steps == 3

    unchanged = await import_dsh_session(continuation, data_dir)
    assert unchanged.created is False
    assert unchanged.skipped_existing is True
    assert unchanged.resumed is False
    assert unchanged.turns_added == 0
    assert unchanged.steps_added == 0
    assert unchanged.turns == 6
    assert unchanged.steps == 3

    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        assert await _history_texts(info, info.token) == [
            "Hello DSH",
            "I will check.\n\nTool said hello.",
            "Second question",
            "Final answer.",
            "Third question",
            "Third answer.",
        ]
    finally:
        runtime.stop()


async def test_partial_existing_session_recovers_turns_and_steps(tmp_path: Path) -> None:
    data_dir = tmp_path / "partial"
    store = _archive_store(data_dir)
    await store.ensure_schema()
    await store.create_session(
        Session(
            id=SessionId(SESSION_ID),
            role="role-assistant",
            cwd="/work/fixture",
            context_mode=ContextMode.DYNAMIC,
            created_at=NOW,
        )
    )
    await store.append_turn(
        Turn(
            id=TurnId(f"{SESSION_ID}-dsh-t1-u"),
            session_id=SessionId(SESSION_ID),
            author=TurnAuthor.USER,
            text="Hello DSH",
            created_at=NOW,
            parent_id=None,
            branch=0,
        )
    )
    result = await import_dsh_session(FIXTURE_ZSTD, data_dir)
    assert result.created is False
    assert result.skipped_existing is False
    assert result.resumed is True
    assert result.turns_added == 3
    assert result.steps_added == 2
    assert result.turns == 4
    assert result.steps == 2

    # Existing agent turn with no steps: steps get backfilled, missing next turn too.
    data_dir2 = tmp_path / "partial-agent"
    store2 = _archive_store(data_dir2)
    await store2.ensure_schema()
    await store2.create_session(
        Session(
            id=SessionId(SESSION_ID),
            role="role-assistant",
            cwd="/work/fixture",
            context_mode=ContextMode.DYNAMIC,
            created_at=NOW,
        )
    )
    await store2.append_turn(
        Turn(
            id=TurnId(f"{SESSION_ID}-dsh-t1-u"),
            session_id=SessionId(SESSION_ID),
            author=TurnAuthor.USER,
            text="Hello DSH",
            created_at=NOW,
            parent_id=None,
            branch=0,
        )
    )
    await store2.append_turn(
        Turn(
            id=TurnId(f"{SESSION_ID}-dsh-t1-a"),
            session_id=SessionId(SESSION_ID),
            author=TurnAuthor.AGENT,
            text="I will check.\n\nTool said hello.",
            created_at=NOW,
            parent_id=TurnId(f"{SESSION_ID}-dsh-t1-u"),
            branch=0,
            frame_id="existing-agent-frame",
        )
    )
    result2 = await import_dsh_session(FIXTURE_ZSTD, data_dir2)
    assert result2.created is False
    assert result2.resumed is True
    assert result2.turns_added == 2
    assert result2.steps_added == 2
    assert result2.turns == 4
    assert result2.steps == 2
    fresh_store = _archive_store(data_dir2)
    steps = await fresh_store.list_steps(
        SessionId(SESSION_ID),
        turn_id=TurnId(f"{SESSION_ID}-dsh-t1-a"),
    )
    assert [step.tool_call.id for step in steps if isinstance(step, ToolStep)] == ["call-1"]


async def test_with_reasoning_flag_saves_reasoning_steps(tmp_path: Path) -> None:
    data_dir = tmp_path / "reasoning"
    result = await import_dsh_session(FIXTURE_ZSTD, data_dir, with_reasoning=True)
    assert result.created is True
    assert result.turns == 4
    assert result.steps == 6  # 2 tools + 4 reasoning blocks

    unchanged = await import_dsh_session(FIXTURE_ZSTD, data_dir, with_reasoning=True)
    assert unchanged.skipped_existing is True
    assert unchanged.steps == 6

    runtime = Runtime(data_dir)
    info = await runtime.start()
    try:
        from urllib.request import Request, urlopen

        request = Request(
            info.api_url + f"/api/v1/sessions/{SESSION_ID}/steps",
            headers={"Authorization": f"Bearer {info.token}", "X-Hellen-Api": "1"},
        )
        with urlopen(request, timeout=5) as response:
            steps = json.load(response)["steps"]
        reasoning = [step for step in steps if step["tool_call"]["name"] == "reasoning"]
        assert len(reasoning) == 4
        outputs = {step["tool_result"]["output"] for step in reasoning}
        assert "hidden reasoning" in outputs
        assert "thinking about second" in outputs
    finally:
        runtime.stop()


def test_with_reasoning_cli(tmp_path: Path) -> None:
    data_dir = tmp_path / "cli-reasoning"
    code = main(
        [
            "import-dsh",
            str(FIXTURE_ZSTD),
            "--data-dir",
            str(data_dir),
            "--with-reasoning",
        ]
    )
    assert code == 0


async def test_real_dsh_file_read_only_smoke(tmp_path: Path) -> None:
    sessions_root = Path.home() / ".dsh" / "sessions"
    candidates = sorted(
        sessions_root.glob("**/session.v4.jsonl.zstd"),
        key=lambda item: item.stat().st_size,
    )
    if not candidates:
        pytest.skip("no real DSH sessions available")
    source = candidates[min(1, len(candidates) - 1)]
    before = source.stat()
    result = await import_dsh_session(source, tmp_path / "real-smoke")
    after = source.stat()
    assert result.created is True
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
