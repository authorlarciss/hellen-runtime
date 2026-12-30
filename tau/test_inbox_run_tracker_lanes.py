"""tau: InboxRunTracker participant lane semantics."""

from __future__ import annotations

from hellen_runtime.inbox import InboxRunTracker


def _ids(tracker: InboxRunTracker, session_id: str, participant_id: str | None) -> str | None:
    return tracker.active_for(session_id, participant_id)


def test_tracker_default_lane_behavior_and_try_begin_conflicts() -> None:
    tracker = InboxRunTracker()
    assert tracker.active("s") is None
    assert tracker.active_for("s", None) is None
    assert tracker.active_context("s") is None
    assert tracker.active_participant("s") is None

    run_id = tracker.try_begin("s2")
    assert run_id is not None
    assert tracker.active("s2") == run_id
    assert tracker.active_for("s2", None) == run_id
    context = tracker.active_context("s2")
    assert context is not None
    assert context.run_id == run_id
    assert context.participant_id is None
    assert context.chain == ()
    assert tracker.active_context("s2", None) == context
    assert tracker.active_participant("s2") is None
    assert tracker.active_participant("s2", None) is None

    # Default lane conflicts with any active lane: same default and participants.
    assert tracker.try_begin("s2") is None
    assert tracker.try_begin("s2", "alice") is None
    assert tracker.try_begin("s2", "bob") is None

    # Wrong run_id end is isolated; correct end frees default lane.
    tracker.end("s2", "missing-run")
    assert tracker.active("s2") == run_id
    tracker.end("s2", run_id)
    assert tracker.active("s2") is None
    assert tracker.active_for("s2", None) is None
    assert tracker.active_context("s2") is None
    assert tracker.active_participant("s2") is None
    # Fresh default acquire works after end.
    next_run = tracker.try_begin("s2")
    assert next_run is not None and next_run != run_id
    assert tracker.active("s2") == next_run


def test_tracker_parallel_lanes_default_conflict_same_lane_busy_and_end_isolation() -> None:
    tracker = InboxRunTracker()
    alice = tracker.try_begin("s", "alice")
    bob = tracker.try_begin("s", "bob")
    charlie = tracker.try_begin("s", "charlie")
    assert alice is not None
    assert bob is not None
    assert charlie is not None
    assert len({alice, bob, charlie}) == 3

    # Different participant lanes coexist; exact lookups isolate lanes.
    assert tracker.active_for("s", "alice") == alice
    assert tracker.active_for("s", "bob") == bob
    assert tracker.active_for("s", "charlie") == charlie
    assert tracker.active_for("s", None) is None
    assert tracker.active_participant("s", "alice") == "alice"
    assert tracker.active_participant("s", "bob") == "bob"
    assert tracker.active_participant("s", "charlie") == "charlie"
    assert tracker.active_participant("s", "dave") is None
    alice_ctx = tracker.active_context("s", "alice")
    bob_ctx = tracker.active_context("s", "bob")
    assert alice_ctx is not None and alice_ctx.participant_id == "alice"
    assert bob_ctx is not None and bob_ctx.participant_id == "bob"
    assert tracker.active_context("s", "dave") is None

    # No-arg selected behavior: deterministic first participant lane (alice).
    assert tracker.active("s") == alice
    assert tracker.active_context("s") == alice_ctx
    assert tracker.active_participant("s") == "alice"

    # Same lane busy; default conflicts with active participant lanes.
    assert tracker.try_begin("s", "alice") is None
    assert tracker.try_begin("s", "bob") is None
    assert tracker.try_begin("s") is None
    assert tracker.active_for("s", "alice") == alice

    # End removes only the lane with matching run_id.
    tracker.end("s", bob)
    assert tracker.active_for("s", "bob") is None
    assert tracker.active_for("s", "alice") == alice
    assert tracker.active_for("s", "charlie") == charlie
    assert tracker.active("s") == alice
    tracker.end("s", "wrong-run")
    assert tracker.active_for("s", "alice") == alice
    assert tracker.active_for("s", "charlie") == charlie

    # After freeing all lanes, default lane can be acquired.
    tracker.end("s", alice)
    tracker.end("s", charlie)
    assert tracker.active("s") is None
    default_run = tracker.try_begin("s")
    assert default_run is not None
    assert tracker.active("s") == default_run
    assert tracker.active_participant("s") is None
    # Default active conflicts with all participant lanes and same default.
    assert tracker.try_begin("s", "alice") is None
    assert tracker.try_begin("s") is None
    assert tracker.active_for("s", None) == default_run
    tracker.end("s", default_run)
    # New participant lane after default ends works.
    bob_again = tracker.try_begin("s", "bob")
    assert bob_again is not None
    assert tracker.active("s") == bob_again


def test_tracker_begin_replacement_context_fields_and_end_by_run_id() -> None:
    tracker = InboxRunTracker()
    # Default begin replaces all lanes to preserve default-vs-lane exclusivity.
    a = tracker.begin("s", "alice", invocation_id="inv-a", hop=1, chain=("root",))
    b = tracker.begin("s", "bob", invocation_id="inv-b", hop=2)
    assert tracker.active_for("s", "alice") == a
    assert tracker.active_for("s", "bob") == b
    alice_ctx = tracker.active_context("s", "alice")
    assert alice_ctx is not None
    assert alice_ctx.invocation_id == "inv-a"
    assert alice_ctx.hop == 1
    assert alice_ctx.chain == ("root",)
    bob_ctx = tracker.active_context("s", "bob")
    assert bob_ctx is not None
    assert bob_ctx.participant_id == "bob"
    assert bob_ctx.chain == ("bob",)
    assert bob_ctx.invocation_id == "inv-b"

    default_run = tracker.begin("s")
    assert tracker.active_for("s", None) == default_run
    assert tracker.active_for("s", "alice") is None
    assert tracker.active_for("s", "bob") is None
    default_ctx = tracker.active_context("s")
    assert default_ctx is not None
    assert default_ctx.participant_id is None
    assert tracker.active_participant("s") is None
    default_ctx_with_fields = tracker.active_context("s", None)
    assert default_ctx_with_fields == default_ctx

    # Participant begin replaces conflicting default lane but not other lanes.
    alice_again = tracker.begin(
        "s",
        "alice",
        invocation_id="inv-a2",
        parent_invocation_id="parent",
        root_invocation_id="root-id",
    )
    assert tracker.active_for("s", None) is None
    assert tracker.active_for("s", "alice") == alice_again
    ctx = tracker.active_context("s", "alice")
    assert ctx is not None
    assert ctx.participant_id == "alice"
    assert ctx.invocation_id == "inv-a2"
    assert ctx.parent_invocation_id == "parent"
    assert ctx.root_invocation_id == "root-id"
    assert tracker.active_participant("s", "alice") == "alice"
    # end by run_id removes alice lane only.
    bob_again = tracker.begin("s", "bob")
    tracker.end("s", alice_again)
    assert tracker.active_for("s", "alice") is None
    assert tracker.active_for("s", "bob") == bob_again
    assert tracker.active_context("s", "alice") is None
    tracker.end("s", "unknown")
    assert tracker.active_for("s", "bob") == bob_again
    tracker.end("s", bob_again)
    assert tracker.active("s") is None
