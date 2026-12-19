"""Offline checks for epistemic event serialization and deprecation hygiene."""

import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

from experiments.theory_driven.events import (
    AcceptRejectDecision,
    Conjecture,
    EpistemicEvent,
    EventStorage,
    LakatosLabel,
    OptimizationStep,
    Refutation,
    TestOutcome,
    TestSelection,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVENTS_DIR_MARKER = "theory_driven/events"


def _make_event(timestamp: datetime) -> EpistemicEvent:
    step = OptimizationStep(
        step_id="step_1",
        timestamp=timestamp,
        arm_name="arm",
        iteration=1,
        conjecture=Conjecture(
            candidate_id="c1",
            module_name="m",
            old_instruction="old",
            new_instruction="new",
            generated_by="arm",
        ),
        refutations=[
            Refutation(claim="x", counterexample_ids=[1], severity=0.5, proposed_fix="f")
        ],
        test_selection=TestSelection(
            test_type="minibatch",
            example_ids=[0],
            example_count=1,
            selection_rationale="r",
            test_cost_units=1,
        ),
        test_outcome=TestOutcome(passed=True, score=0.5, example_scores=[0.5]),
        decision=AcceptRejectDecision(accepted=True, decision_reason="ok"),
        lakatos_label=LakatosLabel.PROGRESSIVE,
        calls_consumed=2,
        cost_consumed=0.1,
        call_trace_ids=["t1"],
    )
    return EpistemicEvent(
        event_id="e1",
        event_type="optimization_step",
        timestamp=timestamp,
        experiment_name="exp",
        benchmark_name="bench",
        run_id="run_1",
        step=step,
        metadata={"k": 1},
    )


def test_json_roundtrip_preserves_event(tmp_path):
    ts = datetime(2026, 1, 2, 3, 4, 5, 678901)
    event = _make_event(ts)

    # Model JSON keeps the ISO-8601 layout (T separator, microseconds) at every level.
    payload = json.loads(event.model_dump_json())
    assert payload["timestamp"] == "2026-01-02T03:04:05.678901"
    assert payload["step"]["timestamp"] == "2026-01-02T03:04:05.678901"
    assert EpistemicEvent.model_validate_json(event.model_dump_json()) == event

    # JSONL storage keeps the historical str(datetime) layout and loads back identically.
    storage = EventStorage(tmp_path)
    path = storage.save_events([event], run_id="run_1", arm_name="arm")
    line = json.loads(path.read_text().splitlines()[0])
    assert line["timestamp"] == "2026-01-02 03:04:05.678901"
    assert line["step"]["timestamp"] == "2026-01-02 03:04:05.678901"

    loaded = storage.load_events(path)
    assert loaded == [event]


def test_default_timestamps_are_naive_utc_without_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        before = datetime.now(timezone.utc).replace(tzinfo=None)
        event = EpistemicEvent(
            event_id="e2",
            event_type="initialization",
            experiment_name="exp",
            benchmark_name="bench",
            run_id="run_2",
        )
        after = datetime.now(timezone.utc).replace(tzinfo=None)
        EpistemicEvent.model_validate_json(event.model_dump_json())

    assert event.timestamp.tzinfo is None
    assert before <= event.timestamp <= after
    events_warnings = [
        w for w in caught if EVENTS_DIR_MARKER in str(w.filename).replace("\\", "/")
    ]
    assert events_warnings == []


def test_importing_and_using_events_emits_no_warnings():
    """Fresh interpreter: import + roundtrip must not warn from the events package."""
    script = (
        "import tempfile, pathlib\n"
        "from datetime import datetime\n"
        "from experiments.theory_driven.tests.test_event_serialization import _make_event\n"
        "from experiments.theory_driven.events import EpistemicEvent, EventStorage\n"
        "e = _make_event(datetime(2026, 1, 1))\n"
        "EpistemicEvent.model_validate_json(e.model_dump_json())\n"
        "d = pathlib.Path(tempfile.mkdtemp())\n"
        "s = EventStorage(d)\n"
        "p = s.save_events([e], run_id='r', arm_name='a')\n"
        "s.load_events(p)\n"
        "s.create_index()\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "always", "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert EVENTS_DIR_MARKER not in result.stderr
    assert "Warning" not in result.stderr
