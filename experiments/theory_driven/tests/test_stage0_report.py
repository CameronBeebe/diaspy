"""Offline tests for the Stage-0 comparison report (no sockets; report is read-only)."""

import hashlib
import json
from decimal import Decimal

import pytest

from experiments.theory_driven.analysis.stage0_report import (
    main, render_markdown, render_text, stage0_report,
)

RUN_ID = "a" * 32


def _result_row(arm, seed, test_mean: float | None = 0.5, status="success",
                opt=10, over=1, cost=0.1):
    return {
        "benchmark": "hotpotqa", "arm": arm, "budget": 100, "seed": seed,
        "status": status, "message": "", "test_mean": test_mean,
        "config_hash": f"fixture-{arm}-{seed}", "test_size": 50,
        "budget_stats": {"total_cost": cost, "optimization_calls": opt,
                         "optimization_overshoot": over},
        "artifacts": {},
    }


def _write_result(root, name, row):
    (root / name).write_text(json.dumps(row))


def _step_event(survived=None, label="unknown"):
    step = {
        "step_id": "s1", "arm_name": "A", "iteration": 1,
        "conjecture": {"candidate_id": "c1", "module_name": "m",
                       "old_instruction": "o", "new_instruction": "n",
                       "generated_by": "A"},
        "test_selection": {"test_type": "survival_check", "example_ids": [],
                           "example_count": 1, "selection_rationale": "r",
                           "test_cost_units": 1},
        "test_outcome": {"passed": True, "score": 0.5, "example_scores": [],
                         "survival_check": survived is not None,
                         "survived": survived},
        "decision": {"accepted": True, "decision_reason": "r"},
        "calls_consumed": 1, "cost_consumed": 0.01,
        "lakatos_label": label,
    }
    return {"event_id": "e1", "event_type": "optimization_step",
            "experiment_name": "x", "benchmark_name": "hotpotqa",
            "run_id": RUN_ID, "step": step}


def _write_events(root, arm, events, raw_lines=()):
    d = root / "epistemic_events"
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e) for e in events] + list(raw_lines)
    (d / f"events_{RUN_ID}_{arm}.jsonl").write_text("\n".join(lines) + "\n")


def _build_run(root):
    root.mkdir(parents=True, exist_ok=True)
    _write_result(root, "hotpotqa_A_b100_s0_t.json",
                  _result_row("A", 0, 0.55, opt=10, over=1, cost=0.1))
    _write_result(root, "hotpotqa_A_b100_s1_t.json",
                  _result_row("A", 1, 0.6, status="error", opt=12, over=0, cost=0.2))
    _write_result(root, "hotpotqa_B@half_no_regress_b100_s0_t.json",
                  _result_row("B@half_no_regress", 0, 0.55, opt=15, over=2, cost=0.3))
    _write_result(root, "hotpotqa_M@half_no_regress_b100_s0_t.json",
                  _result_row("M@half_no_regress", 0, 0.45, opt=9, over=1, cost=0.25))
    _write_result(root, "hotpotqa_B@majority_b100_s0_t.json",
                  _result_row("B@majority", 0, 0.65, opt=11, over=0, cost=0.4))
    # failed run must not contribute its (numeric) score
    _write_result(root, "hotpotqa_B@majority_b100_s1_t.json",
                  _result_row("B@majority", 1, 0.99, status="error", opt=0, over=0, cost=0.0))
    # non-stage-0 arm is ignored
    _write_result(root, "hotpotqa_Z_b100_s0_t.json", _result_row("Z", 0, 0.9))
    # canary summary and non-result JSON are ignored
    (root / "stage_x_summary.json").write_text(json.dumps({"passed": True}))
    (root / "not_a_result.json").write_text(json.dumps([1, 2, 3]))

    _write_events(root, "A", [
        _step_event(True, "progressive"),
        _step_event(False, "degenerating"),
        _step_event(True, "progressive"),
    ])
    _write_events(root, "B@half_no_regress", [
        _step_event(True, "progressive"),
        _step_event(None, "neutral"),
    ], raw_lines=["{not json"])
    # M@half_no_regress and B@majority keep zero event files on purpose
    return root


def _by_arm(report):
    return {row["arm"]: row for row in report["arms"]}


def _digests(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_metric_math_and_deltas(tmp_path):
    report = stage0_report(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    assert [row["arm"] for row in report["arms"]] == [
        "A", "B@half_no_regress", "M@half_no_regress", "B@majority"]
    a = arms["A"]
    assert a["runs"] == 2 and a["scored_runs"] == 1
    assert a["test_mean"] == pytest.approx(0.55)
    assert a["optimization_calls"] == 22 and a["overshoot_calls"] == 1
    bm = arms["B@majority"]
    assert bm["runs"] == 2 and bm["scored_runs"] == 1  # failed seed 1 excluded
    assert bm["test_mean"] == pytest.approx(0.65)
    assert bm["f1_delta_vs_A"] == pytest.approx(0.10)
    assert arms["B@half_no_regress"]["f1_delta_vs_A"] == pytest.approx(0.0)
    assert arms["M@half_no_regress"]["f1_delta_vs_A"] == pytest.approx(-0.10)
    assert arms["M@half_no_regress"]["optimization_calls"] == 9
    assert arms["B@half_no_regress"]["overshoot_calls"] == 2


def test_cost_is_exact_decimal_sum(tmp_path):
    report = stage0_report(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    assert arms["A"]["cost"] == Decimal("0.3")
    assert arms["A"]["comparison_cost"] == Decimal("0.1")
    assert arms["B@majority"]["cost"] == Decimal("0.4")
    assert arms["B@majority"]["cost_missing"] == 0


def test_survival_and_progressive_metrics(tmp_path):
    report = stage0_report(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    a = arms["A"]
    assert a["survival_passed"] == 2 and a["survival_total"] == 3
    assert a["survival_pass_rate"] == pytest.approx(2 / 3)
    assert a["progressive_steps"] == 2 and a["degenerating_steps"] == 1
    assert a["progressive_ratio"] == pytest.approx(2 / 3)
    b = arms["B@half_no_regress"]
    assert b["survival_passed"] == 1 and b["survival_total"] == 1
    assert b["survival_pass_rate"] == pytest.approx(1.0)
    assert b["progressive_ratio"] == pytest.approx(1.0)
    # arms with zero events: no crash, rates None
    m = arms["M@half_no_regress"]
    assert m["survival_total"] == 0 and m["survival_pass_rate"] is None
    assert m["progressive_ratio"] is None and m["progressive_steps"] == 0
    assert arms["B@majority"]["survival_pass_rate"] is None


def test_beat_baseline_section(tmp_path):
    report = stage0_report(_build_run(tmp_path / "run"))
    beat = report["beat_baseline"]
    assert beat["any"] is True
    names = [item["arm"] for item in beat["arms"]]
    assert names == ["B@majority"]  # tie (B@half) and losers excluded
    item = beat["arms"][0]
    assert item["f1_delta_vs_A"] == pytest.approx(0.10)
    assert item["cost_efficiency_test_mean_per_dollar"] == pytest.approx(0.65 / 0.4)
    arm_row = _by_arm(report)["B@majority"]
    assert arm_row["cost_efficiency"] == pytest.approx(0.65 / 0.4)


def test_no_beat_when_nothing_beats_baseline(tmp_path):
    root = tmp_path / "run"
    root.mkdir(parents=True)
    _write_result(root, "hotpotqa_A_b100_s0_t.json", _result_row("A", 0, 0.5))
    for arm in ("B@majority", "B@half_no_regress", "M@half_no_regress"):
        _write_result(root, f"hotpotqa_{arm}_b100_s0_t.json", _result_row(arm, 0, 0.4))
    report = stage0_report(root)
    assert report["beat_baseline"]["status"] == "matched_single_seed"
    assert report["beat_baseline"]["any"] is False
    assert report["beat_baseline"]["arms"] == []


def test_cost_efficiency_guards(tmp_path):
    root = tmp_path / "run"
    root.mkdir(parents=True)
    _write_result(root, "hotpotqa_A_b100_s0_t.json", _result_row("A", 0, 0.5, cost=0.0))
    _write_result(root, "hotpotqa_B@majority_b100_s0_t.json",
                  _result_row("B@majority", 0, None, cost=0.4))
    report = stage0_report(root)
    arms = _by_arm(report)
    assert arms["A"]["cost_efficiency"] is None      # zero cost
    assert arms["B@majority"]["cost_efficiency"] is None  # unscored
    assert report["beat_baseline"]["any"] is None


def test_missing_baseline_arm_gives_none_deltas_without_crash(tmp_path):
    root = tmp_path / "run"
    root.mkdir(parents=True)
    _write_result(root, "hotpotqa_B@majority_b100_s0_t.json",
                  _result_row("B@majority", 0, 0.65))
    report = stage0_report(root)
    arms = _by_arm(report)
    assert arms["B@majority"]["f1_delta_vs_A"] is None
    assert report["baseline_arm"] == "A"
    assert report["beat_baseline"]["any"] is None


def test_single_seed_partial_directory_no_crash(tmp_path):
    root = tmp_path / "run"
    root.mkdir(parents=True)
    _write_result(root, "hotpotqa_A_b100_s0_t.json",
                  _result_row("A", 0, 0.5, opt=10, over=0, cost=0.1))
    _write_events(root, "A", [])
    report = stage0_report(root)  # single seed, empty events, stdev None in audit
    a = _by_arm(report)["A"]
    assert a["runs"] == 1 and a["test_mean"] == pytest.approx(0.5)
    assert a["survival_pass_rate"] is None and a["progressive_ratio"] is None
    text = render_text(report)
    assert "comparison not evaluated" in text


def test_malformed_event_row_warns_without_crash(tmp_path):
    root = _build_run(tmp_path / "run")
    report = stage0_report(root)
    assert any("skipped" in w for w in report["warnings"])
    assert _by_arm(report)["B@half_no_regress"]["survival_passed"] == 1


def test_empty_run_directory(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    report = stage0_report(root)
    assert report["arms"] == []
    assert report["beat_baseline"]["any"] is None
    assert main([str(root)]) == 0
    assert main([str(root), "--json"]) == 0
    assert main([str(root), "--markdown"]) == 0


def test_missing_directory(tmp_path, capsys):
    absent = tmp_path / "absent"
    with pytest.raises(NotADirectoryError):
        stage0_report(absent)
    assert main([str(absent)]) == 2
    assert "not a run directory" in capsys.readouterr().err


def test_read_only_report_and_cli(tmp_path):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    report = stage0_report(root)
    stage0_report(root)
    assert main([str(root)]) == 0
    assert main([str(root), "--markdown"]) == 0
    assert main([str(root), "--json"]) == 0
    assert _digests(root) == before
    assert report["root"] == str(root)


def test_output_formats(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    report = stage0_report(root)
    text = render_text(report)
    assert "f1_delta_vs_A" in text and "beating stock GEPA baseline" in text
    md = render_markdown(report)
    assert md.startswith("| arm |") and " --- " in md
    assert main([str(root), "--markdown"]) == 0
    assert "| arm |" in capsys.readouterr().out
    assert main([str(root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arms"][0]["cost"] == "0.3"
    assert payload["beat_baseline"]["any"] is True


def test_cli_json_is_strictly_read_only_and_exits_zero(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    assert main([str(root), "--json"]) == 0
    json.loads(capsys.readouterr().out)
    assert _digests(root) == before


def _selected_fixture(root):
    root.mkdir()
    for arm, score in (("A", 0.60), ("B@half_no_regress", 0.52),
                       ("M@half_no_regress", 0.56), ("B@majority", 0.58)):
        _write_result(root, f"{arm}-selected.json", _result_row(arm, 0, score, cost=0.03))


def test_archived_success_cannot_reverse_comparison(tmp_path, capsys):
    root = tmp_path / "run"
    _selected_fixture(root)
    assert _by_arm(stage0_report(root))["B@half_no_regress"]["f1_delta_vs_A"] == pytest.approx(-0.08)
    archived = _result_row("B@half_no_regress", 0, 0.92, cost=0.02)
    archived["config_hash"] = "previous-configuration"
    _write_result(root, "B-archived.json", archived)

    report = stage0_report(root)
    b = _by_arm(report)["B@half_no_regress"]
    assert b["test_mean"] == pytest.approx(0.72)  # archive observation, not a comparison
    assert b["cost"] == Decimal("0.05")
    assert b["f1_delta_vs_A"] is None
    assert all(row["cost_efficiency"] is None for row in report["arms"])
    assert report["beat_baseline"] == {"status": "not_evaluated", "any": None, "arms": []}
    assert "comparison not evaluated" in render_text(report).lower()
    assert "comparison not evaluated" in render_markdown(report).lower()
    assert main([str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["beat_baseline"]["any"] is None


@pytest.mark.parametrize("field,value", [("seed", 1), ("budget", 101), ("test_size", 49),
                                         ("benchmark", "unmatched"), ("config_hash", "")])
def test_unmatched_dimensions_do_not_produce_winner(tmp_path, field, value):
    root = tmp_path / "run"
    _selected_fixture(root)
    _write_result(root, "B@majority-selected.json", {**_result_row("B@majority", 0, 0.99), field: value})
    report = stage0_report(root)
    assert report["beat_baseline"]["status"] == "not_evaluated"
    assert all(row["f1_delta_vs_A"] is None for row in report["arms"])


def test_missing_expected_arm_suppresses_winner(tmp_path):
    root = tmp_path / "run"
    _selected_fixture(root)
    (root / "M@half_no_regress-selected.json").unlink()
    _write_result(root, "B@majority-selected.json", _result_row("B@majority", 0, 0.99))
    report = stage0_report(root)
    assert report["beat_baseline"]["status"] == "not_evaluated"
    assert any("M@half_no_regress" in warning for warning in report["warnings"])
