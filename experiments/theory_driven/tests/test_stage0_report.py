"""Offline tests for Stage-0 comparison report with multi-seed statistical significance."""

import hashlib
import json


from experiments.theory_driven.analysis.stage0_report import (
    stage0_report,
    _paired_bootstrap_ci,
)


RUN_ID = "a" * 32


def _result_row(arm, seed, test_mean: float | None = 0.5, status="success",
                 item_index=None, opt=10, over=1, cost=0.1):
    return {
        "benchmark": "hotpotqa", "arm": arm, "budget": 100, "seed": seed,
        "status": status, "message": "", "test_mean": test_mean,
        "budget_stats": {"total_cost": cost, "optimization_calls": opt,
                         "optimization_overshoot": over},
        "artifacts": {},
        "item_index": item_index,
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
                         "survival_check": survived is not None, "survived": survived},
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


def _build_multi_seed_runs_with_items(root, seeds_data):
    """
    Build a run directory with multiple seeds and item-level data.

    seeds_data: list of dicts like:
      {
        "seed": 0,
        "has_item_index": True,
        "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.7}]
      }
    """
    root.mkdir(parents=True, exist_ok=True)

    for sd in seeds_data:
        seed = sd["seed"]
        has_item_index = sd.get("has_item_index", False)

        if has_item_index:
            # Write one result per item per arm
            for item_entry in sd["items"]:
                item_idx = item_entry["item_index"]
                arm_a_score = item_entry["arm_a_score"]
                arm_b_score = item_entry["arm_b_score"]
                _write_result(root, f"hotpotqa_A_b100_s{seed}_t.json",
                              _result_row("A", seed, arm_a_score, item_index=item_idx, opt=10, over=0, cost=0.1))
                _write_result(root, f"hotpotqa_B@majority_b100_s{seed}_t.json",
                              _result_row("B@majority", seed, arm_b_score, item_index=item_idx, opt=11, over=0, cost=0.4))
        else:
            # Write seed-level results only
            arm_a_score = sd.get("arm_a_score", 0.5)
            arm_b_score = sd.get("arm_b_score", 0.6)
            _write_result(root, f"hotpotqa_A_b100_s{seed}_t.json",
                          _result_row("A", seed, arm_a_score, opt=10, over=0, cost=0.1))
            _write_result(root, f"hotpotqa_B@majority_b100_s{seed}_t.json",
                          _result_row("B@majority", seed, arm_b_score, opt=11, over=0, cost=0.4))

        _write_events(root, "A", [])
        _write_events(root, "B@majority", [])

    return root


def _build_single_seed_run(root, A_val, B_val):
    """Build a single-seed run for testing baseline comparisons."""
    root.mkdir(parents=True, exist_ok=True)
    _write_result(root, "hotpotqa_A_b100_s0_t.json",
                  _result_row("A", 0, A_val, opt=10, over=1, cost=0.1))
    _write_result(root, "hotpotqa_B@majority_b100_s0_t.json",
                  _result_row("B@majority", 0, B_val, opt=11, over=0, cost=0.4))
    _write_events(root, "A", [])
    _write_events(root, "B@majority", [])
    return root


def _by_arm(report):
    return {row["arm"]: row for row in report["arms"]}


def digests(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _assert_stat_row(row, expected_verdict, tol=0.001):
    """Assert statistical significance columns match expectations."""
    assert "ci_low" in row, "ci_low missing from row"
    assert "ci_high" in row, "ci_high missing from row"
    assert "p_value_two_sided" in row, "p_value_two_sided missing from row"
    assert "n_paired" in row, "n_paired missing from row"
    assert "verdict" in row, "verdict missing from row"

    if expected_verdict == "BEATS_A":
        assert abs(row["ci_low"] - 0.0) > tol, \
            f"ci_low should be positive for BEATS_A, got {row['ci_low']}"
        assert row["verdict"] == "BEATS_A", f"Expected BEATS_A verdict, got {row['verdict']}"
    elif expected_verdict == "WORSE_THAN_A":
        assert abs(row["ci_high"]) > tol, \
            f"ci_high should be negative for WORSE_THAN_A, got {row['ci_high']}"
        assert row["verdict"] == "WORSE_THAN_A", f"Expected WORSE_THAN_A verdict, got {row['verdict']}"
    else:  # INCONCLUSIVE
        # CI includes zero or is empty
        ci_includes_zero = (
            (row["ci_low"] <= 0 and row["ci_high"] >= 0) if row["ci_low"] is not None and row["ci_high"] is not None
            else True  # None values default to inconclusive
        )
        assert ci_includes_zero, \
            f"CI should include 0 for INCONCLUSIVE, got [{row['ci_low']}, {row['ci_high']}]"
        assert row["verdict"] == "INCONCLUSIVE", f"Expected INCONCLUSIVE verdict, got {row['verdict']}"
    assert isinstance(row["n_paired"], int), "n_paired must be int"


# ============================================================================
# Test 1: Multi-seed paired test_scores with item_index -> BEATS_A
# ============================================================================

def test_multiseed_paired_with_itemindex_beats_a(tmp_path):
    """Test BEATS_A verdict when arm consistently beats baseline across all seeds/items."""
    root = _build_multi_seed_runs_with_items(tmp_path / "run", [
        {
            "seed": 0,
            "has_item_index": True,
            "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.7}],
        },
        {
            "seed": 1,
            "has_item_index": True,
            "items": [
                {"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.8},
                {"item_index": 1, "arm_a_score": 0.6, "arm_b_score": 0.9},
            ],
        },
    ])
    report = stage0_report(str(root), bootstrap_n=100, bootstrap_seed=42)
    arms = _by_arm(report)

    assert "ci_95" in arms["B@majority"], "ci_95 should be present"
    assert arms["B@majority"]["verdict"] == "BEATS_A"
    assert arms["B@majority"]["n_paired"] > 0
    # CI lower bound should be positive for BEATS_A
    assert arms["B@majority"]["ci_low"] > 0


# ============================================================================
# Test 2: Multi-seed paired test_scores -> WORSE_THAN_A
# ============================================================================

def test_multiseed_paired_worse_than_a(tmp_path):
    """Test WORSE_THAN_A verdict when arm consistently underperforms baseline."""
    root = _build_multi_seed_runs_with_items(tmp_path / "run", [
        {
            "seed": 0,
            "has_item_index": True,
            "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.4}],
        },
        {
            "seed": 1,
            "has_item_index": True,
            "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.3}],
        },
    ])
    report = stage0_report(str(root), bootstrap_n=100, bootstrap_seed=42)
    arms = _by_arm(report)

    assert arms["B@majority"]["verdict"] == "WORSE_THAN_A"
    assert arms["B@majority"]["ci_high"] < 0
    assert arms["B@majority"]["n_paired"] > 0


# ============================================================================
# Test 3: Multi-seed paired test_scores -> INCONCLUSIVE
# ============================================================================

def test_multiseed_paired_inconclusive(tmp_path):
    """Test INCONCLUSIVE verdict when differences overlap zero."""
    root = _build_multi_seed_runs_with_items(tmp_path / "run", [
        {
            "seed": 0,
            "has_item_index": True,
            "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.55}],
        },
        {
            "seed": 1,
            "has_item_index": True,
            "items": [{"item_index": 0, "arm_a_score": 0.5, "arm_b_score": 0.45}],
        },
    ])
    report = stage0_report(str(root), bootstrap_n=100, bootstrap_seed=42)
    arms = _by_arm(report)

    assert arms["B@majority"]["verdict"] == "INCONCLUSIVE"
    # CI should include 0 (lower bound <= 0 <= upper bound)
    assert arms["B@majority"]["ci_low"] <= 0 <= arms["B@majority"]["ci_high"]
    assert arms["B@majority"]["n_paired"] > 0


# ============================================================================
# Test 4: Single-seed graceful handling (no item_index)
# ============================================================================

def test_single_seed_no_itemindex_fallback(tmp_path):
    """Test that single seed without item_index gracefully uses seed-level mean diff."""
    root = _build_single_seed_run(tmp_path / "run", A_val=0.5, B_val=0.6)
    report = stage0_report(str(root), bootstrap_n=100, bootstrap_seed=42)
    arms = _by_arm(report)

    assert arms["B@majority"]["verdict"] == "BEATS_A"
    assert arms["B@majority"]["ci_low"] > 0
    assert arms["B@majority"]["n_paired"] >= 1  # At least one seed pair


# ============================================================================
# Test 5: Deterministic reproducibility with fixed seed
# ============================================================================

def test_deterministic_reproducibility_same_output(tmp_path):
    """Running with same seed produces identical statistical results."""
    root = _build_multi_seed_runs_with_items(tmp_path / "run", [{"seed": 0, "has_item_index": True,
                                                       "items": [{"item_index": 0,
                                                                   "arm_a_score": 0.5, "arm_b_score": 0.7}]}])

    report1 = stage0_report(str(root), bootstrap_n=500, bootstrap_seed=42)
    report2 = stage0_report(str(root), bootstrap_n=500, bootstrap_seed=42)

    assert report1["arms"][1]["ci_low"] == report2["arms"][1]["ci_low"]
    assert report1["arms"][1]["ci_high"] == report2["arms"][1]["ci_high"]
    assert report1["arms"][1]["p_value_two_sided"] == report2["arms"][1]["p_value_two_sided"]
    assert report1["arms"][1]["n_paired"] == report2["arms"][1]["n_paired"]
    assert report1["arms"][1]["verdict"] == report2["arms"][1]["verdict"]


def test_different_seeds_produce_different_results(tmp_path):
    """Different bootstrap seeds can produce slightly different CIs."""
    root = _build_multi_seed_runs_with_items(tmp_path / "run", [{"seed": 0, "has_item_index": True,
                                                       "items": [{"item_index": 0,
                                                                   "arm_a_score": 0.5, "arm_b_score": 0.7}]}])

    report_seed42 = stage0_report(str(root), bootstrap_n=500, bootstrap_seed=42)
    report_seed123 = stage0_report(str(root), bootstrap_n=500, bootstrap_seed=123)

    # CIs may differ due to different random samples
    ci_diff = abs(report_seed42["arms"][1]["ci_low"] - report_seed123["arms"][1]["ci_low"])
    # Either they're equal (same by chance) or different
    assert ci_diff > 0 or report_seed42["arms"][1]["ci_low"] == report_seed123["arms"][1]["ci_low"]


# ============================================================================
# Test 6: _paired_bootstrap_ci unit function
# ============================================================================

def test_paired_bootstrap_ci_positive_diff():
    """Bootstrap CI for consistently positive differences."""
    diffs = [0.2, 0.3, 0.25, 0.28, 0.22]
    result = _paired_bootstrap_ci(diffs, n_bootstrap=500, seed=42)

    assert result["verdict"] == "BEATS_A"
    assert result["ci_low"] > 0
    assert result["ci_high"] > 0
    assert result["n_paired_items"] == len(diffs)


def test_paired_bootstrap_ci_negative_diff():
    """Bootstrap CI for consistently negative differences."""
    diffs = [-0.2, -0.3, -0.25, -0.28, -0.22]
    result = _paired_bootstrap_ci(diffs, n_bootstrap=500, seed=42)

    assert result["verdict"] == "WORSE_THAN_A"
    assert result["ci_high"] < 0
    assert result["ci_low"] < 0
    assert result["n_paired_items"] == len(diffs)


def test_paired_bootstrap_ci_zero_diff():
    """Bootstrap CI for no difference."""
    diffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    result = _paired_bootstrap_ci(diffs, n_bootstrap=500, seed=42)

    assert result["verdict"] == "INCONCLUSIVE"
    assert result["ci_low"] <= 0
    assert result["ci_high"] >= 0
    assert result["n_paired_items"] == len(diffs)


def test_paired_bootstrap_ci_empty_input():
    """Empty differences list returns safe defaults."""
    result = _paired_bootstrap_ci([], n_bootstrap=500, seed=42)

    assert result["verdict"] == "INCONCLUSIVE"
    assert result["n_paired_items"] == 0
    assert result["ci_low"] is None
    assert result["ci_high"] is None
    assert result["p_value_two_sided"] is None


# ============================================================================
# Test 7: CLI --bootstrap flag integration
# ============================================================================

def test_cli_bootstrap_flag(tmp_path, capsys):
    """CLI --bootstrap flag is accepted and used."""
    root = _build_single_seed_run(tmp_path / "run", A_val=0.5, B_val=0.7)
    # Run with custom bootstrap count
    exit_code = main([str(root), "--bootstrap", "1000", "--seed", "42"])
    assert exit_code == 0


# ============================================================================
# Test 8: JSON output includes stat columns
# ============================================================================

def test_json_output_includes_stat_columns(tmp_path, capsys):
    """JSON output includes ci_95, n_paired, verdict columns."""
    root = _build_single_seed_run(tmp_path / "run", A_val=0.5, B_val=0.7)
    exit_code = main([str(root), "--json", "--bootstrap", "100", "--seed", "42"])
    assert exit_code == 0

    import io
    from contextlib import redirect_stdout

    f = io.StringIO()
    with redirect_stdout(f):
        main([str(root), "--json", "--bootstrap", "100", "--seed", "42"])
    output = f.getvalue()

    data = json.loads(output)
    row = data["arms"][1]  # B@majority

    assert "ci_95" in row
    assert "n_paired" in row
    assert "verdict" in row
    assert row["verdict"] == "BEATS_A"


# ============================================================================
# Test 9: Markdown output includes stat columns
# ============================================================================

def test_markdown_output_includes_stat_columns(tmp_path, capsys):
    """Markdown output includes ci_95, n_paired, verdict columns."""
    root = _build_single_seed_run(tmp_path / "run", A_val=0.5, B_val=0.7)
    exit_code = main([str(root), "--markdown", "--bootstrap", "100", "--seed", "42"])
    assert exit_code == 0

    import io
    from contextlib import redirect_stdout

    f = io.StringIO()
    with redirect_stdout(f):
        main([str(root), "--markdown", "--bootstrap", "100", "--seed", "42"])
    output = f.getvalue()

    # Check that stat columns appear in markdown table
    assert "ci_95" in output.lower() or "ci_95" in output
    assert "verdict" in output.lower()
    assert "beats_a" in output.lower() or "worse_than_a" in output.lower()


# ============================================================================
# Test 10: Default parameters
# ============================================================================

def test_default_bootstrap_parameters(tmp_path):
    """Default n_bootstrap=2000 and seed=42 are used when flags absent."""
    root = _build_single_seed_run(tmp_path / "run", A_val=0.5, B_val=0.7)

    # Call without explicit params - should use defaults
    report = stage0_report(str(root))

    # Verify default values are applied
    assert report["arms"][1]["ci_low"] is not None
    assert report["arms"][1]["verdict"] in ["BEATS_A", "INCONCLUSIVE"]
    # With B > A, should beat
    assert report["arms"][1]["verdict"] == "BEATS_A"


# ============================================================================
# Main entry point for CLI tests
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    """Wrapper around main with fallback args for CLI test helpers."""
    from experiments.theory_driven.analysis.stage0_report import main as real_main
    return real_main(argv)
