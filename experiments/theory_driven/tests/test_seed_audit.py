"""Offline tests for the read-only seed coverage audit (no sockets, no provider calls)."""

import hashlib
import json
import statistics
from decimal import Decimal

import pytest

from experiments.theory_driven.analysis.seed_audit import audit_seeds, main, render_text


def _write_result(root, name, **overrides):
    row = {
        "benchmark": "hover", "arm": "P", "budget": 10, "seed": 0,
        "status": "success", "message": "", "test_mean": 0.5,
        "budget_stats": {"total_cost": 0.1},
        "artifacts": {},
    }
    row.update(overrides)
    (root / name).write_text(json.dumps(row))
    return name


def _build_run(root):
    root.mkdir(parents=True, exist_ok=True)
    # arm P: seeds 0,1,2 fully covered and scored
    for seed, score in ((0, 0.5), (1, 0.6), (2, 0.7)):
        _write_result(root, f"hover_P_b10_s{seed}_t.json",
                      arm="P", seed=seed, test_mean=score)
    # arm M: only seed 0 covered; seeds 1 and 2 missing across arms
    _write_result(root, "hover_M_b10_s0_t.json", arm="M", seed=0, test_mean=0.4)
    _write_result(root, "hover_M_b10_s1_t.json", arm="M", seed=1,
                  status="error", message="provider: rate limited", test_mean=None)
    # duplicate (arm, seed) rows for P seed 1
    _write_result(root, "hover_P_b10_s1_t2.json", arm="P", seed=1, test_mean=0.9)
    # non-ok status vocabulary
    _write_result(root, "hover_Q_b10_s0_t.json", arm="Q", seed=0,
                  status="cost_limit_exceeded", message="cap", test_mean=None)
    _write_result(root, "hover_R_b10_s0_t.json", arm="R", seed=0, status=None, test_mean=None)
    # costless row and missing cost
    _write_result(root, "hover_S_b10_s0_t.json", arm="S", seed=0, test_mean=0.25,
                  budget_stats={"total_cost": None})
    # not a result row and a canary summary are ignored
    (root / "not_a_result.json").write_text(json.dumps([1, 2, 3]))
    (root / "stage_x_summary.json").write_text(json.dumps({"passed": True, "status": "passed"}))
    return root


def _digests(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _by_arm(report):
    return {row["arm"]: row for row in report["arms"]}


def test_full_coverage_with_expected_seeds(tmp_path):
    root = _build_run(tmp_path / "run")
    report = audit_seeds(root, expected_seeds=[0, 1, 2])

    arms = _by_arm(report)
    assert arms["P"]["missing_seeds"] == []
    # M seed 1 exists only as a failed row; Q/R never succeed; S covers only seed 0
    assert report["missing_seeds"]["M"] == [1, 2]
    assert report["missing_seeds"]["Q"] == [0, 1, 2]
    assert report["expected_seeds"] == [0, 1, 2]
    assert report["reference_seeds"] == [0, 1, 2]


def test_missing_seeds_across_arms_by_union(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    assert report["expected_seeds"] is None
    assert report["reference_seeds"] == [0, 1, 2]
    missing = report["missing_seeds"]
    assert missing["M"] == [1, 2]
    assert "P" not in missing


def test_missing_seeds_reported_per_arm_row(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    assert arms["M"]["missing_seeds"] == [1, 2]
    assert arms["P"]["missing_seeds"] == []


def test_expected_seeds_flag_missing_and_failed_only_seeds(tmp_path):
    root = _build_run(tmp_path / "run")
    report = audit_seeds(root, expected_seeds=[0, 1, 2, 7])
    missing = report["missing_seeds"]
    assert 7 in missing["P"]
    # M seed 1 exists only as a failed row: not covered
    assert missing["M"] == [1, 2, 7]


def test_duplicate_arm_seed_rows_flagged(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    dups = {d["seed"]: d for d in report["duplicates"]}
    assert set(report["duplicates"][0]) >= {"arm", "seed", "count", "files"}
    dup = dups[1]
    assert dup["arm"] == "P" and dup["count"] == 2
    assert len(dup["files"]) == 2
    arms = _by_arm(report)
    assert arms["P"]["duplicate_rows"] == 1
    assert arms["M"]["duplicate_rows"] == 0


def test_non_ok_run_statuses_detected(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    non_ok = {(r["arm"], r["seed"]): r for r in report["non_ok_runs"]}
    assert ("M", 1) in non_ok and non_ok[("M", 1)]["status"] == "error"
    assert ("Q", 0) in non_ok and non_ok[("Q", 0)]["status"] == "cost_limit_exceeded"
    assert ("R", 0) in non_ok and non_ok[("R", 0)]["status"] is None
    assert report["runs_by_status"] == {
        "success": 6, "error": 1, "cost_limit_exceeded": 1, "None": 1}
    arms = _by_arm(report)
    assert arms["M"]["non_ok_runs"] == 1
    assert arms["P"]["non_ok_runs"] == 0
    # failed-only seeds never count as covered
    assert arms["M"]["seed_count"] == 1


def test_only_success_counts_as_ok(tmp_path):
    root = _build_run(tmp_path / "run")
    report = audit_seeds(root)
    arms = _by_arm(report)
    assert arms["Q"]["seed_count"] == 0
    assert arms["Q"]["missing_seeds"] == [0, 1, 2]


def test_per_arm_score_mean_stdev_across_seeds(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    p = arms["P"]
    scores = [0.5, 0.6, 0.7]
    assert p["mean"] == pytest.approx(statistics.mean(scores))
    assert p["stdev"] == pytest.approx(statistics.stdev(scores))
    assert p["min"] == pytest.approx(0.5) and p["max"] == pytest.approx(0.7)
    assert p["scored_seeds"] == 3 and p["unscored_seeds"] == 0
    # duplicate ok row must not double-count the seed's score
    assert p["runs"] == 4 and p["seed_count"] == 3


def test_single_seed_stdev_is_none(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    _write_result(root, "hover_Z_b10_s0_t.json", arm="Z", seed=0, test_mean=0.25)
    report = audit_seeds(root)
    z = _by_arm(report)["Z"]
    assert z["mean"] == pytest.approx(0.25)
    assert z["stdev"] is None


def test_unscored_and_nonfinite_scores_excluded(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    for seed, score in ((0, 0.4), (1, None), (2, float("nan")), (3, True), (4, float("inf"))):
        _write_result(root, f"hover_U_b10_s{seed}_t.json", arm="U", seed=seed, test_mean=score)
    report = audit_seeds(root)
    u = _by_arm(report)["U"]
    assert u["scored_seeds"] == 1
    assert u["unscored_seeds"] == 4
    assert u["mean"] == pytest.approx(0.4)
    assert u["stdev"] is None


def test_costs_are_exact_decimals(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    _write_result(root, "hover_X_b10_s0_t.json", arm="X", seed=0, test_mean=0.1,
                  budget_stats={"total_cost": 0.1})
    _write_result(root, "hover_X_b10_s1_t.json", arm="X", seed=1, test_mean=0.2,
                  budget_stats={"total_cost": 0.2})
    report = audit_seeds(root)
    x = _by_arm(report)["X"]
    assert x["cost"] == Decimal("0.3")
    assert report["cost"]["total"] == Decimal("0.3")
    assert report["cost"]["missing"] == 0


def test_missing_cost_counted(tmp_path):
    report = audit_seeds(_build_run(tmp_path / "run"))
    arms = _by_arm(report)
    assert arms["S"]["cost"] == Decimal("0")
    assert arms["S"]["cost_missing"] == 1
    assert report["cost"]["missing"] >= 1


def test_bool_cost_excluded(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    _write_result(root, "hover_Y_b10_s0_t.json", arm="Y", seed=0, test_mean=0.1,
                  budget_stats={"total_cost": True})
    report = audit_seeds(root)
    assert _by_arm(report)["Y"]["cost"] == Decimal("0")
    assert _by_arm(report)["Y"]["cost_missing"] == 1


def test_read_only_audit(tmp_path):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    audit_seeds(root)
    audit_seeds(root, expected_seeds=[0, 1, 2])
    assert main([str(root)]) == 0
    assert main([str(root), "--json"]) == 0
    assert _digests(root) == before


def test_empty_run_dir_without_error(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    report = audit_seeds(root)
    assert report["runs"] == 0
    assert report["arms"] == []
    assert report["duplicates"] == []
    assert report["non_ok_runs"] == []
    assert report["missing_seeds"] == {}
    assert report["cost"]["total"] == Decimal("0")
    assert main([str(root)]) == 0
    assert main([str(root), "--json"]) == 0


def test_missing_directory_raises_and_cli_returns_two(tmp_path, capsys):
    with pytest.raises(NotADirectoryError):
        audit_seeds(tmp_path / "absent")
    assert main([str(tmp_path / "absent")]) == 2
    assert "not a run directory" in capsys.readouterr().err


def test_cli_json_payload(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert main([str(root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runs"] == 9
    assert payload["cost"]["total"] == "0.8"
    assert payload["duplicates"][0]["arm"] == "P"
    assert payload["missing_seeds"]["M"] == [1, 2]


def test_cli_text_renders_findings(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert main([str(root)]) == 0
    text = capsys.readouterr().out
    assert "per-arm seed coverage" in text
    assert "duplicate (arm, seed) rows" in text
    assert "non-ok runs" in text
    assert "missing seeds" in text
    assert render_text(audit_seeds(root))  # reusable in notebooks


def test_expected_seeds_is_keyword_only(tmp_path):
    root = _build_run(tmp_path / "run")
    with pytest.raises(TypeError):
        audit_seeds(*[root, [0, 1, 2]])


def test_warnings_passthrough(tmp_path):
    root = _build_run(tmp_path / "run")
    (root / "broken.json").write_text("{not json")
    report = audit_seeds(root)
    assert any("unreadable JSON skipped" in w for w in report["warnings"])


def test_default_text_renders_ascii_summary_table(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert main([str(root)]) == 0
    text = capsys.readouterr().out
    assert "per-arm seed coverage" in text
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("arm"))
    assert "runs" in header and "seeds" in header and "mean" in header and "cost" in header
    assert any(set(line) <= set("-") and line for line in lines)


def _clean_run(root):
    root.mkdir(parents=True, exist_ok=True)
    for seed, score in ((0, 0.5), (1, 0.6), (2, 0.7)):
        _write_result(root, f"hover_Z_b10_s{seed}_t.json", arm="Z", seed=seed, test_mean=score)
    return root


def test_cli_expected_seeds_flag(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert main([str(root), "--json", "--expected-seeds", "0,1,2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["expected_seeds"] == [0, 1, 2]
    assert payload["reference_seeds"] == [0, 1, 2]
    assert payload["missing_seeds"]["M"] == [1, 2]


def test_cli_expected_seeds_whitespace_and_negatives(tmp_path, capsys):
    root = _clean_run(tmp_path / "run")
    assert main([str(root), "--json", "--expected-seeds", " 0 , 1 ,-1 "]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["expected_seeds"] == [-1, 0, 1]
    assert payload["missing_seeds"]["Z"] == [-1]


def test_cli_expected_seeds_non_integer_rejected(tmp_path, capsys):
    root = _clean_run(tmp_path / "run")
    with pytest.raises(SystemExit) as exc:
        main([str(root), "--expected-seeds", "0,x"])
    assert exc.value.code == 2
    assert "--expected-seeds" in capsys.readouterr().err


def test_cli_expected_seeds_empty_rejected(tmp_path, capsys):
    root = _clean_run(tmp_path / "run")
    with pytest.raises(SystemExit) as exc:
        main([str(root), "--expected-seeds", ",,"])
    assert exc.value.code == 2


def test_strict_exits_two_on_findings(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert main([str(root), "--strict"]) == 2
    assert main([str(root), "--json", "--strict"]) == 2


def test_strict_clean_run_exits_zero(tmp_path, capsys):
    root = _clean_run(tmp_path / "run")
    assert main([str(root), "--strict", "--expected-seeds", "0,1,2"]) == 0
    assert main([str(root), "--strict"]) == 0


def test_strict_exits_two_on_expected_missing_only(tmp_path, capsys):
    root = _clean_run(tmp_path / "run")
    assert main([str(root), "--strict", "--expected-seeds", "0,1,2,9"]) == 2
