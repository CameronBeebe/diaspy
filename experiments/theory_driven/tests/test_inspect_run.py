"""Offline tests for the read-only run inspector (no sockets, no provider calls)."""

import hashlib
import json
from decimal import Decimal

import pytest

from experiments.theory_driven.analysis import inspect_run as ir

RUN_ID = "a" * 32
OTHER_ID = "b" * 32


def _write_jsonl(path, rows, raw_lines=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows] + list(raw_lines)
    path.write_text("\n".join(lines) + "\n")


def _build_run(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "hotpotqa_P_b10_s0_ts.json").write_text(json.dumps({
        "benchmark": "hotpotqa", "arm": "P", "budget": 10, "seed": 0, "status": "success",
        "message": "", "test_mean": 0.5,
        "budget_stats": {"total_cost": 0.3},
        "artifacts": {"events": f"epistemic_events/events_{RUN_ID}_P.jsonl",
                      "lm_calls": f"lm_calls/{RUN_ID}_P.jsonl"},
    }))
    (root / "hotpotqa_M@half_no_regress_b10_s0_ts.json").write_text(json.dumps({
        "benchmark": "hotpotqa", "arm": "M@half_no_regress", "budget": 10, "seed": 0,
        "status": "error", "message": "provider: rate limited", "test_mean": None,
        "budget_stats": {"total_cost": None},
    }))
    (root / "stage_x_summary.json").write_text(json.dumps({"passed": True, "status": "passed"}))
    (root / "not_a_result.json").write_text(json.dumps([1, 2, 3]))

    _write_jsonl(root / "lm_calls" / f"{RUN_ID}_P.jsonl", [
        {"role": "task", "model": "m1", "cost": 0.1, "attempt": 1, "error": None},
        {"role": "task", "model": "m1", "cost": 0.2, "attempt": 2, "error": None},
        {"role": "reflection", "model": "m2", "cost": None, "attempt": 1, "error": "boom",
         "retry_kind": "rate_limit", "status_code": 429},
        {"role": "reflection", "model": "m2", "cost": True, "attempt": 1, "error": "bad",
         "status_code": 400},
    ], raw_lines=["{not json"])
    _write_jsonl(root / "lm_calls" / f"{OTHER_ID}_M@half_no_regress.jsonl", [
        {"role": "critic", "model": "m2", "cost": 0.05, "attempt": 1, "error": None},
    ])

    events_dir = root / "epistemic_events"
    _write_jsonl(events_dir / f"events_{RUN_ID}_P.jsonl", [
        {"event_type": "initialization", "metadata": {"arm_name": "P"}},
        {"event_type": "optimization_step", "metadata": {
            "decision_scope": "proposal_survival_admission"}, "step": {
            "decision": {"accepted": True}, "calls_consumed": 3, "cost_consumed": 0.1}},
        {"event_type": "optimization_step", "metadata": {
            "decision_scope": "proposal_survival_admission"}, "step": {
            "decision": {"accepted": False}, "calls_consumed": 2, "cost_consumed": 0.2}},
        {"event_type": "finalization", "metadata": {"status": "error", "message": "x"}},
    ])
    _write_jsonl(events_dir / f"events_{OTHER_ID}_M@half_no_regress.jsonl", [
        {"event_type": "initialization", "metadata": {}},
        {"event_type": "initialization", "metadata": {"decision_scope":
            "proposal_survival_admission", "debate": {"survived": True, "calls_consumed": 4,
                                                       "cost_consumed": 0.25}}},
        {"event_type": "initialization", "metadata": {"decision_scope":
            "gepa_candidate_acceptance", "proposal": {"accepted": True}}},
        {"event_type": "initialization", "metadata": {"decision_scope":
            "gepa_candidate_acceptance", "proposal": {"accepted": None}}},
    ])
    return root


def _digests(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_decimal_costs_are_exact_not_float_sums():
    total = ir.sum_costs([0.1, 0.2])
    assert total["total"] == Decimal("0.3")
    assert total["counted"] == 2 and total["missing"] == 0


def test_missing_nonfinite_and_bool_costs_are_excluded_and_counted():
    result = ir.sum_costs([None, True, float("nan"), float("inf"), "1.0", 2])
    assert result["total"] == Decimal("2")
    assert result["counted"] == 1
    assert result["missing"] == 5


def test_inspect_run_structured_report(tmp_path):
    root = _build_run(tmp_path / "run")
    report = ir.inspect_run(root)

    assert report["overview"]["runs"] == 2
    assert report["overview"]["canary_summaries"] == 1
    assert report["overview"]["lm_attempts"] == 5
    assert any("malformed JSON" in w for w in report["overview"]["warnings"])

    cost = report["cost"]
    assert cost["total"] == Decimal("0.35")  # 0.1 + 0.2 + 0.05; None/True excluded
    assert cost["by_role"]["task"]["total"] == Decimal("0.3")
    assert cost["by_role"]["reflection"]["missing"] == 2
    assert cost["budget_total"] == Decimal("0.3")
    assert cost["budget_missing"] == 1
    assert cost["lm_minus_budget"] == Decimal("0.05")


def test_per_arm_proposal_and_survival_breakdown(tmp_path):
    report = ir.inspect_run(_build_run(tmp_path / "run"))
    arms = {row["arm"]: row for row in report["arms"]}

    p = arms["P"]
    assert (p["proposals"], p["survived"], p["rejected"]) == (2, 1, 1)
    assert p["survival_rate"] == pytest.approx(0.5)
    assert p["calls"] == 5
    assert p["cost"] == Decimal("0.3")

    m = arms["M@half_no_regress"]
    assert (m["proposals"], m["survived"], m["rejected"]) == (1, 1, 0)
    assert m["cost"] == Decimal("0.25")
    assert (m["gepa_candidates"], m["gepa_accepted"], m["gepa_pending"]) == (2, 1, 1)


def test_seed_stability_top_level_and_overview_untouched(tmp_path):
    report = ir.inspect_run(_build_run(tmp_path / "run"))
    assert "seed_stability" not in report["overview"]
    assert set(report) >= {"root", "overview", "cost", "arms", "failures", "runs",
                           "seed_stability"}
    stability = {row["arm"]: row for row in report["seed_stability"]}

    p = stability["P"]
    assert (p["runs"], p["seed_count"], p["scored"], p["missing"]) == (1, 1, 1, 0)
    assert p["min"] == p["max"] == p["mean"] == pytest.approx(0.5)

    m = stability["M@half_no_regress"]
    assert (m["runs"], m["seed_count"], m["scored"], m["missing"]) == (1, 1, 0, 1)
    assert m["min"] is None and m["max"] is None and m["mean"] is None


def test_seed_stability_multi_seed_and_missing_scores():
    report = {"runs": [
        {"arm": "P", "seed": 0, "test_mean": 0.4},
        {"arm": "P", "seed": 1, "test_mean": 0.6},
        {"arm": "P", "seed": 2, "test_mean": None},
        {"arm": "P", "seed": 3, "test_mean": float("nan")},
        {"arm": "P", "seed": 4, "test_mean": True},
        {"arm": "solo", "seed": 0, "test_mean": 0.75},
        {"arm": "empty", "seed": 0, "test_mean": None},
    ]}
    stability = {row["arm"]: row for row in ir.seed_stability(report)}

    p = stability["P"]
    assert (p["runs"], p["seed_count"], p["scored"], p["missing"]) == (5, 5, 2, 3)
    assert p["min"] == pytest.approx(0.4)
    assert p["max"] == pytest.approx(0.6)
    assert p["mean"] == pytest.approx(0.5)

    solo = stability["solo"]
    assert (solo["scored"], solo["missing"]) == (1, 0)
    assert solo["min"] == solo["max"] == solo["mean"] == pytest.approx(0.75)

    empty = stability["empty"]
    assert (empty["scored"], empty["missing"]) == (0, 1)
    assert empty["min"] is None and empty["max"] is None and empty["mean"] is None


def test_seed_stability_empty_report():
    assert ir.seed_stability({"runs": []}) == []
    assert ir.seed_stability({}) == []


def test_failure_slices(tmp_path):
    report = ir.inspect_run(_build_run(tmp_path / "run"))
    failures = report["failures"]
    assert failures["runs_by_status"] == {"success": 1, "error": 1}
    assert failures["top_run_messages"] == [("provider: rate limited", 1)]
    assert failures["lm_failed_attempts"] == 2
    kinds = {(r["role"], r["kind"], r["status_code"]): r["count"]
             for r in failures["lm_errors_by_role_kind_status"]}
    assert kinds == {("reflection", "rate_limit", "429"): 1, ("reflection", "fatal", "400"): 1}
    assert failures["finalizations_not_success"][0]["message"] == "x"


def test_failure_by_status_code_counts_codes_and_kinds(tmp_path):
    report = ir.inspect_run(_build_run(tmp_path / "run"))
    rows = report["failures"]["lm_calls_by_status_code"]
    by_key = {(r["status_code"], r["retry_kind"]): r["count"] for r in rows}
    # fixture: P rows 1-2 carry no code/kind, row3 429/rate_limit, row4 400/no kind,
    # M critic row carries no code/kind
    assert by_key == {(None, None): 3, (429, "rate_limit"): 1, (400, None): 1}
    assert rows == sorted(rows, key=lambda r: (r["status_code"] is None,
                                               str(r["status_code"]), str(r["retry_kind"] or "")))


def test_failure_by_status_code_is_safe_on_missing_and_non_int_codes():
    rows = ir.failure_by_status_code({"lm_calls": [
        {"status_code": 500, "retry_kind": "transient"},
        {"status_code": 500, "retry_kind": "transient"},
        {"retry_kind": "rate_limit"},                      # missing code
        {"status_code": "500"},                           # string code
        {"status_code": 429.0},                           # float code
        {"status_code": True},                            # bool code
        {"status_code": 404},                             # missing retry_kind
        {"status_code": None, "retry_kind": None},
    ]})
    by_key = {(r["status_code"], r["retry_kind"]): r["count"] for r in rows}
    assert by_key == {(500, "transient"): 2, (None, "rate_limit"): 1,
                      ("500", None): 1, ("429.0", None): 1, ("True", None): 1,
                      (404, None): 1, (None, None): 1}
    assert ir.failure_by_status_code({"lm_calls": []}) == []


def test_failures_section_renders_status_code_breakdown(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--section", "failures"]) == 0
    text = capsys.readouterr().out
    assert "lm calls by status code / retry kind:" in text
    assert "status_code" in text and "retry_kind" in text
    assert "429" in text and "rate_limit" in text

    assert ir.main([str(root), "--json", "--section", "failures"]) == 0
    payload = json.loads(capsys.readouterr().out)
    rows = payload["failures"]["lm_calls_by_status_code"]
    by_key = {(r["status_code"], r["retry_kind"]): r["count"] for r in rows}
    assert by_key == {(None, None): 3, (429, "rate_limit"): 1, (400, None): 1}


def test_inspection_is_read_only(tmp_path):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    ir.inspect_run(root)
    ir.main([str(root), "--json"])
    ir.main([str(root)])
    assert _digests(root) == before


def test_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        ir.inspect_run(tmp_path / "absent")


def test_cli_json_and_text(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--json", "--section", "cost"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cost"]["total"] == "0.35"
    assert set(payload) == {"root", "cost"}

    assert ir.main([str(root), "--section", "arms"]) == 0
    text = capsys.readouterr().out
    assert "survival_rate" in text and "M@half_no_regress" in text

    assert ir.main([str(tmp_path / "missing")]) == 2
    assert "not a run directory" in capsys.readouterr().err


def test_summary_table_projects_columns():
    rows = ir.summary_table([{"a": 1, "b": 2}], ["b", "c"])
    assert rows == [{"b": 2, "c": None}]


def test_empty_run_dir_yields_zero_report_without_error(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    report = ir.inspect_run(root)

    assert report["overview"]["runs"] == 0
    assert report["overview"]["lm_attempts"] == 0
    assert report["overview"]["warnings"] == []
    assert report["cost"]["total"] == Decimal("0")
    assert report["arms"] == []
    assert report["failures"]["runs_by_status"] == {}

    assert ir.main([str(root), "--csv"]) == 0


def test_csv_writes_per_arm_table_to_stdout_only(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    assert ir.main([str(root), "--csv"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(ir.ARM_COLUMNS)
    rows = {line.split(",")[0]: line.split(",") for line in lines[1:]}
    assert set(rows) == {"P", "M@half_no_regress"}
    p = dict(zip(ir.ARM_COLUMNS, rows["P"]))
    assert p["proposals"] == "2" and p["cost"] == "0.3" and p["survival_rate"] == "0.5"
    assert _digests(root) == before


def test_csv_and_json_are_mutually_exclusive(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    with pytest.raises(SystemExit) as exc:
        ir.main([str(root), "--csv", "--json"])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_empty_run_dir_csv_has_header_only(tmp_path, capsys):
    root = tmp_path / "empty"
    root.mkdir()
    assert ir.main([str(root), "--csv"]) == 0
    assert capsys.readouterr().out.splitlines() == [",".join(ir.ARM_COLUMNS)]


# --------------------------------------------------------------------------- filters / jsonl

def test_arm_filter_restricts_report(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--arm", "P", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    arms = [row["arm"] for row in payload["arms"]]
    assert arms == ["P"]
    runs = [row["arm"] for row in payload["runs"]]
    assert runs == ["P"]
    assert set(payload["cost"]["by_arm"]) == {"P"}
    assert payload["overview"]["runs"] == 1

    assert ir.main([str(root), "--arm", "P"]) == 0
    text = capsys.readouterr().out
    assert "M@half_no_regress" not in text


def test_repeatable_arm_filter_keeps_multiple_arms(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--arm", "P", "--arm", "M@half_no_regress", "--jsonl"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    arms = {json.loads(line)["arm"] for line in lines}
    assert arms == {"P", "M@half_no_regress"}


def test_unknown_arm_filter_yields_empty_report(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--arm", "nope", "--jsonl"]) == 0
    assert capsys.readouterr().out.splitlines() == []
    assert ir.main([str(root), "--arm", "nope", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arms"] == []
    assert payload["cost"]["total"] == "0"
    assert payload["overview"]["lm_attempts"] == 0


def test_status_code_filter_keeps_only_matching_lm_rows(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--status-code", "429", "--status-code", "400", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    rows = payload["failures"]["lm_calls_by_status_code"]
    by_key = {(r["status_code"], r["retry_kind"]): r["count"] for r in rows}
    assert by_key == {(429, "rate_limit"): 1, (400, None): 1}
    assert payload["overview"]["lm_attempts"] == 2
    # kept rows carry no countable cost: None and True are missing costs
    assert payload["cost"]["total"] == "0"
    assert payload["cost"]["counted"] == 0
    assert payload["cost"]["missing"] == 2


def test_status_code_filter_excludes_rows_without_code(tmp_path):
    root = _build_run(tmp_path / "run")
    report = ir.inspect_run(root, status_codes=[429])
    assert report["overview"]["lm_attempts"] == 1
    rows = report["failures"]["lm_calls_by_status_code"]
    assert [(r["status_code"], r["retry_kind"], r["count"]) for r in rows] == [(429, "rate_limit", 1)]
    cost = report["cost"]
    assert cost["counted"] == 0 and cost["missing"] == 1
    assert cost["total"] == Decimal("0")


def test_status_code_filter_no_match_drops_all_lm_rows(tmp_path):
    root = _build_run(tmp_path / "run")
    report = ir.inspect_run(root, status_codes=[500])
    assert report["overview"]["lm_attempts"] == 0
    assert report["cost"]["total"] == Decimal("0")
    assert report["failures"]["lm_errors_by_role_kind_status"] == []


def test_arm_and_status_code_filters_compose(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--arm", "P", "--status-code", "429", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["arm"] for row in payload["arms"]] == ["P"]
    rows = payload["failures"]["lm_calls_by_status_code"]
    by_key = {(r["status_code"], r["retry_kind"]): r["count"] for r in rows}
    assert by_key == {(429, "rate_limit"): 1}


def test_non_int_status_code_rejected(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    with pytest.raises(SystemExit) as exc:
        ir.main([str(root), "--status-code", "abc"])
    assert exc.value.code == 2
    assert "invalid int value" in capsys.readouterr().err


def test_jsonl_is_mutually_exclusive_with_json_and_csv(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    for other in ("--json", "--csv"):
        with pytest.raises(SystemExit) as exc:
            ir.main([str(root), other, "--jsonl"])
        assert exc.value.code == 2
        assert "not allowed with argument" in capsys.readouterr().err


def test_jsonl_one_compact_line_per_arm_with_exact_costs(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--jsonl"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 2
    for line in lines:
        assert "\n" not in line
        assert line.count("{") == 1 and ", " not in line and ": " not in line
        row = json.loads(line)
        assert row["cost"] == str(Decimal(row["cost"]))  # exact decimal string
        Decimal(row["cost"])  # parses back exactly
    by_arm = {json.loads(line)["arm"]: json.loads(line) for line in lines}
    assert Decimal(by_arm["P"]["cost"]) == Decimal("0.3")
    assert Decimal(by_arm["M@half_no_regress"]["cost"]) == Decimal("0.25")
    assert by_arm["P"]["survival_rate"] == 0.5
    assert set(by_arm["P"]) == set(ir.ARM_COLUMNS)


def test_jsonl_respects_arm_filter_order_sorted(tmp_path, capsys):
    root = _build_run(tmp_path / "run")
    assert ir.main([str(root), "--arm", "M@half_no_regress", "--jsonl"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["arm"] == "M@half_no_regress"


def test_filtered_inspection_is_read_only(tmp_path):
    root = _build_run(tmp_path / "run")
    before = _digests(root)
    ir.inspect_run(root, arms=["P"], status_codes=[429])
    ir.main([str(root), "--arm", "P", "--jsonl"])
    ir.main([str(root), "--status-code", "429", "--jsonl"])
    ir.main([str(root), "--arm", "P", "--status-code", "400", "--csv"])
    assert _digests(root) == before


def test_apply_filters_noop_without_filters():
    data = {"results": [{"arm": "P"}], "lm_calls": [{"_arm": "P", "status_code": 429}],
            "events": [{"_arm": "P"}], "canaries": [], "ledger": [], "warnings": []}
    assert ir.apply_filters(data) is data
    assert ir.apply_filters(data, arms=None, status_codes=None) is data


def test_arm_filter_scopes_canary_and_ledger_rows(tmp_path):
    root = _build_run(tmp_path / "run")
    (root / "stage_y_summary.json").write_text(json.dumps(
        {"passed": True, "status": "passed", "arm": "M@half_no_regress"}))
    (root / "ledger.jsonl").write_text("\n".join([
        json.dumps({"arm": "P", "cost": 0.1}),
        json.dumps({"arm": "M@half_no_regress", "cost": 0.2}),
        json.dumps({"note": "unattributable"}),
    ]) + "\n")
    report = ir.inspect_run(root, arms=["P"])
    assert report["overview"]["canary_summaries"] == 1  # unattributable canary kept
    assert report["overview"]["ledger_rows"] == 2
    full = ir.inspect_run(root)
    assert full["overview"]["canary_summaries"] == 2
    assert full["overview"]["ledger_rows"] == 3

