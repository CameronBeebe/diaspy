"""Offline wiring tests: K-Jev in run_stage0 and dynamic stage-0 report arms."""

import json
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM

from experiments.theory_driven.config import ExperimentConfig
from experiments.theory_driven.analysis.stage0_report import (
    stage0_report,
    render_text,
    render_markdown,
)

RUN_ID = "b" * 32
FIXTURE = Path(__file__).parent / "fixtures" / "hotpotqa.json"


def fake_jev_client(payload):
    keys = list(payload["questions"])
    return {
        "model": "jev-1.16.0",
        "answers": {key: {"type": "noul", "noul": 0.7} for key in keys},
        "usage": {"input_tokens": 120, "output_tokens": 0},
    }


def scripted_lms(arm_index: int):
    task = DummyLM([{"answer": "deliberately incorrect"}] * 300)
    reflection = DummyLM(
        [{"new_instruction": "Answer concisely using the retrieved evidence."}] * 100,
        adapter=dspy.JSONAdapter(),
    )
    if arm_index == 2:  # K-Jev: 1-indexed id=1 verifies regression fix; combined dict serves decompose & revise
        critic = DummyLM(
            [{"clauses": [{"id": 1, "text": "Answer the question.", "kind": "procedure"}],
              "revised_clause": "Use supporting paragraphs."}] * 40,
            adapter=dspy.JSONAdapter(),
        )
    else:
        refutations = [{"claim": "Answer unsupported by evidence", "counterexample_ids": [0],
                        "severity": 1.0, "proposed_fix": "Read the supporting paragraphs"}]
        critic = DummyLM(
            [{"refutations": refutations},
             {"new_instruction": "Use supporting paragraphs; output only the answer."}] * 100,
            adapter=dspy.JSONAdapter(),
        )
    return {"task": task, "reflection": reflection, "critic": critic}


@pytest.fixture
def kjev_run(tmp_path, monkeypatch):
    from experiments.theory_driven import harness as harness_module
    monkeypatch.setattr(harness_module, "run_stage_canary", lambda *args, **kwargs: {
        "passed": True, "message": "mocked offline canary", "artifacts": {}, "total_cost": 0.0,
    }, raising=False)
    from experiments.theory_driven.benchmarks import HotpotQABenchmark
    from experiments.theory_driven.harness import ExperimentHarness
    from experiments.theory_driven.run_staged import run_stage0

    config = ExperimentConfig(train_size=1, val_size=1, test_size=1,
                              results_dir=str(tmp_path))
    for arm in config.arms:
        arm.kwargs.update(reflection_minibatch_size=1)
        if arm.name in {"B", "M"}:
            arm.kwargs["max_attempts"] = 1
        if arm.name == "K-Jev":
            arm.kwargs["max_iterations"] = 2
    runs: list = []

    def factory(model_config, seed):
        lms = scripted_lms(len(runs))
        runs.append(lms)
        return lms

    harness = ExperimentHarness(config, lm_factory=factory,
                                benchmark_factory=lambda name: HotpotQABenchmark(name, fixture_path=FIXTURE),
                                jev_client=fake_jev_client)
    stage = config.get_stage_config(0)
    stage.arms = ["A", "B@net_gain", "K-Jev"]
    stage.budgets = [8]
    results = run_stage0(config, harness=harness, stage=stage)
    for result in results:
        result["_test_results_dir"] = str(tmp_path)
    return results


def test_run_stage0_with_kjev_and_net_gain_offline(kjev_run):
    results = kjev_run
    assert [r["arm"] for r in results] == ["A", "B@net_gain", "K-Jev"]
    for result in results:
        assert result["status"] == "success", result
        assert result["test_size"] == len(result["test_scores"]) == 1
    kjev = next(r for r in results if r["arm"] == "K-Jev")
    assert kjev["budget_stats"]["jev_calls"] >= 1
    assert kjev["arm_stats"]["optimizer_log"]


def test_run_stage0_rejects_unknown_and_duplicate_arms(tmp_path):
    from experiments.theory_driven.run_staged import run_stage0

    config = ExperimentConfig(train_size=1, val_size=1, test_size=1,
                              results_dir=str(tmp_path))
    stage = config.get_stage_config(0)
    stage.arms = ["A", "K-Bogus"]
    with pytest.raises(ValueError, match="Unknown arm"):
        run_stage0(config, stage=stage)
    stage.arms = ["A", "A"]
    with pytest.raises(ValueError, match="unique"):
        run_stage0(config, stage=stage)
    stage.arms = []
    with pytest.raises(ValueError, match="at least one arm"):
        run_stage0(config, stage=stage)


def _result_row(arm, seed, test_mean=0.5, opt=10, over=1, cost=0.1):
    return {
        "benchmark": "hotpotqa", "arm": arm, "budget": 100, "seed": seed,
        "status": "success", "message": "", "test_mean": test_mean,
        "test_scores": [test_mean],
        "budget_stats": {"total_cost": cost, "optimization_calls": opt,
                         "optimization_overshoot": over},
        "artifacts": {},
    }


def _write_events(root, arm):
    d = root / "epistemic_events"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"events_{RUN_ID}_{arm}.jsonl").write_text("")


def test_stage0_report_renders_dynamic_arms(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    scores = {"A": [0.5, 0.6], "B@net_gain": [0.7, 0.8],
              "M@net_gain": [0.4, 0.5], "K-Jev": [0.65, 0.75]}
    for arm, values in scores.items():
        for seed, value in enumerate(values):
            row = _result_row(arm, seed, value)
            name = f"hotpotqa_{arm}_b100_s{seed}_t.json"
            (root / name).write_text(json.dumps(row))
        _write_events(root, arm)

    report = stage0_report(str(root), bootstrap_n=100, bootstrap_seed=42)
    arms = [row["arm"] for row in report["arms"]]
    assert arms == ["A", "B@net_gain", "K-Jev", "M@net_gain"]
    by_arm = {row["arm"]: row for row in report["arms"]}
    for arm in ("B@net_gain", "M@net_gain", "K-Jev"):
        row = by_arm[arm]
        assert row["ci_low"] is not None and row["ci_high"] is not None
        assert row["n_paired"] >= 1
        assert row["verdict"] in {"BEATS_A", "WORSE_THAN_A", "INCONCLUSIVE"}
    assert by_arm["B@net_gain"]["verdict"] == "BEATS_A"
    text = render_text(report)
    markdown = render_markdown(report)
    for arm in ("B@net_gain", "M@net_gain", "K-Jev"):
        assert arm in text
        assert arm in markdown


def test_stage0_report_default_arms_unchanged(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    for arm in ("A", "B@half_no_regress", "M@half_no_regress", "B@majority"):
        row = _result_row(arm, 0, 0.5)
        (root / f"hotpotqa_{arm}_b100_s0_t.json").write_text(json.dumps(row))
        _write_events(root, arm)
    report = stage0_report(str(root), bootstrap_n=50, bootstrap_seed=42)
    assert [row["arm"] for row in report["arms"]] == list(
        ("A", "B@half_no_regress", "M@half_no_regress", "B@majority"))
