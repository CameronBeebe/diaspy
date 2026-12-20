"""Offline tests for the net_gain survival policy, K-Jev TypeSafe wiring, and --arms."""

import dspy
from dspy.utils import DummyLM
import pytest

from experiments.theory_driven.arms import survival as survival_module
from experiments.theory_driven.arms.bayesian_popperian import (
    BayesianPopperianOptimizer,
    Clause,
    JEV_MODEL,
    JEV_COST_PER_MILLION_INPUT,
)
from experiments.theory_driven.config.budget_tracker import BudgetTracker
from experiments.theory_driven.config.variants import parse_arm_variant, POLICIES
from experiments.theory_driven import run_staged
from typing import Any, cast


def make_evidence(role, parent, rewrite, question="q", reference=None, vacuous_zero=False):
    return survival_module.Evidence(question, role, parent, rewrite, [], reference)


# ---------------- net_gain policy ----------------

def test_net_gain_admits_progressive_rewrite():
    evidence = [
        make_evidence("counterexample", 0.2, 0.9, "c0"),
        make_evidence("regression", 0.8, 0.7, "r0"),  # -0.1 delta, kept within no eps band? 0.7 < 0.8-0 -> not needed for net_gain
    ]
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    # net = (0.9 - 0.2) + (0.7 - 0.8) = 0.6 > 0
    assert admitted is True
    assert rationale["reason"] == "passed"
    assert rationale["net_delta"] == pytest.approx(0.6)
    assert rationale["counterexamples_fixed"] == 1


def test_net_gain_rejects_when_regressions_outweigh_fixes():
    evidence = [
        make_evidence("counterexample", 0.2, 0.6, "c0"),   # +0.4
        make_evidence("regression", 0.9, 0.3, "r0"),       # -0.6
    ]
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    assert admitted is False
    assert rationale["reason"] == "insufficient_net_gain"
    assert rationale["net_delta"] == pytest.approx(-0.2)


def test_net_gain_tie_break_requires_strictly_positive_margin():
    # net_delta exactly == eps must NOT admit (strict inequality).
    evidence = [
        make_evidence("counterexample", 0.2, 0.7, "c0"),   # +0.5
        make_evidence("regression", 0.8, 0.3, "r0"),       # -0.5
    ]
    admitted, rationale = survival_module.get_policy("net_gain", eps=0.0)(evidence)
    assert admitted is False
    assert rationale["net_delta"] == pytest.approx(0.0)
    admitted, rationale = survival_module.get_policy("net_gain", eps=0.1)(evidence)
    assert admitted is False
    # Same evidence, negative-eps impossible; use a positive margin case against eps.
    evidence = [make_evidence("counterexample", 0.2, 0.75, "c0")]  # +0.55
    admitted, rationale = survival_module.get_policy("net_gain", eps=0.5)(evidence)
    assert admitted is True
    admitted, rationale = survival_module.get_policy("net_gain", eps=0.6)(evidence)
    assert admitted is False


def test_net_gain_requires_fixed_counterexample():
    evidence = [make_evidence("counterexample", 0.5, 0.5, "c0")]  # no improvement
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    assert admitted is False
    assert rationale["counterexamples_fixed"] == 0


def test_net_gain_requires_counterexample():
    evidence = [make_evidence("regression", 0.8, 0.9, "r0")]
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    assert admitted is False
    assert rationale["reason"] == "no_corroborated_counterexample"


def test_net_gain_ignores_vacuous_regression_items():
    # Vacuous regression (reference == 0) contributes no delta.
    evidence = [
        make_evidence("counterexample", 0.2, 0.6, "c0"),  # +0.4
        make_evidence("regression", 0.0, 0.0, "r0"),      # vacuous, excluded
    ]
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    assert admitted is True
    assert rationale["net_delta"] == pytest.approx(0.4)


def test_net_gain_uses_archive_reference_and_rewrite_deltas():
    evidence = [
        make_evidence("counterexample", 0.2, 0.8, "c0"),   # +0.6
        make_evidence("archive", 0.9, 0.4, "a0", reference=0.9),  # -0.5 vs reference
        make_evidence("defense", 0.5, 0.6, "d0"),          # +0.1
    ]
    admitted, rationale = survival_module.get_policy("net_gain")(evidence)
    assert admitted is True
    assert rationale["net_delta"] == pytest.approx(0.2)


def test_net_gain_registered_in_get_policy_and_variants():
    assert "net_gain" in POLICIES
    policy = survival_module.get_policy("net_gain")
    assert policy.name == "net_gain"
    assert parse_arm_variant("B@net_gain") == ("B", "net_gain")
    assert parse_arm_variant("M@net_gain") == ("M", "net_gain")
    with pytest.raises(ValueError):
        parse_arm_variant("A@net_gain")
    with pytest.raises(ValueError):
        parse_arm_variant("B@bogus")


def test_existing_policies_untouched():
    for name in ("strict", "majority", "veto", "half_no_regress"):
        policy = survival_module.get_policy(name)
        assert policy.name == name
    admitted, rationale = survival_module.get_policy("strict")(
        [make_evidence("counterexample", 0.3, 0.6, "c0")])
    assert admitted is True
    assert "net_delta" not in rationale


# ---------------- K-Jev TypeSafe wiring (offline) ----------------

def make_optimizer(jev_client, **kwargs):
    tracker = BudgetTracker(max_units=100)
    task_lm = cast(Any, DummyLM([{"answer": "x"}]))
    return BayesianPopperianOptimizer(
        program=dspy.Predict("question -> answer"),
        metric=lambda *args, **kwargs: type("R", (), {"score": 1.0})(),
        trainset=[],
        valset=[],
        task_lm=task_lm,
        reflection_lm=task_lm,
        budget_tracker=tracker,
        credence_method="jev",
        jev_client=jev_client,
        **kwargs,
    ), tracker


def clauses():
    return [
        Clause(id=0, text="Read the context carefully.", kind="procedure"),
        Clause(id=1, text="Answer with a single token.", kind="format"),
        Clause(id=2, text="Prefer recent evidence.", kind="heuristic"),
    ]


def test_jev_sends_one_batched_noul_question_per_clause():
    seen = {}

    def fake_client(payload):
        seen["payload"] = payload
        return {
            "model": "jev-1.16.0",
            "answers": {
                "c0": {"type": "noul", "noul": 0.7},
                "c1": {"type": "noul", "noul": 0.2},
                "c2": {"type": "noul", "noul": 0.9},
            },
            "usage": {"input_tokens": 1234, "output_tokens": 56},
        }

    optimizer, tracker = make_optimizer(fake_client)
    credences = optimizer.estimate_credences(clauses(), "trace-dump")

    payload = seen["payload"]
    assert payload["model"] == "jev-1.16.0" == JEV_MODEL
    assert payload["state"]["traces"] == "trace-dump"
    assert len(payload["questions"]) == 3
    for clause in clauses():
        key = f"c{clause.id}"
        question = payload["questions"][key]
        assert question["type"] == "noul"
        assert clause.text in question["instructions"]
    assert credences == [pytest.approx(0.7), pytest.approx(0.2), pytest.approx(0.9)]

    stats = tracker.get_stats()
    assert stats["jev_calls"] == 1
    assert stats["total_input_tokens"] == 1234
    assert stats["total_output_tokens"] == 56
    assert stats["total_cost"] == pytest.approx(1234 * JEV_COST_PER_MILLION_INPUT / 1_000_000)
    log = tracker.get_call_log()[-1]
    assert log["type"] == "jev"
    assert log["metadata"]["model"] == "jev-1.16.0"
    assert log["metadata"]["requested_model"] == "jev-1.16.0"


def test_jev_maps_answers_by_clause_key_even_if_reordered():
    def fake_client(payload):
        return {
            "model": "jev-1.16.0",
            "answers": {
                "c2": {"type": "noul", "noul": 0.9},
                "c0": {"type": "noul", "noul": 0.1},
                "c1": {"type": "noul", "noul": 0.5},
            },
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }

    optimizer, _ = make_optimizer(fake_client)
    credences = optimizer.estimate_credences(clauses(), "t")
    assert credences == [pytest.approx(0.1), pytest.approx(0.5), pytest.approx(0.9)]


def test_jev_rejects_mismatched_answer_count():
    def fake_client(payload):
        return {"model": "jev-1.16.0", "answers": {"c0": {"type": "noul", "noul": 0.5}}, "usage": {}}

    optimizer, _ = make_optimizer(fake_client)
    with pytest.raises(ValueError, match="answers"):
        optimizer.estimate_credences(clauses(), "t")


def test_jev_rejects_out_of_range_probability():
    def fake_client(payload):
        return {
            "model": "jev-1.16.0",
            "answers": {f"c{i}": {"type": "noul", "noul": p} for i, p in enumerate([0.5, 1.7, 0.1])},
            "usage": {},
        }

    optimizer, _ = make_optimizer(fake_client)
    with pytest.raises(ValueError, match="out of range"):
        optimizer.estimate_credences(clauses(), "t")


def test_jev_requires_api_key_without_injected_client(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    tracker = BudgetTracker(max_units=10)
    lm = cast(Any, DummyLM([{"answer": "x"}]))
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        BayesianPopperianOptimizer(
            program=dspy.Predict("question -> answer"),
            metric=lambda *a, **k: None,
            trainset=[], valset=[], task_lm=lm, reflection_lm=lm,
            budget_tracker=tracker, credence_method="jev",
        )


# ---------------- run_staged --arms ----------------

def test_run_staged_arms_override_dry_run(capsys):
    rc = run_staged.main([
        "--stage", "0",
        "--benchmark", "banking77",
        "--arms", "A,B@net_gain,B@half_no_regress,M@net_gain",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "banking77" in out
    for arm in ("A", "B@net_gain", "B@half_no_regress", "M@net_gain"):
        assert arm in out


def test_run_staged_arms_override_rejects_duplicates(capsys):
    with pytest.raises(SystemExit):
        run_staged.main([
            "--stage", "0", "--benchmark", "banking77",
            "--arms", "B@net_gain,B@net_gain,A,M@net_gain", "--dry-run",
        ])


def test_run_staged_arms_override_rejects_invalid_arm(capsys):
    with pytest.raises(SystemExit):
        run_staged.main([
            "--stage", "0", "--benchmark", "banking77",
            "--arms", "A,B@bogus,M@net_gain", "--dry-run",
        ])


def test_run_staged_default_arms_unchanged(capsys):
    rc = run_staged.main(["--stage", "0", "--benchmark", "banking77", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "B@half_no_regress" in out and "B@majority" in out


def test_dry_run_makes_no_network_calls(monkeypatch, capsys):
    import urllib.request

    def forbidden(*args, **kwargs):
        raise AssertionError("network access attempted during --dry-run")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    rc = run_staged.main([
        "--stage", "0", "--benchmark", "banking77",
        "--arms", "A,B@net_gain,B@half_no_regress,M@net_gain", "--dry-run",
    ])
    assert rc == 0
