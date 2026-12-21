"""Regression tests for forensic audit findings across provider_runtime, budget_tracker, and K-Jev."""

from __future__ import annotations

from typing import Any, cast

import dspy
import pytest

from experiments.theory_driven.arms.bayesian_popperian import (
    BayesianPopperianOptimizer,
    Clause,
)
from experiments.theory_driven.config.budget_tracker import UnifiedBudget
from experiments.theory_driven.provider_runtime import ProviderFailure, ProviderRuntime


class _FakeLM(dspy.BaseLM):
    def __init__(self, handler, model: str = "fake/model"):
        super().__init__(model=model)
        self._handler = handler
        self._engine_spec = "fake"

    def __call__(self, prompt=None, messages=None, **kwargs):
        return self._handler(self, prompt, messages, kwargs)


class LMBillingError(Exception):
    status_code = 402


def test_402_billing_error_fails_fast_and_latches() -> None:
    calls = {"n": 0}

    def handler(lm, prompt, messages, kwargs):
        calls["n"] += 1
        raise LMBillingError("Out of credits")

    runtime = ProviderRuntime(max_retries=5, sleep=lambda _: None)
    guarded = runtime.wrap(_FakeLM(handler), "task")
    with pytest.raises(ProviderFailure):
        guarded("hello")
    assert calls["n"] == 1
    assert runtime.failed is True
    # Subsequent calls fail immediately via latch without invoking LM again.
    with pytest.raises(ProviderFailure):
        guarded("hello again")
    assert calls["n"] == 1


def test_late_success_timeout_preserves_provider_cost_in_attempts() -> None:
    now = {"t": 0.0}

    def clock() -> float:
        return now["t"]

    def handler(lm, prompt, messages, kwargs):
        # Simulate slow call that exceeds max_retry_wall_seconds but appended real cost to lm.history.
        now["t"] += 15.0
        lm.history.append({"cost": 0.03284, "usage": {"prompt_tokens": 100, "completion_tokens": 50}})
        return ["ok"]

    runtime = ProviderRuntime(max_retries=0, max_retry_wall_seconds=10.0, clock=clock, sleep=lambda _: None)
    guarded = runtime.wrap(_FakeLM(handler), "task")
    with pytest.raises(ProviderFailure):
        guarded("slow call")
    assert len(runtime.attempts) == 1
    assert runtime.attempts[0]["cost"] == pytest.approx(0.03284)
    assert runtime.attempts[0]["usage"]["prompt_tokens"] == 100


def test_nan_and_inf_retry_bounds_rejected() -> None:
    with pytest.raises(ValueError):
        ProviderRuntime(max_retry_wall_seconds=float("nan"))
    with pytest.raises(ValueError):
        ProviderRuntime(timeout_seconds=float("inf"))


def test_unified_budget_includes_jev_in_role_costs_and_calls() -> None:
    task_lm = _FakeLM(lambda *_: ["ok"])
    task_lm.history.append({"cost": 0.01})
    budget = UnifiedBudget(units=50, max_usd=10.0, roles={"task": task_lm})
    budget.record_jev_call(input_tokens=1000, output_tokens=0, cost=0.0005)
    stats = budget.get_stats()
    assert stats["jev_cost"] == pytest.approx(0.0005)
    assert stats["role_calls"]["jev"] == 1
    assert stats["role_costs"]["jev"] == pytest.approx(0.0005)
    assert sum(stats["role_costs"].values()) == pytest.approx(stats["total_cost"])
    assert sum(stats["role_calls"].values()) == stats["total_units"]


def test_kjev_records_paid_cost_even_when_answer_validation_fails() -> None:
    task_lm = _FakeLM(lambda *_: ["ok"])
    budget = UnifiedBudget(units=50, max_usd=10.0, roles={"task": task_lm})
    opt = BayesianPopperianOptimizer(
        program=dspy.Predict("question -> answer"),
        metric=lambda *a: dspy.Prediction(score=0.0),
        trainset=[],
        valset=[],
        task_lm=cast(Any, task_lm),
        reflection_lm=cast(Any, task_lm),
        budget_tracker=budget,
        credence_method="jev",
        jev_client=lambda payload: {
            "model": "jev-1.16.0",
            "usage": {"input_tokens": 5000, "output_tokens": 0},
            "answers": {},  # malformed: missing clause answer
        },
    )
    with pytest.raises(ValueError):
        opt.estimate_credences([Clause(id=0, text="Be concise", kind="constraint")], "[]")
    assert budget.get_stats()["jev_calls"] == 1
    assert budget.get_stats()["jev_cost"] > 0.0
