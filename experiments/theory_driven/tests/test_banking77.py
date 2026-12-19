"""Offline tests for the Banking77 benchmark.

All dataset rows are injected/mocked; no network access is required.
"""

import random

import dspy
import pytest
from dspy.utils import DummyLM

from experiments.theory_driven import benchmarks
from experiments.theory_driven.benchmarks.banking77 import (
    BANKING77_LABELS,
    SEED_INSTRUCTION,
    Banking77Benchmark,
)


def _fake_rows():
    rows = []
    for i, label in enumerate(BANKING77_LABELS):
        rows.append({"text": f"customer query number {i} about {label}", "label": i})
        rows.append({"text": f"another question {i} for {label}", "label": label})
    return rows


def _loader():
    rows = _fake_rows()
    return {"train": rows[:77], "test": rows[77:]}


def make_benchmark(**kwargs):
    return Banking77Benchmark(dataset_loader=_loader, **kwargs)


def test_label_set_is_exact_77():
    assert len(BANKING77_LABELS) == 77
    assert len(set(BANKING77_LABELS)) == 77
    assert "Refund_not_showing_up" in BANKING77_LABELS
    assert "reverted_card_payment?" in BANKING77_LABELS


def test_export_and_base_interface():
    assert "Banking77Benchmark" in benchmarks.__all__
    benchmark = benchmarks.Banking77Benchmark(dataset_loader=_loader)
    assert isinstance(benchmark, benchmarks.BaseBenchmark)
    ok, message = benchmark.setup()
    assert ok is True
    assert isinstance(message, str) and message


def test_load_data_deterministic_disjoint_and_inputs_only():
    benchmark = make_benchmark()
    state = random.getstate()
    splits = benchmark.load_data(seed=17, train_size=10, val_size=10, test_size=20)
    assert [len(split) for split in splits] == [10, 10, 20]
    keys = [[(ex.question, ex.answer) for ex in split] for split in splits]
    flat = [key for split in keys for key in split]
    assert len(set(flat)) == 40
    again = benchmark.load_data(17, 10, 10, 20)
    assert [[ex.question for ex in split] for split in again] == [
        [ex.question for ex in splits[i]] for i in range(3)
    ]
    other = benchmark.load_data(18, 10, 10, 20)
    assert [[ex.question for ex in s] for s in other] != [
        [ex.question for ex in s] for s in splits
    ]
    assert random.getstate() == state
    for split in splits:
        for example in split:
            assert set(example.inputs().keys()) == {"question"}
            assert example.answer in set(BANKING77_LABELS)


def test_load_data_uses_default_loader_with_polyai_banking77(monkeypatch):
    import datasets

    calls = []

    def load_dataset(path, *args, **kwargs):
        calls.append((path, args, kwargs))
        return _loader()

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    benchmark = Banking77Benchmark()
    splits = benchmark.load_data(seed=0, train_size=2, val_size=2, test_size=2)
    assert calls and calls[0][0] == "PolyAI/banking77"
    assert [len(split) for split in splits] == [2, 2, 2]


def test_load_data_rejects_bad_sizes_and_insufficient_data():
    benchmark = make_benchmark()
    with pytest.raises(ValueError):
        benchmark.load_data(0, -1, 1, 1)
    with pytest.raises(ValueError):
        benchmark.load_data(0, 100, 100, 100)
    tiny = Banking77Benchmark(dataset_loader=lambda: {"train": _fake_rows()[:3]})
    with pytest.raises(ValueError):
        tiny.load_data(0, 2, 2, 2)


def test_get_program_seed_instruction_and_label_list():
    benchmark = make_benchmark()
    program: dspy.Module = benchmark.get_program()
    assert isinstance(program, dspy.Module)
    predictor = getattr(program, "classify")
    signature = predictor.signature
    assert signature.__doc__.strip() == SEED_INSTRUCTION
    answer_desc = signature.model_fields["answer"].json_schema_extra or {}
    desc_text = (signature.model_fields["answer"].description or "") + str(answer_desc)
    for label in BANKING77_LABELS:
        assert label in desc_text
    lm = DummyLM([{"answer": "card_arrival"}])
    with dspy.context(lm=lm):
        prediction = program(question="Where is my card?")
    assert prediction.answer == "card_arrival"


def test_metric_exact_match():
    metric = make_benchmark().get_metric()
    gold = dspy.Example(answer="card_arrival")
    result = metric(gold, dspy.Prediction(answer="card_arrival"))
    assert result.score == 1.0
    assert "card_arrival" in result.feedback
    # Surrounding whitespace is tolerated.
    assert metric(gold, dspy.Prediction(answer="  card_arrival  ")).score == 1.0


def test_metric_mismatch():
    metric = make_benchmark().get_metric()
    gold = dspy.Example(answer="card_arrival")
    result = metric(gold, dspy.Prediction(answer="card_not_working"))
    assert result.score == 0.0
    assert "card_not_working" in result.feedback
    assert "card_arrival" in result.feedback
    assert "a valid" in result.feedback
    assert "NOT a valid" not in result.feedback


def test_metric_invalid_label_feedback():
    metric = make_benchmark().get_metric()
    gold = dspy.Example(answer="card_arrival")
    result = metric(gold, dspy.Prediction(answer="not_a_real_label"))
    assert result.score == 0.0
    assert "not_a_real_label" in result.feedback
    assert "card_arrival" in result.feedback
    assert "NOT a valid" in result.feedback
    empty = metric(gold, dspy.Prediction(answer=""))
    assert empty.score == 0.0
    assert "NOT a valid" in empty.feedback


def test_popperian_signatures_forbid_memorization():
    from experiments.theory_driven.arms.popperian import Critique, Rewrite

    for signature in (Critique, Rewrite):
        doc = (signature.__doc__ or "").lower()
        assert "memoriz" in doc
        assert "generalizable" in doc
        assert "disambiguation" in doc


def test_harness_dispatches_banking77():
    from experiments.theory_driven.config import ExperimentConfig
    from experiments.theory_driven.harness import ExperimentHarness

    harness = ExperimentHarness(ExperimentConfig())
    benchmark = harness.create_benchmark("banking77")
    assert isinstance(benchmark, Banking77Benchmark)


def test_run_staged_dry_run_banking77(capsys):
    from experiments.theory_driven.run_staged import main

    assert main(["--stage", "0", "--benchmark", "banking77", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "banking77" in out


def test_run_staged_dry_run_default_benchmark_is_hotpotqa(capsys):
    from experiments.theory_driven.run_staged import main

    assert main(["--stage", "0", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "hotpotqa" in out
