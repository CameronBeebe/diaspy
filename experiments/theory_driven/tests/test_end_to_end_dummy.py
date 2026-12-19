"""CLI dry-run does not construct LMs, load datasets, or run optimizers."""
from experiments.theory_driven import run_staged


def test_cli_dry_run_never_constructs_harness(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run constructed a harness")
    monkeypatch.setattr(run_staged, "ExperimentHarness", forbidden)
    assert run_staged.main(["--stage", "0", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert '"cost_cap": 1.0' in output
    assert '"max_cost": null' in output
    assert "openrouter/qwen/qwen3.5-9b" in output
    assert '"task"' in output and '"reflection"' in output and '"critic"' in output


def test_cli_overrides_forward_to_run_stage0(monkeypatch, tmp_path):
    captured = {}

    def fake_run_stage0(config, *, stage=None, resume_dir=None):
        assert stage is not None
        captured["results_dir"] = config.results_dir
        captured["n_seeds"] = stage.n_seeds
        captured["test_size"] = stage.test_size
        captured["max_cost"] = stage.max_cost_dollars
        return []

    monkeypatch.setattr(run_staged.PreFlightGate, "run_all_checks", lambda *args: True)
    monkeypatch.setattr(run_staged, "run_stage0", fake_run_stage0)
    out_dir = tmp_path / "custom_results"
    rc = run_staged.main([
        "--stage", "0",
        "--seeds", "5",
        "--test-size", "100",
        "--max-cost", "2.0",
        "--results-dir", str(out_dir),
        "--confirm",
    ])
    assert rc == 0
    assert captured == {
        "results_dir": str(out_dir),
        "n_seeds": 5,
        "test_size": 100,
        "max_cost": 2.0,
    }
