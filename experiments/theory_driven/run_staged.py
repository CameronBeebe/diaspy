"""Stage-zero entry point; pilot stages are intentionally unsupported."""
import argparse
import json
import os
from pathlib import Path

from experiments.theory_driven.config import ExperimentConfig, StageConfig
from experiments.theory_driven.harness import ExperimentHarness
from experiments.theory_driven.preflight import PreFlightGate
from experiments.theory_driven.provider_runtime import ProviderRuntime
from experiments.theory_driven.config.variants import parse_arm_variant


def run_stage0(config: ExperimentConfig, *, harness: ExperimentHarness | None = None,
               stage: StageConfig | None = None, resume_dir: str | Path | None = None) -> list[dict]:
    """Shared runtime path for injected offline LMs and real stage-zero execution."""
    stage = stage or config.get_stage_config(0)
    if stage.stage_id != 0:
        raise ValueError("Stage 0 requires stage_id 0")
    registered = {arm.name for arm in config.arms + config.full_grid_arms}
    for arm in stage.arms:
        try:
            base, _ = parse_arm_variant(arm)
        except ValueError as error:
            raise ValueError(f"Unknown arm: {arm}") from error
        if base not in registered:
            raise ValueError(f"Unknown arm: {arm}")
    if not stage.arms:
        raise ValueError("Stage 0 requires at least one arm")
    if len(stage.arms) != len(set(stage.arms)):
        raise ValueError("Stage arm variants must be unique")
    results = (harness or ExperimentHarness(config)).run_stage(stage, resume_dir=resume_dir)
    expected = (len(stage.models) * len(stage.benchmarks) * len(stage.arms)
                * len(stage.budgets) * stage.n_seeds)
    if len(results) != expected or any(r["status"] != "success" for r in results):
        raise RuntimeError(f"Stage 0 did not complete successfully: {results}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=[0])
    parser.add_argument("--benchmark", choices=["hotpotqa", "banking77"], default="hotpotqa",
                        help="Benchmark to run in stage 0 (default: hotpotqa)")
    parser.add_argument("--arms",
                        help="Comma-separated arm variants override (e.g. 'A,B@net_gain,B@half_no_regress,M@net_gain'); "
                             "defaults to Stage 0's configured arms")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path, help="Resume completed matching arms from this results directory")
    parser.add_argument("--results-dir", type=Path, help="Override results output directory")
    parser.add_argument("--seeds", type=int, help="Override number of random seeds (must be >= 1)")
    parser.add_argument("--test-size", type=int, help="Override held-out test set size (must be >= 1)")
    parser.add_argument("--max-cost", type=float, help="Override hard USD cost cap for this stage")
    parser.add_argument("--confirm", action="store_true", help="Explicitly allow model/network execution")
    args = parser.parse_args(argv)
    if args.seeds is not None and args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.test_size is not None and args.test_size < 1:
        parser.error("--test-size must be >= 1")
    if args.max_cost is not None and args.max_cost <= 0:
        parser.error("--max-cost must be > 0")
    config = ExperimentConfig()
    stage_config = config.get_stage_config(args.stage)
    stage_config.benchmarks = [args.benchmark]
    if args.arms is not None:
        arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
        if not arms:
            parser.error("--arms must name at least one arm")
        for arm in arms:
            try:
                base, _ = parse_arm_variant(arm)
            except ValueError as error:
                parser.error(str(error))
            if base not in {a.name for a in config.arms + config.full_grid_arms}:
                parser.error(f"Unknown arm: {arm}")
        if len(arms) != len(set(arms)):
            parser.error("Stage arm variants must be unique")
        stage_config.arms = arms
    if args.seeds is not None:
        stage_config.n_seeds = args.seeds
    if args.test_size is not None:
        stage_config.test_size = args.test_size
        config.test_size = args.test_size
    if args.max_cost is not None:
        stage_config.max_cost_dollars = args.max_cost
    
    # Provider fallback: env var > stage config > model config default
    env_allow_fallbacks = os.getenv("OPENROUTER_ALLOW_FALLBACKS")
    if env_allow_fallbacks is not None:
        # Env var explicitly set: use it (overrides stage config and model config)
        config.model_config.provider_allow_fallbacks = env_allow_fallbacks.lower() in ("true", "1", "yes")
    elif stage_config.provider_allow_fallbacks is not None:
        # Stage config explicitly set: use it (overrides model config default)
        config.model_config.provider_allow_fallbacks = stage_config.provider_allow_fallbacks
    # else: use model config default (None or False)
    
    config.model_config.provider_order = [p.strip() for p in os.getenv("OPENROUTER_PROVIDER_ORDER", "").split(",") if p.strip()]
    if args.results_dir is not None:
        config.results_dir = str(args.results_dir)
    elif args.resume is not None:
        config.results_dir = str(args.resume)
    gate = PreFlightGate(Path(__file__).parent)
    if args.dry_run:
        gate.run_dry_run(args.stage, config, stage=stage_config)
        return 0
    if not args.confirm:
        parser.error("Model execution requires --confirm; use --dry-run for offline planning")
    if not gate.run_all_checks(args.stage):
        return 1
    try:
        results = (
            run_stage0(config, stage=stage_config, resume_dir=args.resume)
            if args.resume
            else run_stage0(config, stage=stage_config)
        )
    except Exception as error:
        print(ProviderRuntime().sanitize(f"Stage 0 failed: {type(error).__name__}: {error}"))
        return 1
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
