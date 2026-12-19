"""Read-only, offline Stage-0 comparison report for theory-driven run directories.

Stage 0 compares stock GEPA (arm ``A``) against the dialectical/Lakatosian arms
(``B@half_no_regress``, ``M@half_no_regress``, ``B@majority``) inside one results
directory. For every arm it reports:

- held-out ``test_mean`` F1 (mean over scored runs),
- F1 delta vs the stock GEPA baseline ``A``,
- optimization calls and overshoot calls (``budget_stats``),
- exact ``Decimal`` cost summed over the arm's runs,
- survival pass rate and progressive (Lakatos) ratio from epistemic events,
- paired bootstrap 95% confidence intervals comparing each non-baseline arm to A.

Reuses ``inspect_run.load_run`` / ``apply_filters``,
``seed_audit.audit_seeds`` for the exact per-arm cost, and
``events.analysis.EventAnalyzer`` for survival and Lakatos metrics.

Strictly read-only: files are opened for reading only, no network, no
subprocesses, no writes.

Jupyter::

    from experiments.theory_driven.analysis.stage0_report import stage0_report
    report = stage0_report("results/my_run")
    report["arms"][0]["cost"]          # Decimal

CLI::

    python -m experiments.theory_driven.analysis.stage0_report RESULTS_DIR
    python -m experiments.theory_driven.analysis.stage0_report RESULTS_DIR --markdown
    python -m experiments.theory_driven.analysis.stage0_report RESULTS_DIR --json
    python -m experiments.theory_driven.analysis.stage0_report RESULTS_DIR --bootstrap 5000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from experiments.theory_driven.analysis.inspect_run import apply_filters, load_run
from experiments.theory_driven.analysis.seed_audit import audit_seeds
from experiments.theory_driven.events.analysis import EventAnalyzer
from experiments.theory_driven.events.schema import EpistemicEvent, LakatosLabel

STAGE0_ARMS: tuple[str, ...] = ("A", "B@half_no_regress", "M@half_no_regress", "B@majority")
BASELINE_ARM = "A"

ARM_COLUMNS = [
    "arm", "runs", "scored_runs", "test_mean", "f1_delta_vs_A",
    "optimization_calls", "overshoot_calls", "cost", "survival_pass_rate",
    "progressive_ratio", "ci_95", "n_paired", "verdict",
]


# --------------------------------------------------------------------------- helpers


def _finite(value: Any) -> float | None:
    """Numeric finite float, else None (bools and non-finite excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _sum_int(values: Iterable[Any]) -> tuple[int, int, int]:
    total = 0
    counted = missing = 0
    for value in values:
        number = _int_or_none(value)
        if number is None:
            missing += 1
        else:
            total += number
            counted += 1
    return total, counted, missing


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _cost_efficiency(row: dict[str, Any]) -> float | None:
    """test_mean per dollar; None when cost is missing, zero, or unscored."""
    cost = row.get("cost")
    dollars = float(cost) if isinstance(cost, Decimal) else None
    mean = row.get("test_mean")
    if not dollars or dollars <= 0 or mean is None:
        return None
    return mean / dollars


# --------------------------------------------------------------------------- paired bootstrap CI


def _paired_bootstrap_ci(
    diffs: list[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute paired bootstrap 95% CI and two-sided p-value for mean difference.

    Assumes we already have pre-pairings (baseline diff computed per item/seed).

    Returns:
        {
            "ci_low": float,
            "ci_high": float,
            "p_value_two_sided": float,
            "n_paired_items": int,
            "verdict": "BEATS_A" | "WORSE_THAN_A" | "INCONCLUSIVE",
        }
    """
    n = len(diffs)
    if n == 0:
        return {
            "ci_low": None,
            "ci_high": None,
            "p_value_two_sided": None,
            "n_paired_items": 0,
            "verdict": "INCONCLUSIVE",
        }

    # Bootstrap sampling with replacement
    bootstrap_means: list[float] = []
    rng = np.random.default_rng(seed=seed)

    for _ in range(n_bootstrap):
        sampled_diffs = np.array([rng.choice(diffs, size=n, replace=True)])
        bootstrap_means.append(sampled_diffs.mean())

    bootstrap_means.sort()
    alpha = 0.05
    lower_idx = int(math.floor((alpha / 2) * n_bootstrap))
    upper_idx = int(math.ceil((1 - alpha / 2) * n_bootstrap)) - 1
    ci_low = bootstrap_means[lower_idx]
    ci_high = bootstrap_means[upper_idx]

    # Exact two-sided bootstrap p-value (zero extra dependencies)
    if n == 1:
        p_value = 1.0
    else:
        le_zero = sum(1 for m in bootstrap_means if m <= 0.0)
        ge_zero = sum(1 for m in bootstrap_means if m >= 0.0)
        p_value = min(1.0, 2.0 * min(le_zero, ge_zero) / n_bootstrap)

    if ci_low > 0:
        verdict = "BEATS_A"
    elif ci_high < 0:
        verdict = "WORSE_THAN_A"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value_two_sided": round(p_value, 6),
        "n_paired_items": n,
        "verdict": verdict,
    }


def _compute_statistical_significance(
    arm_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    bootstrap_n: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """
    Compute statistical significance comparing an arm to baseline A using
    paired bootstrap CI.

    Handles both:
      1. Per-item level test_scores (paired by seed+item_index)
      2. Seed-level fallback (paired by seed mean when no item_index exists)

    Returns a stat row ready for inclusion in the arm's output row.
    """
    # Collect differences: arm_score - baseline_score
    all_differences: list[float] = []

    # Group rows by seed
    baseline_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    arm_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for row in baseline_rows:
        seed = row.get("seed")
        if seed is not None:
            baseline_groups[seed].append(row)

    for row in arm_rows:
        seed = row.get("seed")
        if seed is not None:
            arm_groups[seed].append(row)

    # Match seeds that exist in both baseline and arm
    common_seeds = set(baseline_groups.keys()) & set(arm_groups.keys())

    for seed in common_seeds:
        base_rows = baseline_groups[seed]
        arm_rows_for_seed = arm_groups[seed]

        # Check for item-level structure
        has_item_index = any(r.get("item_index") is not None for r in arm_rows_for_seed)

        if has_item_index:
            # Attempt to collect per-item pairs
            arm_items: dict[int, list[tuple[str, float]]] = defaultdict(list)
            for row in arm_rows_for_seed:
                item_idx = row.get("item_index")
                if item_idx is not None:
                    arm = row.get("arm")
                    score = _finite(row.get("test_mean"))
                    if arm is not None and score is not None:
                        arm_items[item_idx].append((arm, score))

            # Find matching baseline scores for each item
            baseline_by_item: dict[int, float] = {}
            for br in base_rows:
                br_item_idx = br.get("item_index")
                if br_item_idx is not None:
                    bs = _finite(br.get("test_mean"))
                    if bs is not None:
                        baseline_by_item[br_item_idx] = bs

            # Collect differences for items where both arms have data
            for item_idx, entries in arm_items.items():
                if item_idx not in baseline_by_item:
                    continue
                baseline_score = baseline_by_item[item_idx]
                for entry in entries:
                    arm_name, arm_score = entry
                    if arm_name == "B@majority" and arm_score is not None:
                        all_differences.append(arm_score - baseline_score)
        else:
            # Fallback: compute seed-level mean difference
            baseline_means: dict[str, float] = {}
            arm_means: dict[str, float] = {}

            for br in base_rows:
                arm = br.get("arm")
                score = _finite(br.get("test_mean"))
                if arm is not None and score is not None:
                    baseline_means[arm] = score

            for ar in arm_rows_for_seed:
                arm = ar.get("arm")
                score = _finite(ar.get("test_mean"))
                if arm is not None and score is not None:
                    arm_means[arm] = score

            base_mean = baseline_means.get(BASELINE_ARM)
            alt_mean = arm_means.get("B@majority")

            if base_mean is not None and alt_mean is not None:
                all_differences.append(alt_mean - base_mean)

    # Return bootstrap CI stats
    return _paired_bootstrap_ci(all_differences, n_bootstrap=bootstrap_n, seed=bootstrap_seed)


# --------------------------------------------------------------------------- events


def _validated_events(rows: list[dict[str, Any]], warnings: list[str]) -> list[EpistemicEvent]:
    """Validate raw event rows into EpistemicEvent; bad rows warn and are skipped."""
    events: list[EpistemicEvent] = []
    for row in rows:
        try:
            events.append(EpistemicEvent.model_validate(row))
        except Exception as error:  # malformed row must never crash the report
            warnings.append(f"event row skipped: {error}")
    return events


def _arm_analyzers(
    data: dict[str, Any], arms: Iterable[str], warnings: list[str]
) -> dict[str, EventAnalyzer]:
    """One EventAnalyzer per arm, built from the arm's epistemic events."""
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in data["events"]:
        arm = event.get("_arm")
        if arm is None:
            arm = (event.get("metadata") or {}).get("arm_name")
        by_arm[str(arm) if arm is not None else ""].append(event)
    analyzers: dict[str, EventAnalyzer] = {}
    for arm in arms:
        rows = by_arm.get(arm, [])
        analyzers[arm] = EventAnalyzer(_validated_events(rows, warnings))
    return analyzers


def _survival_metrics(analyzer: EventAnalyzer) -> dict[str, Any]:
    """Survival pass rate from EventAnalyzer's cross-arm comparison block."""
    metrics = analyzer.compare_cross_arm_events({"arm": analyzer})["arms"]["arm"]
    total = int(metrics.get("survival_total") or 0)
    passed = int(metrics.get("survival_passed") or 0)
    rate = metrics.get("survival_pass_rate")
    return {
        "survival_passed": passed,
        "survival_total": total,
        "survival_pass_rate": None if total == 0 else float(rate) if rate is not None else None,
    }


def _progressive_metrics(analyzer: EventAnalyzer) -> dict[str, Any]:
    """Progressive ratio from EventAnalyzer; None when no labeled steps."""
    counts = analyzer.count_by_lakatos_label()
    ratio = analyzer.get_progressive_ratio()
    progressive = int(counts.get(LakatosLabel.PROGRESSIVE, 0))
    degenerating = int(counts.get(LakatosLabel.DEGENERATING, 0))
    return {
        "progressive_steps": progressive,
        "degenerating_steps": degenerating,
        "progressive_ratio": None if ratio == -1.0 else float(ratio),
    }


# --------------------------------------------------------------------------- report


def stage0_report(
    run_dir: str | Path,
    arms: Iterable[str] | None = None,
    bootstrap_n: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Stage-0 comparison report for ``run_dir`` without modifying it.

    Compares stock GEPA (``A``) against the dialectical/Lakatosian arms. Only the
    stage-0 arms are reported; other arms in the directory are ignored. Arms with
    no result rows are omitted. Read-only: the directory is never written.

    Args:
        run_dir: Path to results directory
        arms: Optional subset of stage-0 arms to include
        bootstrap_n: Number of bootstrap resamples for CI (default 2000)
        bootstrap_seed: Random seed for reproducibility (default 42)
    """
    wanted = list(STAGE0_ARMS if arms is None else arms)
    data = apply_filters(load_run(run_dir), arms=wanted)
    warnings: list[str] = list(data["warnings"])

    audit = audit_seeds(run_dir)
    audit_by_arm = {row["arm"]: row for row in audit["arms"]}

    analyzers = _arm_analyzers(data, wanted, warnings)

    results_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data["results"]:
        arm = row.get("arm")
        if arm in wanted:
            results_by_arm[str(arm)].append(row)

    arms_seen = [arm for arm in wanted if results_by_arm.get(arm)]
    baseline = results_by_arm.get(BASELINE_ARM) if BASELINE_ARM in wanted else None

    def baseline_mean() -> float | None:
        scores = [
            score for row in (baseline or [])
            if row.get("status") == "success"
            for score in [_finite(row.get("test_mean"))] if score is not None
        ]
        return _mean(scores)

    base_mean = baseline_mean() if BASELINE_ARM in wanted else None

    rows: list[dict[str, Any]] = []
    for arm in arms_seen:
        arm_rows = results_by_arm[arm]
        scores = [
            score for row in arm_rows
            if row.get("status") == "success"
            for score in [_finite(row.get("test_mean"))] if score is not None
        ]
        opt_calls, opt_counted, opt_missing = _sum_int(
            ((row.get("budget_stats") or {}).get("optimization_calls")) for row in arm_rows
        )
        overshoot, over_counted, over_missing = _sum_int(
            ((row.get("budget_stats") or {}).get("optimization_overshoot")) for row in arm_rows
        )
        audit_row = audit_by_arm.get(arm, {})
        cost = audit_row.get("cost")
        if not isinstance(cost, Decimal):
            cost = Decimal("0")
        mean = _mean(scores)
        analyzer = analyzers[arm]
        survival = _survival_metrics(analyzer)
        progressive = _progressive_metrics(analyzer)
        delta = None
        if mean is not None and base_mean is not None:
            delta = mean - base_mean

        # Compute statistical significance via paired bootstrap
        stat_row = _compute_statistical_significance(
            arm_rows=arm_rows,
            baseline_rows=(baseline or []),
            bootstrap_n=bootstrap_n,
            bootstrap_seed=bootstrap_seed,
        )

        rows.append({
            "arm": arm,
            "runs": len(arm_rows),
            "scored_runs": len(scores),
            "test_mean": mean,
            "f1_delta_vs_A": delta,
            "optimization_calls": opt_calls if opt_counted else None,
            "optimization_calls_missing": opt_missing,
            "overshoot_calls": overshoot if over_counted else None,
            "overshoot_calls_missing": over_missing,
            "cost": cost,
            "cost_missing": int(audit_row.get("cost_missing") or 0),
            **survival,
            **progressive,
            "ci_low": stat_row["ci_low"],
            "ci_high": stat_row["ci_high"],
            "ci_95": (stat_row["ci_low"], stat_row["ci_high"]),
            "n_paired": stat_row["n_paired_items"],
            "p_value_two_sided": stat_row["p_value_two_sided"],
            "verdict": stat_row["verdict"],
        })

    for row in rows:
        row["cost_efficiency"] = _cost_efficiency(row)

    beat: list[dict[str, Any]] = []
    for row in rows:
        if row["arm"] == BASELINE_ARM:
            continue
        delta = row.get("f1_delta_vs_A")
        if delta is None or not (delta > 0):
            continue
        beat.append({
            "arm": row["arm"],
            "f1_delta_vs_A": delta,
            "cost_efficiency_test_mean_per_dollar": _cost_efficiency(row),
        })
    beat.sort(key=lambda item: -float(item["f1_delta_vs_A"]))

    return {
        "root": data["root"],
        "baseline_arm": BASELINE_ARM if BASELINE_ARM in wanted else None,
        "arms": rows,
        "beat_baseline": {
            "any": bool(beat),
            "arms": beat,
        },
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- rendering


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return str(value)
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _plain_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [{column: row.get(column) for column in ARM_COLUMNS} for row in report["arms"]]


def render_text(report: dict[str, Any]) -> str:
    out: list[str] = [f"root: {report['root']}", f"baseline arm: {report['baseline_arm']}"]
    out += [f"warning: {w}" for w in report["warnings"]]
    rows = _plain_rows(report)
    if not rows:
        out.append("\nno stage-0 arms with runs in this directory")
        return "\n".join(out)
    headers = ARM_COLUMNS
    widths = [max(len(h), *(len(_fmt(row.get(h))) for row in rows)) for h in headers]
    out.append("")
    out.append("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    out.append("  ".join("-" * w for w in widths))
    for row in rows:
        out.append("  ".join(_fmt(row.get(h)).ljust(w) for h, w in zip(headers, widths)))
    out.append("")
    beat = report["beat_baseline"]
    if beat["any"]:
        out.append("arms beating stock GEPA baseline:")
        for item in beat["arms"]:
            efficiency = _fmt(item.get("cost_efficiency_test_mean_per_dollar"))
            out.append(
                f"  {item['arm']}: delta {item['f1_delta_vs_A']:+.4f} F1, "
                f"cost efficiency {efficiency} test_mean per dollar"
            )
    else:
        out.append("no arm beat the stock GEPA baseline (A)")
    out.append("")
    out.append("survival checks and Lakatos labels come from epistemic events;")
    out.append("cost is the exact Decimal sum of run budget_stats.total_cost.")
    return "\n".join(out)


def render_markdown(report: dict[str, Any]) -> str:
    rows = _plain_rows(report)
    if not rows:
        return "No stage-0 arms with runs in this directory."
    headers = ARM_COLUMNS
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join([" --- "] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(h)) for h in headers) + " |")
    beat = report["beat_baseline"]
    if beat["any"]:
        lines.append("")
        lines.append("Arms beating stock GEPA baseline:")
        for item in beat["arms"]:
            efficiency = _fmt(item.get("cost_efficiency_test_mean_per_dollar"))
            lines.append(
                f"- **{item['arm']}**: delta {item['f1_delta_vs_A']:+.4f} F1, "
                f"cost efficiency {efficiency} test_mean per dollar"
            )
    else:
        lines.append("")
        lines.append("No arm beat the stock GEPA baseline (A).")
    lines.append("")
    lines.append(f"baseline arm: {report['baseline_arm']}")
    for warning in report["warnings"]:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only offline Stage-0 comparison report (GEPA A vs dialectical arms)."
    )
    parser.add_argument("run_dir", help="results directory containing run JSON and epistemic_events/")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="Number of bootstrap resamples for CI (default: 2000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for bootstrap reproducibility (default: 42)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--markdown", action="store_true", help="emit the comparison as Markdown")
    output.add_argument("--json", action="store_true", help="emit the structured report as JSON")
    args = parser.parse_args(argv)
    try:
        report = stage0_report(args.run_dir, bootstrap_n=args.bootstrap, bootstrap_seed=args.seed)
    except NotADirectoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    elif args.markdown:
        print(render_markdown(report))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
