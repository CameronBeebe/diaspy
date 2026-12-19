"""Read-only, offline per-arm seed coverage audit for theory-driven run directories.

A results directory contains ``<bench>_<arm>_b<budget>_s<seed>_<ts>.json`` per-run
result rows (``arm``, ``seed``, ``status``, ``test_mean``, ``budget_stats``). This
helper audits per-arm seed coverage:

- missing seeds across arms (against ``expected_seeds`` when given, otherwise
  against the union of seeds seen in any arm),
- duplicate ``(arm, seed)`` rows,
- non-ok run statuses (only ``status == "success"`` counts as ok),
- per-arm score mean/stdev across seeds (stdlib ``statistics``) and exact
  per-arm cost (``Decimal``).

Strictly read-only: files are opened for reading only, no network, no
subprocesses, no writes.

Jupyter:
    from experiments.theory_driven.analysis.seed_audit import audit_seeds
    report = audit_seeds("results/my_run", expected_seeds=[0, 1, 2])

CLI:
    python -m experiments.theory_driven.analysis.seed_audit RUN_DIR [--json]
                              [--expected-seeds 42,43,44] [--strict]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from experiments.theory_driven.analysis.inspect_run import load_run, to_decimal

OK_STATUS = "success"


# --------------------------------------------------------------------------- helpers


def _normalize_seed(value: Any) -> Any:
    """Normalize a seed for grouping: ints stay ints, everything else stringifies."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return value
    return str(value)


def _sort_seeds(seeds: Iterable[Any]) -> list[Any]:
    """Sort seeds: numerics first by value, then stringified fallbacks."""
    numeric = sorted(s for s in seeds if isinstance(s, (int, float)) and not isinstance(s, bool))
    other = sorted((str(s) for s in seeds if not (isinstance(s, (int, float)) and not isinstance(s, bool))),
                   key=str)
    return numeric + other


def _finite_score(value: Any) -> float | None:
    """Numeric finite score, or None. Bools and non-finite values are excluded."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _row_cost(row: dict[str, Any]) -> Decimal | None:
    stats = row.get("budget_stats")
    if not isinstance(stats, dict):
        return None
    return to_decimal(stats.get("total_cost"))


# --------------------------------------------------------------------------- audit


def audit_seeds(run_dir: str | Path, *, expected_seeds: Iterable[Any] | None = None) -> dict[str, Any]:
    """Audit per-arm seed coverage of ``run_dir`` without modifying it.

    Returns a report with per-arm seed coverage: missing seeds across arms,
    duplicate ``(arm, seed)`` rows, non-ok run statuses, per-arm score
    mean/stdev across seeds, and exact per-arm ``Decimal`` cost. Costs are
    exact ``Decimal`` values; scores use stdlib ``statistics``.
    """
    data = load_run(run_dir)
    rows = data["results"]

    expected: list[Any] | None = None
    if expected_seeds is not None:
        expected = [_normalize_seed(s) for s in expected_seeds]

    # group rows per arm
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_seeds: dict[str, set[Any]] = defaultdict(set)
    seen: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    non_ok_rows: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()

    for row in rows:
        arm = row.get("arm")
        arm = str(arm) if arm is not None else ""
        seed = _normalize_seed(row.get("seed"))
        by_arm[arm].append(row)
        if row.get("status") == OK_STATUS:
            arm_seeds[arm].add(seed)
        seen[(arm, seed)].append(row)
        status = row.get("status")
        status_counts[str(status)] += 1
        if status != OK_STATUS:
            non_ok_rows.append({
                "arm": arm,
                "seed": seed,
                "file": row.get("_file"),
                "status": status,
                "message": row.get("message"),
            })

    # duplicate (arm, seed) rows
    duplicates: list[dict[str, Any]] = []
    for (arm, seed), group_rows in sorted(seen.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if len(group_rows) > 1:
            duplicates.append({
                "arm": arm,
                "seed": seed,
                "count": len(group_rows),
                "files": sorted(str(r.get("_file")) for r in group_rows),
            })

    # missing seeds across arms
    if expected is not None:
        reference = set(expected)
    else:
        reference = set().union(*arm_seeds.values()) if arm_seeds else set()
    missing: dict[str, list[Any]] = {}
    for arm in sorted(by_arm):
        missing_seeds = _sort_seeds(reference - arm_seeds[arm])
        if missing_seeds:
            missing[arm] = missing_seeds

    # per-arm stats
    arm_rows: list[dict[str, Any]] = []
    total_cost = Decimal("0")
    total_cost_missing = 0
    for arm in sorted(by_arm):
        entries = by_arm[arm]
        seeds_here = arm_seeds[arm]
        # per-seed first ok row (deterministic file order) for score aggregation
        scores: list[float] = []
        cost = Decimal("0")
        cost_missing = 0
        per_seed: dict[Any, list[float]] = {}
        ok_seeds: set[Any] = set()
        for row in sorted(entries, key=lambda r: str(r.get("_file") or "")):
            seed = _normalize_seed(row.get("seed"))
            if row.get("status") != OK_STATUS:
                continue
            ok_seeds.add(seed)
            value = _finite_score(row.get("test_mean"))
            if value is not None:
                per_seed.setdefault(seed, []).append(value)
        for seed, values in per_seed.items():
            if values:
                scores.append(values[0])
        unscored_seeds = len(ok_seeds - set(per_seed))
        for row in entries:
            value = _row_cost(row)
            if value is None:
                cost_missing += 1
            else:
                cost += value
        total_cost += cost
        total_cost_missing += cost_missing
        mean = statistics.mean(scores) if scores else None
        stdev = None
        if len(scores) >= 2:
            stdev = statistics.stdev(scores)
        arm_rows.append({
            "arm": arm,
            "runs": len(entries),
            "seed_count": len(seeds_here),
            "seeds": _sort_seeds(seeds_here),
            "missing_seeds": _sort_seeds(reference - seeds_here),
            "duplicate_rows": sum(1 for d in duplicates if d["arm"] == arm),
            "non_ok_runs": sum(1 for r in non_ok_rows if r["arm"] == arm),
            "scored_seeds": len(scores),
            "unscored_seeds": unscored_seeds,
            "mean": mean,
            "stdev": stdev,
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "cost": cost,
            "cost_missing": cost_missing,
        })

    report: dict[str, Any] = {
        "root": data["root"],
        "runs": len(rows),
        "expected_seeds": _sort_seeds(expected) if expected is not None else None,
        "reference_seeds": _sort_seeds(reference),
        "arms": arm_rows,
        "missing_seeds": missing,
        "duplicates": duplicates,
        "non_ok_runs": non_ok_rows,
        "runs_by_status": dict(status_counts),
        "cost": {"total": total_cost, "missing": total_cost_missing},
        "warnings": list(data["warnings"]),
    }
    return report


# --------------------------------------------------------------------------- rendering


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted((_jsonable(v) for v in value), key=str)
    if isinstance(value, Decimal):
        return str(value)
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_text(report: dict[str, Any]) -> str:
    out: list[str] = [f"root: {report['root']}", f"runs={report['runs']}"]
    out.append(f"expected_seeds={report['expected_seeds']} "
               f"reference_seeds={report['reference_seeds']}")
    out += [f"warning: {w}" for w in report["warnings"]]
    out.append("\nper-arm seed coverage:")
    header = f"{'arm':<28} {'runs':>4} {'seeds':>5} {'missing':>8} {'dup':>4} {'non_ok':>6} {'mean':>8} {'stdev':>8} {'cost':>10}"
    out.append(header)
    out.append("-" * len(header))
    for row in report["arms"]:
        out.append(
            f"{row['arm'][:28]:<28} {row['runs']:>4} {row['seed_count']:>5} "
            f"{len(row['missing_seeds']):>8} {row['duplicate_rows']:>4} "
            f"{row['non_ok_runs']:>6} {_fmt(row['mean']):>8} {_fmt(row['stdev']):>8} "
            f"{row['cost']:>10}"
        )
    out.append(f"\nruns by status: {report['runs_by_status']}")
    out.append(f"cost total={report['cost']['total']} missing={report['cost']['missing']}")
    if report["missing_seeds"]:
        out.append("\nmissing seeds:")
        for arm in sorted(report["missing_seeds"]):
            out.append(f"  {arm}: {report['missing_seeds'][arm]}")
    if report["duplicates"]:
        out.append("\nduplicate (arm, seed) rows:")
        for dup in report["duplicates"]:
            out.append(f"  {dup['arm']} seed={dup['seed']} count={dup['count']} files={dup['files']}")
    if report["non_ok_runs"]:
        out.append("\nnon-ok runs:")
        for row in report["non_ok_runs"]:
            out.append(f"  {row['file']} arm={row['arm']} seed={row['seed']} "
                       f"status={row['status']} message={row['message']}")
    return "\n".join(out)


def _parse_expected_seeds(raw: str) -> list[int]:
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("empty seed list")
    seeds: list[int] = []
    for token in tokens:
        try:
            seeds.append(int(token))
        except ValueError:
            raise ValueError(f"non-integer seed {token!r}") from None
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only offline per-arm seed coverage audit for run directories.")
    parser.add_argument("run_dir", help="results directory containing run JSON result rows")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument("--expected-seeds", metavar="SEEDS", default=None,
                        help="comma-separated expected seeds, e.g. 42,43,44")
    parser.add_argument("--strict", action="store_true",
                        help="exit 2 when any arm has missing seeds, duplicate seeds, or non-ok runs")
    args = parser.parse_args(argv)

    expected_seeds: list[int] | None = None
    if args.expected_seeds is not None:
        try:
            expected_seeds = _parse_expected_seeds(args.expected_seeds)
        except ValueError as error:
            parser.error(f"--expected-seeds: {error}")

    try:
        report = audit_seeds(args.run_dir, expected_seeds=expected_seeds)
    except NotADirectoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    else:
        print(render_text(report))
    if args.strict:
        findings = bool(report["missing_seeds"]) or bool(report["duplicates"]) or bool(report["non_ok_runs"])
        if findings:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
