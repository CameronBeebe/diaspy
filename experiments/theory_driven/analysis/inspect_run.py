"""Read-only, offline inspector for theory-driven run directories.

A results directory contains:
- ``<bench>_<arm>_b<budget>_s<seed>_<ts>.json``: per-run result rows (``budget_stats``,
  ``artifacts.events``, ``artifacts.lm_calls``, ``status``).
- ``*summary.json``: canary summaries written by ``canary_runner.py``.
- ``lm_calls/<run_id>_<arm>.jsonl``: one provider attempt row per line (role, model,
  cost, status_code, retry_kind, error, ...).
- ``epistemic_events/events_<run_id>_<arm>.jsonl``: sparse epistemic events
  (initialization, optimization_step, finalization).
- ``ledger.jsonl`` (optional): not written by the current harness; read generically if present.

Strictly read-only: files are opened in text mode for reading only. No network,
no subprocesses, no writes. Costs are summed as exact ``Decimal`` values.

Jupyter:
    from experiments.theory_driven.analysis.inspect_run import inspect_run
    report = inspect_run("results/my_run")
    report["cost"]["total"]          # Decimal

CLI:
    python -m experiments.theory_driven.analysis.inspect_run RUN_DIR [--json] [--section NAME]
    python -m experiments.theory_driven.analysis.inspect_run RUN_DIR [--arm ARM]... [--status-code CODE]... --jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

SECTIONS = ("overview", "cost", "arms", "failures")
ARM_COLUMNS = [
    "arm", "runs", "proposals", "survived", "rejected", "survival_rate",
    "gepa_candidates", "gepa_accepted", "gepa_rejected", "gepa_pending", "calls", "cost",
]


# --------------------------------------------------------------------------- loading

def _read_jsonl(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                warnings.append(f"{path.name}:{lineno}: malformed JSON skipped ({error.msg})")
                continue
            if isinstance(value, dict):
                rows.append(value)
            else:
                warnings.append(f"{path.name}:{lineno}: non-object row skipped")
    return rows


def _read_json(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(f"{path.name}: unreadable JSON skipped ({error})")
        return None
    if not isinstance(value, dict):
        warnings.append(f"{path.name}: non-object JSON skipped")
        return None
    return value


def _split_event_name(stem: str) -> tuple[str, str]:
    """``events_<run_id>_<arm>`` -> (run_id, arm). run_id is uuid4 hex (no underscores)."""
    body = stem[len("events_"):] if stem.startswith("events_") else stem
    run_id, _, arm = body.partition("_")
    return run_id, arm


def _split_call_name(stem: str) -> tuple[str, str]:
    """``<run_id>_<arm>`` -> (run_id, arm)."""
    run_id, _, arm = stem.partition("_")
    return run_id, arm


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Load every artifact under ``run_dir`` without modifying it."""
    root = Path(run_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"not a run directory: {root}")
    warnings: list[str] = []

    results: list[dict[str, Any]] = []
    canaries: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        value = _read_json(path, warnings)
        if value is None:
            continue
        value["_file"] = path.name
        if "budget_stats" in value:
            results.append(value)
        elif path.name.endswith("summary.json") and "passed" in value:
            canaries.append(value)

    lm_calls: list[dict[str, Any]] = []
    calls_dir = root / "lm_calls"
    if calls_dir.is_dir():
        for path in sorted(calls_dir.glob("*.jsonl")):
            run_id, arm = _split_call_name(path.stem)
            for row in _read_jsonl(path, warnings):
                row["_run_id"], row["_arm"], row["_file"] = run_id, arm, path.name
                lm_calls.append(row)

    events: list[dict[str, Any]] = []
    events_dir = root / "epistemic_events"
    if events_dir.is_dir():
        for path in sorted(events_dir.glob("events_*.jsonl")):
            run_id, arm = _split_event_name(path.stem)
            for row in _read_jsonl(path, warnings):
                row["_run_id"], row["_arm"], row["_file"] = run_id, arm, path.name
                events.append(row)

    ledger: list[dict[str, Any]] = []
    ledger_path = root / "ledger.jsonl"
    if ledger_path.is_file():
        ledger = _read_jsonl(ledger_path, warnings)

    return {
        "root": str(root),
        "results": results,
        "canaries": canaries,
        "lm_calls": lm_calls,
        "events": events,
        "ledger": ledger,
        "warnings": warnings,
    }


def apply_filters(data: dict[str, Any], arms: Any = None, status_codes: Any = None) -> dict[str, Any]:
    """Restrict a loaded run to the given arms and/or LM status codes.

    Read-only over the run directory: only the in-memory row lists are filtered.
    ``arms`` is a collection of arm names (repeatable ``--arm``); a row whose arm
    is missing or outside the collection is dropped when any arm filter is given.
    ``status_codes`` is a collection of int HTTP status codes (repeatable
    ``--status-code``); only lm_calls rows whose normalized status code is one of
    them survive, and rows without a status code are dropped when the filter is
    given. Canaries and the generic ledger are not arm-scoped and stay unfiltered.
    """
    arms_set = {str(a) for a in arms} if arms is not None else None
    codes_set = {int(c) for c in status_codes} if status_codes is not None else None
    if arms_set is None and codes_set is None:
        return data

    def keep_arm(row: dict[str, Any], *, drop_missing: bool) -> bool:
        if arms_set is None:
            return True
        for key in ("_arm", "arm", "arm_name"):
            value = row.get(key)
            if value is not None:
                return value in arms_set
        return not drop_missing

    filtered = dict(data)
    filtered["results"] = [r for r in data["results"] if arms_set is None or r.get("arm") in arms_set]
    filtered["lm_calls"] = [
        row for row in data["lm_calls"]
        if keep_arm(row, drop_missing=True) and (codes_set is None or _status_code_key(row.get("status_code")) in codes_set)
    ]
    filtered["events"] = [e for e in data["events"] if keep_arm(e, drop_missing=True)]
    filtered["canaries"] = [c for c in data["canaries"] if keep_arm(c, drop_missing=False)]
    filtered["ledger"] = [row for row in data["ledger"] if keep_arm(row, drop_missing=False)]
    filtered["warnings"] = list(data["warnings"])
    return filtered


# --------------------------------------------------------------------------- cost

def to_decimal(value: Any) -> Decimal | None:
    """Exact Decimal from a JSON number, using its shortest round-trip repr.

    Returns None for missing, non-numeric, boolean, or non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return Decimal(repr(value)) if isinstance(value, float) else Decimal(value)


def sum_costs(values: Any) -> dict[str, Any]:
    """Sum exact Decimal costs; report how many values were missing."""
    total = Decimal("0")
    counted = missing = 0
    for value in values:
        dec = to_decimal(value)
        if dec is None:
            missing += 1
        else:
            total += dec
            counted += 1
    return {"total": total, "counted": counted, "missing": missing}


def _group_costs(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key))].append(row.get("cost"))
    return {name: sum_costs(costs) for name, costs in sorted(groups.items())}


def cost_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Exact cost totals from LM attempt rows, plus a cross-check against run budgets."""
    calls = data["lm_calls"]
    lm = sum_costs(row.get("cost") for row in calls)
    budget_total = Decimal("0")
    budget_missing = 0
    for result in data["results"]:
        value = to_decimal((result.get("budget_stats") or {}).get("total_cost"))
        if value is None:
            budget_missing += 1
        else:
            budget_total += value
    lm_total = lm["total"]
    return {
        "total": lm_total,
        "counted": lm["counted"],
        "missing": lm["missing"],
        "by_role": _group_costs(calls, "role"),
        "by_model": _group_costs(calls, "model"),
        "by_arm": _group_costs(calls, "_arm"),
        "budget_total": budget_total,
        "budget_missing": budget_missing,
        "lm_minus_budget": lm_total - budget_total,
    }


# --------------------------------------------------------------------------- arms

def _survival_record(event: dict[str, Any]) -> dict[str, Any] | None:
    """Return a normalized survival-admission record, or None if not an admission event."""
    meta = event.get("metadata") or {}
    scope = meta.get("decision_scope")
    step = event.get("step")
    if scope == "proposal_survival_admission" and step:
        decision = step.get("decision") or {}
        return {
            "kind": "popperian_admission",
            "survived": bool(decision.get("accepted")),
            "calls": int(step.get("calls_consumed") or 0),
            "cost": to_decimal(step.get("cost_consumed")) or Decimal("0"),
        }
    debate = meta.get("debate")
    if scope == "proposal_survival_admission" and isinstance(debate, dict):
        return {
            "kind": "millian_debate",
            "survived": bool(debate.get("survived")),
            "calls": int(debate.get("calls_consumed") or 0),
            "cost": to_decimal(debate.get("cost_consumed")) or Decimal("0"),
        }
    return None


def arm_breakdown(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-arm proposal/survival counts, GEPA acceptance counts, and exact cost."""
    arms: dict[str, dict[str, Any]] = {}

    def bucket(arm: str) -> dict[str, Any]:
        return arms.setdefault(arm, {
            "arm": arm, "runs": set(), "proposals": 0, "survived": 0, "rejected": 0,
            "gepa_candidates": 0, "gepa_accepted": 0, "gepa_rejected": 0, "gepa_pending": 0,
            "calls": 0, "cost": Decimal("0"),
        })

    for event in data["events"]:
        arm = event.get("_arm", "")
        entry = bucket(arm)
        entry["runs"].add(event.get("_run_id", ""))
        record = _survival_record(event)
        if record is not None:
            entry["proposals"] += 1
            entry["survived" if record["survived"] else "rejected"] += 1
            entry["calls"] += record["calls"]
            entry["cost"] += record["cost"]
            continue
        meta = event.get("metadata") or {}
        proposal = meta.get("proposal")
        if meta.get("decision_scope") == "gepa_candidate_acceptance" and isinstance(proposal, dict):
            entry["gepa_candidates"] += 1
            accepted = proposal.get("accepted")
            if accepted is True:
                entry["gepa_accepted"] += 1
            elif accepted is False:
                entry["gepa_rejected"] += 1
            else:
                entry["gepa_pending"] += 1

    rows = []
    for arm in sorted(arms):
        entry = arms[arm]
        proposals = entry["proposals"]
        rows.append({
            **{k: v for k, v in entry.items() if k != "runs"},
            "runs": len(entry["runs"]),
            "survival_rate": (entry["survived"] / proposals) if proposals else None,
        })
    return rows


# --------------------------------------------------------------------------- failures

def _status_code_key(value: Any) -> Any:
    """Normalize an HTTP status code for grouping.

    Missing codes group as ``None``; non-int codes (strings, floats, bools, ...)
    are stringified so they never crash or collide with int codes.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return str(value)
    return value


def failure_by_status_code(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Count lm_calls rows by (status_code, retry_kind).

    Every attempt row is counted, success or failure. Missing status codes
    group under ``None`` and non-int codes are stringified safely. Missing
    retry_kinds group under ``None``. Rows sort by status code then kind.
    """
    counter: Counter[tuple[Any, str | None]] = Counter()
    for row in data["lm_calls"]:
        code = _status_code_key(row.get("status_code"))
        kind = row.get("retry_kind")
        kind = str(kind) if kind is not None else None
        counter[(code, kind)] += 1
    items = sorted(
        counter.items(),
        key=lambda kv: (kv[0][0] is None, str(kv[0][0]), str(kv[0][1] or "")),
    )
    return [
        {"status_code": code, "retry_kind": kind, "count": count}
        for (code, kind), count in items
    ]


def failure_slices(data: dict[str, Any], top: int = 5) -> dict[str, Any]:
    """Status counts, provider-attempt error slices, and most common messages."""
    results = data["results"]
    by_status = Counter(str(r.get("status")) for r in results)
    by_arm_status: Counter[tuple[str, str]] = Counter(
        (str(r.get("arm")), str(r.get("status"))) for r in results
    )
    messages = Counter(str(r.get("message")) for r in results if r.get("status") != "success")

    error_rows = [row for row in data["lm_calls"] if row.get("error")]
    by_error_kind: Counter[tuple[str, str, str]] = Counter(
        (str(row.get("role")), str(row.get("retry_kind") or "fatal"),
         str(row.get("status_code")))
        for row in error_rows
    )
    attempts = len(data["lm_calls"])
    recovered = sum(
        1 for row in data["lm_calls"]
        if not row.get("error") and isinstance(row.get("attempt"), int) and row["attempt"] > 1
    )

    finalizations = [
        e for e in data["events"]
        if e.get("event_type") == "finalization"
        and (e.get("metadata") or {}).get("status") not in (None, "success")
    ]
    return {
        "runs_by_status": dict(by_status),
        "runs_by_arm_status": {f"{a}|{s}": n for (a, s), n in sorted(by_arm_status.items())},
        "top_run_messages": messages.most_common(top),
        "lm_attempts": attempts,
        "lm_failed_attempts": len(error_rows),
        "lm_calls_recovered_after_retry": recovered,
        "lm_errors_by_role_kind_status": [
            {"role": role, "kind": kind, "status_code": code, "count": n}
            for (role, kind, code), n in sorted(by_error_kind.items())
        ],
        "lm_calls_by_status_code": failure_by_status_code(data),
        "finalizations_not_success": [
            {"arm": e.get("_arm"), "run_id": e.get("_run_id"),
             "status": (e.get("metadata") or {}).get("status"),
             "message": (e.get("metadata") or {}).get("message")}
            for e in finalizations
        ],
    }


# --------------------------------------------------------------------------- stability

def seed_stability(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-arm seed spread of ``test_mean`` from the report's run rows.

    Read-only; operates on the already-loaded report. Missing or non-finite
    scores are excluded from min/max/mean and counted under ``missing``.
    Arms with no scored runs report min/max/mean of None; a single scored
    seed yields min == max == mean. Never raises on empty input.
    """
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.get("runs") or []:
        arm = row.get("arm")
        by_arm[str(arm) if arm is not None else ""].append(row)

    rows: list[dict[str, Any]] = []
    for arm in sorted(by_arm):
        entries = by_arm[arm]
        seeds = {row.get("seed") for row in entries}
        scores: list[float] = []
        missing = 0
        for row in entries:
            value = row.get("test_mean")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                missing += 1
                continue
            if not math.isfinite(value):
                missing += 1
                continue
            scores.append(float(value))
        rows.append({
            "arm": arm,
            "runs": len(entries),
            "seed_count": len(seeds),
            "scored": len(scores),
            "missing": missing,
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "mean": (sum(scores) / len(scores)) if scores else None,
        })
    return rows


# --------------------------------------------------------------------------- tables

def summary_table(rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    """Project rows onto ``columns`` (missing keys become None)."""
    return [{column: row.get(column) for column in columns} for row in rows]


def format_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Plain-text table for terminal output."""
    cells = [[_fmt(row.get(c)) for c in columns] for row in summary_table(rows, columns)]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    header = "  ".join(c.ljust(widths[i]) for i, c in enumerate(columns))
    lines = [header, "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(widths[i]) for i, v in enumerate(r)) for r in cells]
    return "\n".join(lines)


def write_arms_csv(rows: list[dict[str, Any]], out: Any = None) -> None:
    """Write the per-arm table as CSV (default: stdout). Writes nothing to disk."""
    writer = csv.writer(out if out is not None else sys.stdout, lineterminator="\n")
    writer.writerow(ARM_COLUMNS)
    for row in summary_table(rows, ARM_COLUMNS):
        writer.writerow(["" if row[c] is None else _jsonable_cell(row[c]) for c in ARM_COLUMNS])


def _jsonable_cell(value: Any) -> Any:
    return str(value) if isinstance(value, Decimal) else value


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


# --------------------------------------------------------------------------- top level

def inspect_run(run_dir: str | Path, arms: Any = None, status_codes: Any = None) -> dict[str, Any]:
    """Structured, JSON-compatible-ish report (Decimal for exact costs).

    ``arms`` / ``status_codes`` optionally restrict the report to the named arms
    and/or lm_calls rows carrying one of the given int status codes (repeatable
    CLI filters). The run directory itself is never written.
    """
    data = apply_filters(load_run(run_dir), arms, status_codes)
    arms_rows = arm_breakdown(data)
    report = {
        "root": data["root"],
        "overview": {
            "runs": len(data["results"]),
            "canary_summaries": len(data["canaries"]),
            "lm_attempts": len(data["lm_calls"]),
            "events": len(data["events"]),
            "ledger_rows": len(data["ledger"]),
            "warnings": list(data["warnings"]),
        },
        "cost": cost_summary(data),
        "arms": arms_rows,
        "failures": failure_slices(data),
        "runs": summary_table(
            [{**r, "test_mean": r.get("test_mean")} for r in data["results"]],
            ["arm", "benchmark", "budget", "seed", "status", "test_mean"],
        ),
    }
    report["seed_stability"] = seed_stability(report)
    return report


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, Decimal):
        return str(value)
    return value


def _render_text(report: dict[str, Any], section: str) -> str:
    out: list[str] = []
    if section in ("overview", "all"):
        o = report["overview"]
        out.append(f"root: {report['root']}")
        out.append(
            f"runs={o['runs']} canary_summaries={o['canary_summaries']} "
            f"lm_attempts={o['lm_attempts']} events={o['events']} ledger_rows={o['ledger_rows']}"
        )
        out += [f"warning: {w}" for w in o["warnings"]]
        stability = report.get("seed_stability") or []
        if stability:
            out.append("\nper-arm seed stability (test_mean):")
            out.append(format_table(stability,
                                    ["arm", "runs", "seed_count", "scored", "missing",
                                     "min", "max", "mean"]))
    if section in ("cost", "all"):
        c = report["cost"]
        out.append(f"\nLM cost total={c['total']} counted={c['counted']} missing={c['missing']}")
        out.append(f"run budget total={c['budget_total']} lm_minus_budget={c['lm_minus_budget']}")
        out.append("\nby role:")
        out.append(format_table(
            [{"role": k, **v} for k, v in c["by_role"].items()],
            ["role", "total", "counted", "missing"]))
    if section in ("arms", "all"):
        out.append("\nper-arm proposal/survival:")
        out.append(format_table(report["arms"], ARM_COLUMNS))
    if section in ("failures", "all"):
        f = report["failures"]
        out.append(f"\nruns by status: {f['runs_by_status']}")
        out.append(f"lm attempts={f['lm_attempts']} failed={f['lm_failed_attempts']} "
                   f"recovered={f['lm_calls_recovered_after_retry']}")
        out.append(format_table(f["lm_errors_by_role_kind_status"],
                                ["role", "kind", "status_code", "count"]))
        out.append("\\nlm calls by status code / retry kind:")
        out.append(format_table(f["lm_calls_by_status_code"],
                                ["status_code", "retry_kind", "count"]))
        for message, count in f["top_run_messages"]:
            out.append(f"  {count}x {message}")
    return "\n".join(out)


def arm_jsonl_lines(report: dict[str, Any]) -> list[str]:
    """One compact JSON summary line per arm; Decimal costs stay exact strings."""
    lines = []
    for row in report["arms"]:
        payload = _jsonable(row)
        lines.append(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only offline inspector for run directories.")
    parser.add_argument("run_dir", help="results directory containing run JSON, lm_calls/, epistemic_events/")
    parser.add_argument("--arm", action="append", default=None, metavar="ARM",
                        help="keep only this arm (repeatable)")
    parser.add_argument("--status-code", action="append", default=None, metavar="CODE", type=int,
                        help="keep only lm_calls rows with this int status code (repeatable)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="emit the structured report as JSON")
    output.add_argument("--csv", action="store_true", help="write the per-arm table as CSV to stdout")
    output.add_argument("--jsonl", action="store_true",
                        help="emit one compact JSON summary line per arm")
    parser.add_argument("--section", choices=(*SECTIONS, "all"), default="all")
    args = parser.parse_args(argv)
    try:
        report = inspect_run(args.run_dir, arms=args.arm, status_codes=args.status_code)
    except NotADirectoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.csv:
        write_arms_csv(report["arms"])
    elif args.jsonl:
        for line in arm_jsonl_lines(report):
            print(line)
    elif args.json:
        payload = report if args.section == "all" else {"root": report["root"], args.section: report[args.section]}
        print(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
    else:
        print(_render_text(report, args.section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
