"""Analysis tools for epistemic events."""

from typing import List, Dict, Any
from collections import defaultdict

from experiments.theory_driven.events.schema import EpistemicEvent, LakatosLabel


class EventAnalyzer:
    """Analyzes epistemic events to extract insights."""
    
    def __init__(self, events: List[EpistemicEvent]):
        """Initialize analyzer.
        
        Args:
            events: List of events to analyze
        """
        self.events = events
    
    def build_lineage_tree(self) -> Dict[str, List[str]]:
        """Build lineage tree from candidate IDs.
        
        Returns:
            Dict mapping parent_id -> list of child_ids
        """
        tree = defaultdict(list)
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                conjecture = event.step.conjecture
                parent_id = conjecture.parent_id or "root"
                candidate_id = conjecture.candidate_id
                
                tree[parent_id].append(candidate_id)
        
        return dict(tree)
    
    def get_lineage_path(self, candidate_id: str) -> List[str]:
        """Get full lineage path from root to candidate.
        
        Args:
            candidate_id: Candidate ID
            
        Returns:
            List of candidate IDs from root to this candidate
        """
        # Build parent mapping
        parent_map = {}
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                conjecture = event.step.conjecture
                if conjecture.parent_id:
                    parent_map[conjecture.candidate_id] = conjecture.parent_id
        
        # Trace back to root
        path = [candidate_id]
        current = candidate_id
        
        while current in parent_map:
            current = parent_map[current]
            path.insert(0, current)
        
        return path
    
    def count_by_lakatos_label(self) -> Dict[LakatosLabel, int]:
        """Count steps by Lakatos label.
        
        Returns:
            Dict mapping label -> count
        """
        counts = defaultdict(int)
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                label = event.step.lakatos_label
                counts[label] += 1
        
        return dict(counts)
    
    def get_progressive_ratio(self) -> float:
        """Get ratio of progressive to total labeled steps.
        
        Returns:
            Ratio (0-1) or -1 if no labeled steps
        """
        counts = self.count_by_lakatos_label()
        
        progressive = counts.get(LakatosLabel.PROGRESSIVE, 0)
        degenerating = counts.get(LakatosLabel.DEGENERATING, 0)
        total_labeled = progressive + degenerating
        
        if total_labeled == 0:
            return -1.0
        
        return progressive / total_labeled
    
    def compute_cost_breakdown(self) -> Dict[str, Any]:
        """Compute cost breakdown across steps.
        
        Returns:
            Dict with cost statistics
        """
        total_calls = 0
        total_cost = 0.0
        
        costs_by_label = defaultdict(lambda: {"calls": 0, "cost": 0.0})
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                step = event.step
                
                total_calls += step.calls_consumed
                total_cost += step.cost_consumed
                
                label = step.lakatos_label
                costs_by_label[label]["calls"] += step.calls_consumed
                costs_by_label[label]["cost"] += step.cost_consumed
        
        return {
            "total_calls": total_calls,
            "total_cost": total_cost,
            "by_label": dict(costs_by_label),
        }
    
    def extract_timeline(self) -> List[Dict[str, Any]]:
        """Extract timeline of events for visualization.
        
        Returns:
            List of timeline entries
        """
        timeline = []
        
        for event in self.events:
            entry = {
                "event_id": event.event_id,
                "event_type": event.event_type,
                "timestamp": event.timestamp,
            }
            
            if event.event_type == "optimization_step" and event.step:
                step = event.step
                entry.update({
                    "step_id": step.step_id,
                    "iteration": step.iteration,
                    "candidate_id": step.conjecture.candidate_id,
                    "parent_id": step.conjecture.parent_id,
                    "accepted": step.decision.accepted,
                    "lakatos_label": step.lakatos_label.value,
                    "calls": step.calls_consumed,
                    "cost": step.cost_consumed,
                })
            
            timeline.append(entry)
        
        return timeline
    
    def compare_candidates(
        self,
        candidate_id_a: str,
        candidate_id_b: str
    ) -> Dict[str, Any]:
        """Compare two candidates.
        
        Args:
            candidate_id_a: First candidate ID
            candidate_id_b: Second candidate ID
            
        Returns:
            Comparison data
        """
        # Find events for each candidate
        event_a = None
        event_b = None
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                cid = event.step.conjecture.candidate_id
                if cid == candidate_id_a:
                    event_a = event
                if cid == candidate_id_b:
                    event_b = event
        
        if not event_a or not event_b:
            return {"error": "One or both candidates not found"}
        
        step_a = event_a.step
        step_b = event_b.step
        # Both events were selected only when their step was present.
        assert step_a is not None and step_b is not None
        
        return {
            "candidate_a": {
                "id": candidate_id_a,
                "instruction": step_a.conjecture.new_instruction,
                "score": step_a.test_outcome.score,
                "accepted": step_a.decision.accepted,
                "lakatos": step_a.lakatos_label.value,
                "calls": step_a.calls_consumed,
            },
            "candidate_b": {
                "id": candidate_id_b,
                "instruction": step_b.conjecture.new_instruction,
                "score": step_b.test_outcome.score,
                "accepted": step_b.decision.accepted,
                "lakatos": step_b.lakatos_label.value,
                "calls": step_b.calls_consumed,
            },
        }
    
    def get_refutation_patterns(self) -> List[Dict[str, Any]]:
        """Extract patterns from refutations (for Popperian arms).
        
        Returns:
            List of refutation patterns
        """
        patterns = []
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                if event.step.refutations:
                    for ref in event.step.refutations:
                        patterns.append({
                            "step_id": event.step.step_id,
                            "claim": ref.claim,
                            "severity": ref.severity,
                            "n_counterexamples": len(ref.counterexample_ids),
                            "fix": ref.proposed_fix,
                        })
        
        return patterns
    
    def get_clause_credence_evolution(self) -> Dict[int, List[float]]:
        """Track how clause credences evolve over time.
        
        Returns:
            Dict mapping clause_id -> list of credences over time
        """
        evolution = defaultdict(list)
        
        for event in self.events:
            if event.event_type == "optimization_step" and event.step:
                if event.step.clause_credences:
                    for cc in event.step.clause_credences:
                        evolution[cc.clause_id].append(cc.credence_after or cc.credence_before)
        
        return dict(evolution)
    
    
    def compare_cross_arm_events(self, arm_events_dict: Dict[str, 'EventAnalyzer']) -> Dict[str, Any]:
        """Compare events across multiple arms.
        
        Args:
            arm_events_dict: Dict mapping arm_name -> EventAnalyzer
            
        Returns:
            Dict with per-arm metrics and pairwise comparisons
        """
        if not arm_events_dict:
            return {
                "error": "No arms provided for comparison",
                "arms": {},
                "comparisons": {}
            }
            
        # Collect per-arm metrics
        arm_metrics = {}
        
        for arm_name, analyzer in arm_events_dict.items():
            # Get step counts
            step_count = sum(
                1 for event in analyzer.events 
                if event.event_type == "optimization_step" and event.step
            )
            
            # Get Lakatos label distribution
            lakatos_counts = analyzer.count_by_lakatos_label()
            
            # Calculate survival pass rate
            survival_passed = 0
            survival_total = 0
            for event in analyzer.events:
                if (event.event_type == "optimization_step" and event.step and 
                    event.step.test_outcome.survival_check):
                    survival_total += 1
                    if event.step.test_outcome.survived:
                        survival_passed += 1
            
            survival_pass_rate = (
                survival_passed / survival_total if survival_total > 0 else 0.0
            )
            
            arm_metrics[arm_name] = {
                "step_count": step_count,
                "lakatos_distribution": lakatos_counts,
                "survival_pass_rate": survival_pass_rate,
                "survival_passed": survival_passed,
                "survival_total": survival_total
            }
        
        # Calculate pairwise comparisons
        comparisons = {}
        arm_names = list(arm_events_dict.keys())
        
        for i, arm_a in enumerate(arm_names):
            for arm_b in arm_names[i+1:]:
                # Step count delta
                step_delta = (arm_metrics[arm_a]["step_count"] - 
                             arm_metrics[arm_b]["step_count"])
                
                # Progressive ratio deltas
                prog_a = arm_metrics[arm_a]["lakatos_distribution"].get(LakatosLabel.PROGRESSIVE, 0)
                total_a = sum(arm_metrics[arm_a]["lakatos_distribution"].values())
                ratio_a = prog_a / total_a if total_a > 0 else 0.0
                
                prog_b = arm_metrics[arm_b]["lakatos_distribution"].get(LakatosLabel.PROGRESSIVE, 0)
                total_b = sum(arm_metrics[arm_b]["lakatos_distribution"].values())
                ratio_b = prog_b / total_b if total_b > 0 else 0.0
                
                progressive_ratio_delta = ratio_a - ratio_b
                
                # Survival pass rate delta
                survival_delta = (arm_metrics[arm_a]["survival_pass_rate"] - 
                                 arm_metrics[arm_b]["survival_pass_rate"])
                
                comparisons[f"{arm_a}_vs_{arm_b}"] = {
                    "step_count_delta": step_delta,
                    "progressive_ratio_delta": progressive_ratio_delta,
                    "survival_pass_rate_delta": survival_delta
                }
        
        return {
            "arms": arm_metrics,
            "comparisons": comparisons
        }


def format_arm_comparison(comparison):
    """Render a plain ASCII aligned table for the output of compare_arm_events(comparison).

    Args:
        comparison (dict): The dict output of compare_arm_events with keys 'arms' and 'comparisons'.

    Returns:
        str: ASCII table string summarizing the comparison deltas.
    """
    headers = ["Comparison", "Step Count Delta", "Progressive Ratio Delta", "Survival Pass Rate Delta"]
    rows = []
    for key, metrics in comparison.get("comparisons", {}).items():
        rows.append([
            key,
            str(metrics["step_count_delta"]),
            f"{metrics['progressive_ratio_delta']:.3f}",
            f"{metrics['survival_pass_rate_delta']:.3f}"
        ])

    # Calculate column widths including headers
    col_widths = [max(len(str(row[i])) for row in ([headers] + rows)) for i in range(len(headers))]

    # Create format string for each row
    fmt_string = "  ".join(f"{{:<{w}}}" for w in col_widths)

    # Compose output
    lines = [fmt_string.format(*headers)]
    lines.append("  ".join("-" * w for w in col_widths))
    for row in rows:
        lines.append(fmt_string.format(*row))

    return "\n".join(lines)


def format_arm_comparison_markdown(
    comparison: Dict[str, Any],
    *,
    highlight_threshold: float = 0.10,
) -> str:
    """Render a GitHub-flavored Markdown table for compare_arm_events output.

    Each pairwise comparison becomes a row. Rows whose
    ``abs(progressive_ratio_delta) >= highlight_threshold`` or whose
    ``abs(survival_pass_rate_delta) >= highlight_threshold`` are flagged in the
    ``Flag`` column so they stand out. With no pairwise comparisons, a concise
    Markdown note is returned instead of a table.

    Args:
        comparison (dict): The dict output of compare_arm_events with keys 'arms' and 'comparisons'.
        highlight_threshold (float): Minimum absolute delta (inclusive) that flags a row. Must be >= 0.

    Returns:
        str: GitHub-flavored Markdown table string, or a note when there is nothing to compare.

    Raises:
        ValueError: If highlight_threshold is negative.
    """
    if highlight_threshold < 0:
        raise ValueError(
            f"highlight_threshold must be >= 0, got {highlight_threshold}"
        )

    comparisons = comparison.get("comparisons") or {}
    if not comparisons:
        return "No arm comparisons to report."

    headers = [
        "Comparison",
        "Step Count Delta",
        "Progressive Ratio Delta",
        "Survival Pass Rate Delta",
        "Flag",
    ]

    rows = []
    for key, metrics in comparisons.items():
        step_delta = metrics.get("step_count_delta", 0)
        prog_delta = float(metrics.get("progressive_ratio_delta", 0.0))
        surv_delta = float(metrics.get("survival_pass_rate_delta", 0.0))

        flagged = (
            abs(prog_delta) >= highlight_threshold
            or abs(surv_delta) >= highlight_threshold
        )

        rows.append([
            key,
            str(step_delta),
            f"{prog_delta:.3f}",
            f"{surv_delta:.3f}",
            "⚠" if flagged else "",
        ])

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join([" --- "] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)
