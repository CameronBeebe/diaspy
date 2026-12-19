"""Test cross-arm event comparison functionality."""

import copy

import pytest
from typing import List

from experiments.theory_driven.events import (
    EventEmitter,
    EventAnalyzer,
    Conjecture,
    TestSelection,
    TestOutcome,
    AcceptRejectDecision,
    LakatosLabel,
    EpistemicEvent,
)
from experiments.theory_driven.events.analysis import format_arm_comparison_markdown


def create_mock_events_for_arm(arm_name: str, num_steps: int = 3) -> List[EpistemicEvent]:
    """Create mock events for a specific arm."""
    emitter = EventEmitter(
        experiment_name="test_exp",
        benchmark_name="test_bench",
        run_id=f"test_run_{arm_name}",
        arm_name=arm_name
    )
    
    events = []
    
    # Add initialization event
    init_event = emitter.emit_initialization({"arm": arm_name})
    events.append(init_event)
    
    # Add optimization steps
    for i in range(num_steps):
        conjecture = Conjecture(
            candidate_id=f"{arm_name}_candidate_{i:03d}",
            parent_id=f"{arm_name}_candidate_{i-1:03d}" if i > 0 else None,
            module_name="test_module",
            old_instruction=f"Old instruction {i}",
            new_instruction=f"New instruction {i}",
            generated_by=arm_name,
        )
        
        # Alternate between progressive and degenerating labels
        lakatos_label = (LakatosLabel.PROGRESSIVE if i % 2 == 0 
                         else LakatosLabel.DEGENERATING)
        
        test_selection = TestSelection(
            test_type="full_validation" if i % 2 == 0 else "minibatch",
            example_ids=list(range(10)),
            example_count=10,
            selection_rationale="Test selection",
            test_cost_units=10,
        )
        
        # For the last step, make it a survival check
        is_survival_check = (i == num_steps - 1)
        
        test_outcome = TestOutcome(
            passed=(i % 2 == 0),  # Alternate pass/fail
            score=0.8 if i % 2 == 0 else 0.3,
            example_scores=[0.8] * 10 if i % 2 == 0 else [0.3] * 10,
            survival_check=is_survival_check,
            survived=True if is_survival_check else None,  # Survived if it was a survival check
        )
        
        decision = AcceptRejectDecision(
            accepted=(i % 2 == 0),
            decision_reason="Test reason",
            survival_check_passed=True if is_survival_check else None,
        )
        
        # Emit step
        step_event = emitter.emit_step(
            conjecture=conjecture,
            test_selection=test_selection,
            test_outcome=test_outcome,
            decision=decision,
            calls_consumed=5,
            cost_consumed=0.01,
            lakatos_label=lakatos_label,
        )
        events.append(step_event)
    
    return events


def test_compare_cross_arm_events_empty():
    """Test cross-arm comparison with empty input."""
    analyzer = EventAnalyzer([])
    result = analyzer.compare_cross_arm_events({})
    
    assert result["error"] == "No arms provided for comparison"
    assert result["arms"] == {}
    assert result["comparisons"] == {}


def test_compare_cross_arm_events_single_arm():
    """Test cross-arm comparison with single arm."""
    # Create events for one arm
    arm_a_events = create_mock_events_for_arm("arm_a", 3)
    analyzer_a = EventAnalyzer(arm_a_events)
    
    # Compare with just one arm
    result = analyzer_a.compare_cross_arm_events({
        "arm_a": analyzer_a
    })
    
    assert "error" not in result
    assert "arm_a" in result["arms"]
    assert result["arms"]["arm_a"]["step_count"] == 3
    assert result["comparisons"] == {}  # No comparisons with only one arm


def test_compare_cross_arm_events_multiple_arms():
    """Test cross-arm comparison with multiple arms."""
    # Create events for multiple arms
    arm_a_events = create_mock_events_for_arm("arm_a", 3)
    arm_b_events = create_mock_events_for_arm("arm_b", 5)
    
    analyzer_a = EventAnalyzer(arm_a_events)
    analyzer_b = EventAnalyzer(arm_b_events)
    
    # Compare arms
    result = analyzer_a.compare_cross_arm_events({
        "arm_a": analyzer_a,
        "arm_b": analyzer_b
    })
    
    assert "error" not in result
    assert "arm_a" in result["arms"]
    assert "arm_b" in result["arms"]
    
    # Check step counts
    assert result["arms"]["arm_a"]["step_count"] == 3
    assert result["arms"]["arm_b"]["step_count"] == 5
    
    # Check Lakatos distribution includes both labels
    assert LakatosLabel.PROGRESSIVE in result["arms"]["arm_a"]["lakatos_distribution"]
    assert LakatosLabel.DEGENERATING in result["arms"]["arm_a"]["lakatos_distribution"]
    
    # Check comparisons exist
    assert "arm_a_vs_arm_b" in result["comparisons"]
    assert result["comparisons"]["arm_a_vs_arm_b"]["step_count_delta"] == -2  # 3 - 5


def test_compare_cross_arm_events_survival_rates():
    """Test cross-arm comparison with survival pass rates."""
    # Create events for arms with survival checks
    arm_a_events = create_mock_events_for_arm("arm_a", 4)  # Last step has survival check
    arm_b_events = create_mock_events_for_arm("arm_b", 4)  # Last step has survival check
    
    # Modify the last events to ensure they have survival outcomes
    for events in [arm_a_events, arm_b_events]:
        for event in events:
            if (event.event_type == "optimization_step" and event.step and 
                event.step.test_outcome.survival_check):
                # Ensure survival outcome is properly set
                event.step.test_outcome.survived = True
    
    analyzer_a = EventAnalyzer(arm_a_events)
    analyzer_b = EventAnalyzer(arm_b_events)
    
    # Compare arms
    result = analyzer_a.compare_cross_arm_events({
        "arm_a": analyzer_a,
        "arm_b": analyzer_b
    })
    
    assert "arm_a" in result["arms"]
    assert "arm_b" in result["arms"]
    
    # Both arms should have survival checks
    assert result["arms"]["arm_a"]["survival_total"] >= 1
    assert result["arms"]["arm_b"]["survival_total"] >= 1


def test_compare_cross_arm_events_edge_cases():
    """Test edge cases in cross-arm comparison."""
    # Create events for arms with no steps
    emitter = EventEmitter(
        experiment_name="test_exp",
        benchmark_name="test_bench",
        run_id="test_run_empty",
        arm_name="empty_arm"
    )
    
    empty_events = [emitter.emit_initialization({"arm": "empty"})]
    empty_analyzer = EventAnalyzer(empty_events)
    
    # Create events for normal arm
    normal_events = create_mock_events_for_arm("normal_arm", 2)
    normal_analyzer = EventAnalyzer(normal_events)
    
    # Compare empty arm with normal arm
    result = normal_analyzer.compare_cross_arm_events({
        "empty_arm": empty_analyzer,
        "normal_arm": normal_analyzer
    })
    
    # Empty arm should have 0 steps
    assert result["arms"]["empty_arm"]["step_count"] == 0
    assert result["arms"]["normal_arm"]["step_count"] == 2
    
    # Check that comparison handles zero division correctly
    assert "empty_arm_vs_normal_arm" in result["comparisons"]
    assert isinstance(result["comparisons"]["empty_arm_vs_normal_arm"]["step_count_delta"], int)


def test_compare_cross_arm_events_no_survival_checks():
    """Test cross-arm comparison when no survival checks exist."""
    # Create events without survival checks
    arm_a_events = create_mock_events_for_arm("arm_a", 3)
    
    # Remove survival check flags
    for event in arm_a_events:
        if (event.event_type == "optimization_step" and event.step and 
            event.step.test_outcome):
            event.step.test_outcome.survival_check = False
            event.step.test_outcome.survived = None
    
    analyzer_a = EventAnalyzer(arm_a_events)
    
    result = analyzer_a.compare_cross_arm_events({
        "arm_a": analyzer_a
    })
    
    # Should handle zero survival checks gracefully
    assert result["arms"]["arm_a"]["survival_total"] == 0
    assert result["arms"]["arm_a"]["survival_pass_rate"] == 0.0


def test_markdown_empty_comparisons_returns_note():
    """Empty comparisons yield a concise Markdown note, not a table or crash."""
    result = format_arm_comparison_markdown({"arms": {}, "comparisons": {}})
    assert result == "No arm comparisons to report."
    # Missing key and falsy comparisons behave the same way.
    assert format_arm_comparison_markdown({}) == "No arm comparisons to report."
    assert format_arm_comparison_markdown(
        {"arms": {}, "comparisons": None}
    ) == "No arm comparisons to report."
    assert format_arm_comparison_markdown(
        {"error": "No arms provided for comparison"}
    ) == "No arm comparisons to report."


def test_markdown_row_content_and_flags():
    """Rows render deltas and the Flag column marks highlighted rows."""
    comparison = {
        "arms": {},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": -2,
                "progressive_ratio_delta": 0.5,
                "survival_pass_rate_delta": 0.0,
            },
            "c_vs_d": {
                "step_count_delta": 1,
                "progressive_ratio_delta": 0.05,
                "survival_pass_rate_delta": 0.02,
            },
        },
    }
    result = format_arm_comparison_markdown(comparison)
    lines = result.split("\n")
    assert lines[0] == (
        "| Comparison | Step Count Delta | Progressive Ratio Delta "
        "| Survival Pass Rate Delta | Flag |"
    )
    assert lines[1] == "| --- | --- | --- | --- | --- |"
    assert "| a_vs_b | -2 | 0.500 | 0.000 | ⚠ |" in lines
    assert "| c_vs_d | 1 | 0.050 | 0.020 |  |" in lines


def test_markdown_flags_on_survival_delta():
    """A row is flagged when abs(survival_pass_rate_delta) >= threshold."""
    comparison = {
        "arms": {},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.0,
                "survival_pass_rate_delta": -0.25,
            },
        },
    }
    lines = format_arm_comparison_markdown(comparison).split("\n")
    assert lines[2].endswith("⚠ |")


def test_markdown_flags_boundary_inclusive():
    """Deltas exactly equal to highlight_threshold are flagged."""
    comparison = {
        "arms": {},
        "comparisons": {
            "exact_prog": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.10,
                "survival_pass_rate_delta": 0.0,
            },
            "exact_surv": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.0,
                "survival_pass_rate_delta": -0.10,
            },
            "below": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.099,
                "survival_pass_rate_delta": 0.099,
            },
        },
    }
    lines = format_arm_comparison_markdown(comparison).split("\n")
    assert lines[2].endswith("⚠ |")  # exact_prog
    assert lines[3].endswith("⚠ |")  # exact_surv
    assert lines[4].endswith("|  |")


def test_markdown_custom_threshold():
    """highlight_threshold is keyword-only and shifts which rows flag."""
    comparison = {
        "arms": {},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.5,
                "survival_pass_rate_delta": 0.0,
            },
        },
    }
    default_lines = format_arm_comparison_markdown(comparison).split("\n")
    assert default_lines[2].endswith("⚠ |")
    strict_lines = format_arm_comparison_markdown(
        comparison, highlight_threshold=0.6
    ).split("\n")
    assert strict_lines[2].endswith("|  |")
    loose_lines = format_arm_comparison_markdown(
        comparison, highlight_threshold=0.4
    ).split("\n")
    assert loose_lines[2].endswith("⚠ |")


def test_markdown_threshold_is_keyword_only():
    """highlight_threshold cannot be passed positionally."""
    comparison = {"arms": {}, "comparisons": {}}
    with pytest.raises(TypeError):
        format_arm_comparison_markdown(comparison, 0.5)  # type: ignore[call-arg]


def test_markdown_negative_threshold_raises():
    """A negative highlight_threshold raises ValueError."""
    comparison = {
        "arms": {},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.5,
                "survival_pass_rate_delta": 0.0,
            },
        },
    }
    with pytest.raises(ValueError):
        format_arm_comparison_markdown(comparison, highlight_threshold=-0.1)
    # Even with nothing to compare, validation still applies.
    with pytest.raises(ValueError):
        format_arm_comparison_markdown(
            {"arms": {}, "comparisons": {}}, highlight_threshold=-1e-9
        )


def test_markdown_zero_threshold_allowed():
    """highlight_threshold == 0 is valid and flags every row inclusive of zero deltas."""
    comparison = {
        "arms": {},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": 0,
                "progressive_ratio_delta": 0.0,
                "survival_pass_rate_delta": 0.0,
            },
        },
    }
    lines = format_arm_comparison_markdown(
        comparison, highlight_threshold=0
    ).split("\n")
    assert lines[2].endswith("⚠ |")


def test_markdown_is_read_only():
    """The formatter must not mutate the comparison dict."""
    comparison = {
        "arms": {"arm_a": {"step_count": 3}},
        "comparisons": {
            "a_vs_b": {
                "step_count_delta": -2,
                "progressive_ratio_delta": 0.5,
                "survival_pass_rate_delta": 0.25,
            },
        },
    }
    snapshot = copy.deepcopy(comparison)
    format_arm_comparison_markdown(comparison)
    assert comparison == snapshot


def test_markdown_end_to_end_with_compare_cross_arm_events():
    """Formatter flags rows produced by compare_cross_arm_events."""
    arm_a_events = create_mock_events_for_arm("arm_a", 3)
    arm_b_events = create_mock_events_for_arm("arm_b", 3)
    # arm_a survives its survival check; arm_b does not -> survival delta 1.0
    for event in arm_b_events:
        if (
            event.event_type == "optimization_step"
            and event.step
            and event.step.test_outcome.survival_check
        ):
            event.step.test_outcome.survived = False

    analyzer_a = EventAnalyzer(arm_a_events)
    analyzer_b = EventAnalyzer(arm_b_events)
    result = analyzer_a.compare_cross_arm_events(
        {"arm_a": analyzer_a, "arm_b": analyzer_b}
    )
    lines = format_arm_comparison_markdown(result).split("\n")
    row = lines[2]
    assert row.startswith("| arm_a_vs_arm_b |")
    assert row.endswith("⚠ |")
    assert "1.000" in row  # survival_pass_rate_delta


if __name__ == "__main__":
    pytest.main([__file__, "-v"])