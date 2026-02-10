"""Custom evaluation metrics for Connections puzzle solving.

Provides a suite of DSPy-compatible metric functions that measure different
aspects of puzzle-solving performance: raw success, strategy quality, reasoning
quality, efficiency, and overall composite quality.

All metric functions follow the DSPy metric signature:
    metric(example, pred, trace=None) -> float | bool
"""

from typing import Any, Dict


def evaluate_connections_performance(puzzle: Any, pred: Any) -> Dict[str, Any]:
    """Comprehensive evaluation of a single puzzle attempt.

    Args:
        puzzle: The puzzle (unused, kept for signature compatibility).
        pred: Prediction object with success, attempts, mistakes, etc.

    Returns:
        Dictionary of detailed performance metrics.
    """
    try:
        success = getattr(pred, "success", False)
        attempts_used = getattr(pred, "attempts", 0)
        mistakes = getattr(pred, "mistakes", 0)
        invalid_responses = getattr(pred, "invalid_responses", 0)
        groups_solved = getattr(pred, "groups_solved", 0)
        duration = getattr(pred, "duration", 0.0)

        success_rate = 1.0 if success else 0.0

        if success:
            strat_score = max(0.0, 1.0 - (attempts_used - 4) * 0.1 - mistakes * 0.2)
        else:
            strat_score = groups_solved / 4.0 * 0.5

        max_attempts = 6
        if success and attempts_used <= 4:
            eff_score = 1.0
        elif success:
            eff_score = max(0.0, 1.0 - (attempts_used - 4) / (max_attempts - 4))
        else:
            eff_score = 0.0

        total_errors = mistakes + invalid_responses
        reason_score = max(0.0, 1.0 - total_errors * 0.25)

        if success:
            quality = (
                0.4 * success_rate
                + 0.3 * strat_score
                + 0.2 * eff_score
                + 0.1 * reason_score
            )
        else:
            quality = (
                0.5 * (groups_solved / 4.0)
                + 0.3 * reason_score
                + 0.2 * min(attempts_used / max_attempts, 1.0)
            )

        return {
            "success": success,
            "success_rate": success_rate,
            "attempts_used": attempts_used,
            "mistakes": mistakes,
            "invalid_responses": invalid_responses,
            "groups_solved": groups_solved,
            "duration": duration,
            "strategy_score": strat_score,
            "reasoning_score": reason_score,
            "efficiency_score": eff_score,
            "overall_quality": quality,
        }

    except Exception:
        return {
            "success": False,
            "success_rate": 0.0,
            "attempts_used": 0,
            "mistakes": 0,
            "invalid_responses": 0,
            "groups_solved": 0,
            "duration": 0.0,
            "strategy_score": 0.0,
            "reasoning_score": 0.0,
            "efficiency_score": 0.0,
            "overall_quality": 0.0,
        }


def connections_success_metric(example: Any, pred: Any, trace: Any = None) -> float:
    """Binary success metric — 1.0 if puzzle solved, 0.0 otherwise."""
    if not hasattr(pred, "success"):
        return 0.0
    return 1.0 if pred.success else 0.0


def success_metric(example: Any, pred: Any, trace: Any = None) -> bool:
    """Boolean success metric for DSPy Evaluate."""
    if not hasattr(pred, "success"):
        return False
    return pred.success


def strategy_score(example: Any, pred: Any, trace: Any = None) -> float:
    """Score strategy quality based on attempts and mistakes.

    Perfect score (1.0) for solving in exactly 4 attempts with no mistakes.
    Partial credit for unsolved puzzles based on groups found.
    """
    try:
        success = getattr(pred, "success", False)
        attempts = getattr(pred, "attempts", 0)
        mistakes = getattr(pred, "mistakes", 0)
        groups_solved = getattr(pred, "groups_solved", 0)

        if success:
            return max(0.0, 1.0 - (attempts - 4) * 0.1 - mistakes * 0.2)
        else:
            return groups_solved / 4.0 * 0.5
    except Exception:
        return 0.0


def reasoning_score(example: Any, pred: Any, trace: Any = None) -> float:
    """Score reasoning quality based on error count (mistakes + invalid responses)."""
    try:
        mistakes = getattr(pred, "mistakes", 0)
        invalid_responses = getattr(pred, "invalid_responses", 0)
        total_errors = mistakes + invalid_responses
        return max(0.0, 1.0 - total_errors * 0.25)
    except Exception:
        return 0.0


def efficiency_score(example: Any, pred: Any, trace: Any = None) -> float:
    """Score efficiency — fewer attempts is better. Only scores successes."""
    try:
        attempts = getattr(pred, "attempts", 6)
        success = getattr(pred, "success", False)

        if not success:
            return 0.0

        max_attempts = 6
        if attempts <= 4:
            return 1.0
        else:
            return max(0.0, 1.0 - (attempts - 4) / (max_attempts - 4))
    except Exception:
        return 0.0


def overall_quality(example: Any, pred: Any, trace: Any = None) -> float:
    """Composite quality score combining success, strategy, efficiency, and reasoning."""
    try:
        success = getattr(pred, "success", False)
        groups_solved = getattr(pred, "groups_solved", 0)
        attempts = getattr(pred, "attempts", 0)

        success_rate = 1.0 if success else 0.0
        strat = strategy_score(example, pred, trace)
        eff = efficiency_score(example, pred, trace)
        reason = reasoning_score(example, pred, trace)

        if success:
            return 0.4 * success_rate + 0.3 * strat + 0.2 * eff + 0.1 * reason
        else:
            max_attempts = 6
            return (
                0.5 * (groups_solved / 4.0)
                + 0.3 * reason
                + 0.2 * min(attempts / max_attempts, 1.0)
            )
    except Exception:
        return 0.0


def partial_credit_score(example: Any, pred: Any, trace: Any = None) -> float:
    """Score based on groups solved (0.0 to 1.0), even if puzzle not completed."""
    try:
        groups_solved = getattr(pred, "groups_solved", 0)
        return groups_solved / 4.0
    except Exception:
        return 0.0


def detailed_puzzle_analysis(results: list) -> Dict[str, Any]:
    """Aggregate analysis across multiple puzzle results.

    Args:
        results: List of result dicts with 'success', 'attempts', 'mistakes' keys.

    Returns:
        Summary statistics including success rate, averages, and difficulty breakdown.
    """
    if not results:
        return {"error": "No results provided"}

    total_puzzles = len(results)
    successful_puzzles = sum(1 for r in results if r.get("success", False))

    avg_attempts = sum(r.get("attempts", 0) for r in results) / total_puzzles
    avg_mistakes = sum(r.get("mistakes", 0) for r in results) / total_puzzles

    return {
        "total_puzzles": total_puzzles,
        "success_rate": successful_puzzles / total_puzzles,
        "avg_attempts": avg_attempts,
        "avg_mistakes": avg_mistakes,
    }
