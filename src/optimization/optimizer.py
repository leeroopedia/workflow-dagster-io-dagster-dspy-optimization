"""MIPROv2 automatic optimization for DSPy Connections solver.

MIPROv2 jointly optimizes both the instructions and few-shot examples used in
the Chain-of-Thought prompt. It tests multiple instruction variants, selects
the best-performing examples from training data, and compiles an optimized model.

Usage:
    from src.optimization.optimizer import run_optimization

    result = run_optimization(
        baseline_model=solver,
        train_puzzles=train_puzzles,
        model_name="gemini-2.0-flash-exp",
        api_key="...",
    )
"""

import logging
from typing import Any, Dict, List, Optional

import dspy
from dspy.teleprompt import MIPROv2

from src.data.puzzle import Puzzle
from src.evaluation.metrics import success_metric
from src.models.solver import ConnectionsSolver, create_dataset

logger = logging.getLogger(__name__)


def run_optimization(
    baseline_model: ConnectionsSolver,
    train_puzzles: List[Puzzle],
    model_name: str = "gemini-2.0-flash-exp",
    api_key: str = "",
    auto_mode: str = "light",
    num_threads: int = 4,
    train_val_split: float = 0.6,
    max_train_puzzles: int = 20,
) -> Dict[str, Any]:
    """Run MIPROv2 optimization on a baseline ConnectionsSolver.

    Args:
        baseline_model: The unoptimized solver to improve.
        train_puzzles: Puzzles available for optimization training.
        model_name: LLM model identifier (e.g. "gemini-2.0-flash-exp").
        api_key: API key for the LLM provider.
        auto_mode: MIPROv2 intensity — "light", "medium", or "heavy".
        num_threads: Parallel threads for optimization.
        train_val_split: Fraction of training data used for train vs. validation.
        max_train_puzzles: Cap on puzzles used for optimization (for speed).

    Returns:
        Dictionary with 'optimized_model', 'optimization_method', and metadata.
    """
    opt_puzzles = train_puzzles[:min(max_train_puzzles, len(train_puzzles))]
    train_dataset = create_dataset(opt_puzzles)

    train_size = int(train_val_split * len(train_dataset))
    trainset = train_dataset[:train_size]
    valset = train_dataset[train_size:]

    logger.info(
        "Starting MIPROv2 optimization with %d train, %d val examples",
        len(trainset),
        len(valset),
    )

    lm_params = {
        "api_key": api_key,
        "temperature": 0.7,
        "max_tokens": 8192,
    }

    def optimization_metric(example: Any, pred: Any, trace: Any = None) -> bool:
        try:
            return success_metric(example, pred, trace)
        except Exception as e:
            logger.warning("Metric calculation failed: %s", e)
            return False

    optimizer = MIPROv2(
        auto=auto_mode,
        metric=optimization_metric,
        teacher_settings=dict(lm=dspy.LM(f"gemini/{model_name}", **lm_params)),
        prompt_model=dspy.LM(f"gemini/{model_name}", **lm_params),
        num_threads=num_threads,
    )

    optimized_model = optimizer.compile(
        baseline_model,
        trainset=trainset,
        valset=valset,
    )

    logger.info("MIPROv2 optimization complete")

    return {
        "optimized_model": optimized_model,
        "optimization_method": "MIPROv2",
        "auto_mode": auto_mode,
        "train_examples": len(trainset),
        "val_examples": len(valset),
    }
