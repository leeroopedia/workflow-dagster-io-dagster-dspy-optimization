#!/usr/bin/env python3
"""Evaluate a DSPy Connections solver outside of Dagster.

Usage:
    python scripts/evaluate.py --data data/Connections_Data.csv
    python scripts/evaluate.py --data data/Connections_Data.csv --model-path models/connections_optimized_latest.pkl
    python scripts/evaluate.py --help

This script runs the solver on puzzle data and prints detailed metrics
without needing the full Dagster pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/Connections_Data.csv",
        help="Path to Connections puzzle CSV (default: data/Connections_Data.csv)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a saved DSPy model .pkl file (optional — uses fresh solver if omitted)",
    )
    parser.add_argument(
        "--num-puzzles",
        type=int,
        default=5,
        help="Number of evaluation puzzles to run (default: 5)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Gemini API key (or set GEMINI_API_KEY env var)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="gemini-2.0-flash-exp",
        help="Gemini model name (default: gemini-2.0-flash-exp)",
    )
    args = parser.parse_args()

    # Validate data path
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    # Import here to defer heavy imports until after arg parsing
    import os

    import dspy

    from src.data.puzzle import load_puzzles_from_csv, shuffle_and_split_puzzles
    from src.evaluation.metrics import evaluate_connections_performance
    from src.models.solver import ConnectionsSolver

    # Configure DSPy
    api_key = args.api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("No API key provided. Set GEMINI_API_KEY or use --api-key.")
        sys.exit(1)

    lm = dspy.LM(
        model=f"gemini/{args.model_name}",
        api_key=api_key,
        temperature=0.7,
        max_tokens=8192,
    )
    dspy.configure(lm=lm)
    logger.info("Configured DSPy with %s", args.model_name)

    # Load data
    puzzles = load_puzzles_from_csv(str(data_path))
    _, test_puzzles = shuffle_and_split_puzzles(puzzles, train_ratio=0.25)
    eval_puzzles = test_puzzles[: args.num_puzzles]
    logger.info("Loaded %d puzzles, evaluating on %d", len(puzzles), len(eval_puzzles))

    # Load or create model
    solver = ConnectionsSolver()
    if args.model_path:
        model_path = Path(args.model_path)
        if not model_path.exists():
            logger.error("Model file not found: %s", model_path)
            sys.exit(1)
        solver.load(model_path)
        logger.info("Loaded model from %s", model_path)
    else:
        logger.info("Using fresh (unoptimized) ConnectionsSolver")

    # Run evaluation
    results = []
    for i, puzzle in enumerate(eval_puzzles):
        logger.info("Solving puzzle %d/%d (ID: %d)...", i + 1, len(eval_puzzles), puzzle.id)
        pred = solver(puzzle=puzzle)
        perf = evaluate_connections_performance(puzzle, pred)
        results.append(perf)

        status = "SOLVED" if perf["success"] else "FAILED"
        logger.info(
            "  %s — groups: %d/4, attempts: %d, mistakes: %d, quality: %.2f",
            status,
            perf["groups_solved"],
            perf["attempts_used"],
            perf["mistakes"],
            perf["overall_quality"],
        )

    # Summary
    total = len(results)
    solved = sum(1 for r in results if r["success"])
    avg_quality = sum(r["overall_quality"] for r in results) / total if total else 0

    print("\n" + "=" * 60)
    print(f"Evaluation Summary ({total} puzzles)")
    print("=" * 60)
    print(f"  Success rate:    {solved}/{total} ({solved/total*100:.1f}%)")
    print(f"  Avg quality:     {avg_quality:.3f}")
    print(f"  Avg attempts:    {sum(r['attempts_used'] for r in results)/total:.1f}")
    print(f"  Avg mistakes:    {sum(r['mistakes'] for r in results)/total:.1f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
