#!/usr/bin/env python3
"""Run MIPROv2 optimization on a ConnectionsSolver outside of Dagster.

Usage:
    python scripts/optimize.py --data data/Connections_Data.csv
    python scripts/optimize.py --data data/Connections_Data.csv --auto-mode medium
    python scripts/optimize.py --help

Saves the optimized model to the models/ directory.
"""

import argparse
import logging
import os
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
        help="Path to Connections puzzle CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save the optimized model (default: models/)",
    )
    parser.add_argument(
        "--auto-mode",
        type=str,
        choices=["light", "medium", "heavy"],
        default="light",
        help="MIPROv2 optimization intensity (default: light)",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="Number of parallel threads (default: 4)",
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

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    api_key = args.api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.error("No API key provided. Set GEMINI_API_KEY or use --api-key.")
        sys.exit(1)

    import dspy

    from src.data.puzzle import load_puzzles_from_csv, shuffle_and_split_puzzles
    from src.models.solver import ConnectionsSolver
    from src.optimization.optimizer import run_optimization

    # Configure DSPy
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
    train_puzzles, _ = shuffle_and_split_puzzles(puzzles, train_ratio=0.25)
    logger.info("Loaded %d puzzles, %d for training", len(puzzles), len(train_puzzles))

    # Create baseline
    baseline = ConnectionsSolver()
    logger.info("Created baseline ConnectionsSolver")

    # Run optimization
    logger.info("Starting MIPROv2 optimization (auto=%s)...", args.auto_mode)
    result = run_optimization(
        baseline_model=baseline,
        train_puzzles=train_puzzles,
        model_name=args.model_name,
        api_key=api_key,
        auto_mode=args.auto_mode,
        num_threads=args.num_threads,
    )

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "connections_optimized_latest.pkl"
    result["optimized_model"].save(output_path, save_program=False)

    logger.info("Optimized model saved to %s", output_path)
    print(f"\nOptimization complete. Model saved to: {output_path}")
    print(f"  Method: {result['optimization_method']}")
    print(f"  Auto mode: {result['auto_mode']}")
    print(f"  Train examples: {result['train_examples']}")
    print(f"  Val examples: {result['val_examples']}")


if __name__ == "__main__":
    main()
