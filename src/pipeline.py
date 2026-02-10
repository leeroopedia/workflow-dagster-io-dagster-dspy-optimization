"""Dagster asset definitions for the DSPy optimization pipeline.

Defines four main assets forming the optimization DAG:
    connections_puzzle_data → baseline_model → optimized_model → model_evaluation

Each asset is a Dagster-managed step with metadata tracking and resource injection.
"""

import os
from pathlib import Path
from typing import Any, Dict

import dagster as dg
import dspy

from src.data.puzzle import load_puzzles_from_csv, shuffle_and_split_puzzles
from src.evaluation.metrics import success_metric
from src.models.solver import ConnectionsSolver, create_dataset
from src.optimization.optimizer import run_optimization
from src.resources.dspy_resource import DSPyResource


# ---------------------------------------------------------------------------
# Configuration defaults (overridable via config/default.yaml or env vars)
# ---------------------------------------------------------------------------
CONNECTIONS_DATA_PATH = os.getenv("CONNECTIONS_DATA_PATH", "data/Connections_Data.csv")
TRAIN_TEST_SPLIT = float(os.getenv("TRAIN_TEST_SPLIT", "0.25"))
EVAL_SUBSET_SIZE = int(os.getenv("EVAL_SUBSET_SIZE", "10"))
PERFORMANCE_THRESHOLD = float(os.getenv("DSPY_PERFORMANCE_THRESHOLD", "0.3"))
NUM_THREADS = int(os.getenv("NUM_THREADS", "4"))
OPTIMIZATION_ENABLED = os.getenv("ENABLE_OPTIMIZATION", "true").lower() == "true"


def _resolve_data_path() -> Path:
    data_path = Path(CONNECTIONS_DATA_PATH)
    if not data_path.is_absolute():
        data_path = Path.cwd() / data_path
    return data_path


def _get_main_model() -> dspy.LM:
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
    api_key = os.getenv("GEMINI_API_KEY", "")
    return dspy.LM(
        model=f"gemini/{model_name}",
        api_key=api_key,
        temperature=0.7,
        max_tokens=8192,
    )


# ---------------------------------------------------------------------------
# Step 1: Data Ingestion and Validation
# ---------------------------------------------------------------------------
@dg.asset(
    name="connections_puzzle_data",
    compute_kind="python",
    group_name="data",
    description="Loads and splits Connections puzzle data for training and evaluation.",
)
def connections_puzzle_data(context: dg.AssetExecutionContext) -> Dict[str, Any]:
    """Load puzzle CSV data and split into training/evaluation sets."""
    data_path = _resolve_data_path()
    context.log.info(f"Loading Connections data from: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Connections data not found at: {data_path}")

    puzzles = load_puzzles_from_csv(str(data_path))
    context.log.info(f"Loaded {len(puzzles)} puzzles")

    train_puzzles, test_puzzles = shuffle_and_split_puzzles(puzzles, TRAIN_TEST_SPLIT)
    eval_puzzles = test_puzzles[:EVAL_SUBSET_SIZE] if EVAL_SUBSET_SIZE else test_puzzles

    context.log.info(
        f"Split: {len(train_puzzles)} training, {len(eval_puzzles)} evaluation"
    )
    context.add_output_metadata(
        {
            "total_puzzles": len(puzzles),
            "train_puzzles": len(train_puzzles),
            "eval_puzzles": len(eval_puzzles),
            "train_test_split": TRAIN_TEST_SPLIT,
        }
    )

    return {
        "train_puzzles": train_puzzles,
        "eval_puzzles": eval_puzzles,
        "total_puzzles": len(puzzles),
    }


# ---------------------------------------------------------------------------
# Step 2: Baseline Model Creation
# ---------------------------------------------------------------------------
@dg.asset(
    name="baseline_model",
    compute_kind="dspy",
    group_name="models",
    description="Creates and saves the baseline (unoptimized) ConnectionsSolver.",
    deps=["connections_puzzle_data"],
)
def baseline_model(
    context: dg.AssetExecutionContext,
    dspy_resource: DSPyResource,
) -> Dict[str, Any]:
    """Create and persist the baseline DSPy Connections solver."""
    dspy_resource.configure_dspy()
    model = ConnectionsSolver()
    model_path = dspy_resource.save_model(model, "connections_baseline", "latest")

    context.log.info("Created baseline Connections solver")
    context.add_output_metadata(
        {
            "model_name": "connections_baseline",
            "model_path": str(model_path),
            "model_type": "ConnectionsSolver",
        }
    )

    return {
        "model_name": "connections_baseline",
        "model_path": str(model_path),
        "version": "latest",
    }


# ---------------------------------------------------------------------------
# Step 3: Baseline Evaluation + Optimization
# ---------------------------------------------------------------------------
@dg.asset(
    name="baseline_performance",
    compute_kind="dspy",
    group_name="evaluation",
    description="Evaluates the baseline model and determines if optimization is needed.",
    deps=["baseline_model", "connections_puzzle_data"],
)
def baseline_performance(
    context: dg.AssetExecutionContext,
    dspy_resource: DSPyResource,
) -> Dict[str, Any]:
    """Run the baseline solver on evaluation puzzles and report performance."""
    dspy_resource.configure_dspy()

    model = ConnectionsSolver()
    dspy_resource.load_model(model, "connections_baseline", "latest")

    data_path = _resolve_data_path()
    puzzles = load_puzzles_from_csv(str(data_path))
    _, test_puzzles = shuffle_and_split_puzzles(puzzles, TRAIN_TEST_SPLIT)
    eval_puzzles = test_puzzles[:EVAL_SUBSET_SIZE]

    context.log.info(f"Evaluating baseline model on {len(eval_puzzles)} puzzles")

    dataset = create_dataset(eval_puzzles)
    main_lm = _get_main_model()

    with dspy.context(lm=main_lm):
        evaluate = dspy.Evaluate(
            devset=dataset,
            metric=success_metric,
            display_progress=True,
            num_threads=NUM_THREADS,
        )
        result = evaluate(model)

    score = result.score if hasattr(result, "score") else result
    success_rate = float(score) if score is not None else 0.0

    performance = {
        "success_rate": success_rate,
        "num_evaluated": len(eval_puzzles),
        "needs_optimization": success_rate < PERFORMANCE_THRESHOLD,
        "score": success_rate,
    }

    context.log.info(
        f"Baseline: success_rate={success_rate:.3f}, "
        f"needs_optimization={performance['needs_optimization']}"
    )
    context.add_output_metadata(
        {**performance, "performance_threshold": PERFORMANCE_THRESHOLD}
    )

    return performance


@dg.asset(
    name="optimized_model",
    compute_kind="dspy",
    group_name="models",
    description="MIPROv2-optimized ConnectionsSolver with improved prompts and examples.",
    deps=["baseline_performance"],
)
def optimized_model(
    context: dg.AssetExecutionContext,
    dspy_resource: DSPyResource,
) -> Dict[str, Any]:
    """Run MIPROv2 optimization on the baseline model."""
    dspy_resource.configure_dspy()

    baseline = ConnectionsSolver()
    dspy_resource.load_model(baseline, "connections_baseline", "latest")

    data_path = _resolve_data_path()
    puzzles = load_puzzles_from_csv(str(data_path))
    train_puzzles, _ = shuffle_and_split_puzzles(puzzles, TRAIN_TEST_SPLIT)

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
    api_key = os.getenv("GEMINI_API_KEY", "")

    opt_result = run_optimization(
        baseline_model=baseline,
        train_puzzles=train_puzzles,
        model_name=model_name,
        api_key=api_key,
    )

    opt_model = opt_result["optimized_model"]
    model_path = dspy_resource.save_model(opt_model, "connections_optimized", "latest")

    context.log.info(f"Optimization complete. Model saved to: {model_path}")
    context.add_output_metadata(
        {
            "model_name": "connections_optimized",
            "model_path": str(model_path),
            "optimization_method": "MIPROv2",
        }
    )

    return {
        "model_name": "connections_optimized",
        "model_path": str(model_path),
        "version": "latest",
        "optimized": True,
    }


# ---------------------------------------------------------------------------
# Step 4: Optimized Model Evaluation and Monitoring
# ---------------------------------------------------------------------------
@dg.asset(
    name="optimized_performance",
    compute_kind="dspy",
    group_name="evaluation",
    description="Evaluates the optimized model with alert thresholds and deployment criteria.",
    deps=["optimized_model", "connections_puzzle_data"],
)
def optimized_performance(
    context: dg.AssetExecutionContext,
    dspy_resource: DSPyResource,
) -> Dict[str, Any]:
    """Evaluate the optimized solver and check deployment criteria."""
    dspy_resource.configure_dspy()

    model = ConnectionsSolver()
    dspy_resource.load_model(model, "connections_optimized", "latest")

    data_path = _resolve_data_path()
    puzzles = load_puzzles_from_csv(str(data_path))
    _, test_puzzles = shuffle_and_split_puzzles(puzzles, TRAIN_TEST_SPLIT)
    eval_puzzles = test_puzzles[:EVAL_SUBSET_SIZE]

    context.log.info(f"Evaluating optimized model on {len(eval_puzzles)} puzzles")

    dataset = create_dataset(eval_puzzles)
    main_lm = _get_main_model()

    with dspy.context(lm=main_lm):
        evaluate = dspy.Evaluate(
            devset=dataset,
            metric=success_metric,
            display_progress=True,
            num_threads=NUM_THREADS,
        )
        result = evaluate(model)

    score = result.score if hasattr(result, "score") else result
    success_rate = float(score) if score is not None else 0.0

    alert_threshold = float(os.getenv("ACCURACY_ALERT_THRESHOLD", "0.65"))
    below_alert = success_rate < alert_threshold

    performance = {
        "success_rate": success_rate,
        "num_evaluated": len(eval_puzzles),
        "model_type": "optimized",
        "below_alert_threshold": below_alert,
        "score": success_rate,
    }

    if below_alert:
        context.log.warning(
            f"Optimized model accuracy ({success_rate:.3f}) is below "
            f"alert threshold ({alert_threshold})"
        )

    context.log.info(f"Optimized: success_rate={success_rate:.3f}")
    context.add_output_metadata(
        {
            **performance,
            "alert_threshold": alert_threshold,
            "model_name": "connections_optimized",
        }
    )

    return performance


# ---------------------------------------------------------------------------
# Dagster Definitions
# ---------------------------------------------------------------------------
dspy_resource = DSPyResource(
    models_directory=os.getenv("MODELS_DIR", "./models"),
    gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
    model_name=os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp"),
)

all_assets = [
    connections_puzzle_data,
    baseline_model,
    baseline_performance,
    optimized_model,
    optimized_performance,
]

defs = dg.Definitions(
    assets=all_assets,
    resources={"dspy_resource": dspy_resource},
)
