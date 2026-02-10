# DSPy Optimization Pipeline

> Automated prompt optimization for LLM reasoning systems, orchestrated by Dagster and powered by DSPy's MIPROv2 optimizer.

## Overview

### What is this?

A production-ready pipeline that takes an LLM-based puzzle solver (for NYT Connections), automatically optimizes its prompts and few-shot examples using data-driven techniques, and evaluates the results with quality gates and monitoring. Instead of manual prompt engineering, DSPy's MIPROv2 optimizer systematically finds better instructions and demonstrations.

### Why use this?

Manual prompt engineering is brittle and time-consuming. When you have training data and a measurable success metric, automated optimization can discover prompt strategies that outperform hand-tuned approaches. This pipeline handles the full lifecycle — from data loading through optimization to deployment-readiness checks — so you can focus on defining the task, not tweaking prompts.

### When to use this?

This workflow fits when you:

- Have an LLM reasoning task with measurable success criteria
- Have training/evaluation data (even a small dataset)
- Want reproducible, versioned prompt optimization
- Need quality gates before deploying model changes

**Example use cases:**

- Optimizing prompts for classification or categorization tasks
- Improving LLM performance on structured reasoning (puzzles, math, logic)
- Building evaluation harnesses for prompt engineering experiments
- Setting up CI/CD-style pipelines for LLM prompt deployment

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Google Gemini API key (or other LLM provider supported by DSPy)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-dagster-io-dagster-dspy-optimization.git
cd workflow-dagster-io-dagster-dspy-optimization
pip install -r requirements.txt
```

### Configuration

Copy the environment template and fill in your API key:

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your-key-here
```

### Basic Usage

**Option A: Run via Dagster UI** (recommended for exploring the full pipeline)

```bash
python scripts/run_pipeline.py
# Open http://localhost:3000 and materialize assets
```

**Option B: Run evaluation standalone**

```bash
python scripts/evaluate.py --data data/Connections_Data.csv --num-puzzles 5
```

**Option C: Run optimization standalone**

```bash
python scripts/optimize.py --data data/Connections_Data.csv --auto-mode light
```

---

## Project Structure

```
workflow-dagster-io-dagster-dspy-optimization/
├── README.md
├── requirements.txt
├── .env.example              # Environment variable template
├── .gitignore
├── config/
│   └── default.yaml          # Pipeline configuration defaults
├── src/
│   ├── __init__.py
│   ├── pipeline.py           # Dagster asset definitions (main DAG)
│   ├── data/
│   │   ├── __init__.py
│   │   └── puzzle.py         # Domain models, CSV loading, game logic
│   ├── models/
│   │   ├── __init__.py
│   │   └── solver.py         # DSPy Chain-of-Thought ConnectionsSolver
│   ├── optimization/
│   │   ├── __init__.py
│   │   └── optimizer.py      # MIPROv2 optimization logic
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py        # Custom evaluation metrics suite
│   └── resources/
│       ├── __init__.py
│       └── dspy_resource.py  # Dagster ConfigurableResource for DSPy
├── scripts/
│   ├── run_pipeline.py       # Launch Dagster webserver
│   ├── evaluate.py           # Standalone evaluation script
│   └── optimize.py           # Standalone optimization script
├── tests/
│   ├── __init__.py
│   ├── test_puzzle.py        # Puzzle data and game logic tests
│   └── test_metrics.py       # Evaluation metrics tests
└── data/
    └── Connections_Data_sample.csv  # Sample puzzle data
```

**Why this structure?** The pipeline is organized by responsibility:

- **`src/data/`** — Domain models and data loading, independent of the orchestrator
- **`src/models/`** — The DSPy solver module, testable in isolation
- **`src/optimization/`** — MIPROv2 optimization logic, separable from Dagster
- **`src/evaluation/`** — Metric functions following the DSPy metric interface
- **`src/resources/`** — Dagster-specific resource wrappers for DSPy configuration
- **`src/pipeline.py`** — Dagster asset graph tying everything together
- **`scripts/`** — Entry points for running the pipeline, optimization, or evaluation standalone

This separation means you can use the solver, metrics, or optimizer without Dagster, or swap in a different orchestrator.

---

## Configuration

All settings can be overridden via environment variables or a `.env` file.

### Key Parameters

| Parameter | Env Variable | Default | Description |
|-----------|-------------|---------|-------------|
| LLM Model | `GEMINI_MODEL` | `gemini-2.0-flash-exp` | LLM backend for the solver |
| API Key | `GEMINI_API_KEY` | — | Required. Gemini API key |
| Train/test split | `TRAIN_TEST_SPLIT` | `0.25` | Fraction of data for training |
| Eval subset size | `EVAL_SUBSET_SIZE` | `10` | Number of puzzles for evaluation |
| Performance threshold | `DSPY_PERFORMANCE_THRESHOLD` | `0.3` | Minimum baseline accuracy to trigger optimization |
| Alert threshold | `ACCURACY_ALERT_THRESHOLD` | `0.65` | Accuracy below this triggers a warning |
| Optimization enabled | `ENABLE_OPTIMIZATION` | `true` | Toggle optimization step |
| Optimization intensity | `DSPY_AUTO_MODE` | `light` | MIPROv2 mode: light, medium, heavy |

See `config/default.yaml` for the full configuration reference.

---

## Detailed Usage

### Pipeline Steps

The Dagster pipeline defines 5 assets in a linear DAG:

```
connections_puzzle_data → baseline_model → baseline_performance → optimized_model → optimized_performance
```

**Step 1: Data Ingestion** (`connections_puzzle_data`)
Loads puzzle data from CSV, validates structure (16 words, 4 groups of 4), and splits into training/evaluation sets using a configurable ratio.

**Step 2: Baseline Model** (`baseline_model`)
Creates an unoptimized `ConnectionsSolver` using DSPy's `ChainOfThought` module and persists it via the `DSPyResource`.

**Step 3: Baseline Evaluation** (`baseline_performance`)
Runs the baseline solver on evaluation puzzles using `dspy.Evaluate`. Reports success rate and determines whether optimization is needed based on the performance threshold.

**Step 4: Optimization** (`optimized_model`)
Applies MIPROv2 to jointly optimize instructions and few-shot examples. Splits training data 60/40 into train/validation for the optimizer.

**Step 5: Optimized Evaluation** (`optimized_performance`)
Evaluates the optimized model, checks against alert thresholds, and reports deployment-readiness metrics.

### Standalone Scripts

Each script supports `--help` for full options:

```bash
# Evaluate a model (fresh or from checkpoint)
python scripts/evaluate.py --data data/Connections_Data.csv --num-puzzles 10

# Evaluate a saved optimized model
python scripts/evaluate.py --data data/Connections_Data.csv --model-path models/connections_optimized_latest.pkl

# Run optimization with medium intensity
python scripts/optimize.py --data data/Connections_Data.csv --auto-mode medium --num-threads 8
```

### Evaluation Metrics

The pipeline provides multiple evaluation metrics:

| Metric | Description | Range |
|--------|-------------|-------|
| `success_metric` | Binary: puzzle solved or not | 0 or 1 |
| `strategy_score` | Quality of solving approach (attempts, mistakes) | 0.0–1.0 |
| `efficiency_score` | Fewer attempts = higher score | 0.0–1.0 |
| `reasoning_score` | Lower error count = higher score | 0.0–1.0 |
| `overall_quality` | Weighted composite of all metrics | 0.0–1.0 |
| `partial_credit_score` | Groups solved / 4, even if incomplete | 0.0–1.0 |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Adding New Metrics

Add metric functions to `src/evaluation/metrics.py` following the DSPy signature:

```python
def my_metric(example, pred, trace=None) -> float:
    # Return a score between 0.0 and 1.0
    ...
```

### Using a Different LLM Provider

DSPy supports multiple backends. Change the model string in your `.env`:

```bash
# OpenAI example
GEMINI_MODEL=gpt-4o-mini
```

Update the `dspy.LM(...)` calls in `src/resources/dspy_resource.py` to match your provider's format.

---

## References

- [Dagster Documentation](https://docs.dagster.io)
- [DSPy Framework](https://github.com/stanfordnlp/dspy)
- [DSPy Pipeline Example (Dagster)](https://docs.dagster.io/examples/full-pipelines/dspy)
- [MIPROv2 Paper](https://arxiv.org/abs/2406.11695)
- [NYT Connections Game](https://www.nytimes.com/games/connections)

---

## License

MIT
