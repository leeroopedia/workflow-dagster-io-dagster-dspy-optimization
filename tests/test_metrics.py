"""Tests for evaluation metrics."""

from types import SimpleNamespace

from src.evaluation.metrics import (
    connections_success_metric,
    efficiency_score,
    overall_quality,
    partial_credit_score,
    reasoning_score,
    strategy_score,
)


def _make_pred(**kwargs):
    return SimpleNamespace(**kwargs)


def test_success_metric_true():
    pred = _make_pred(success=True)
    assert connections_success_metric(None, pred) == 1.0


def test_success_metric_false():
    pred = _make_pred(success=False)
    assert connections_success_metric(None, pred) == 0.0


def test_strategy_score_perfect():
    pred = _make_pred(success=True, attempts=4, mistakes=0, groups_solved=4)
    assert strategy_score(None, pred) == 1.0


def test_strategy_score_failure():
    pred = _make_pred(success=False, attempts=6, mistakes=4, groups_solved=2)
    score = strategy_score(None, pred)
    assert 0.0 < score < 0.5


def test_efficiency_score_perfect():
    pred = _make_pred(success=True, attempts=4)
    assert efficiency_score(None, pred) == 1.0


def test_efficiency_score_failure():
    pred = _make_pred(success=False, attempts=6)
    assert efficiency_score(None, pred) == 0.0


def test_reasoning_score_no_errors():
    pred = _make_pred(mistakes=0, invalid_responses=0)
    assert reasoning_score(None, pred) == 1.0


def test_overall_quality_success():
    pred = _make_pred(success=True, attempts=4, mistakes=0, invalid_responses=0, groups_solved=4)
    score = overall_quality(None, pred)
    assert score > 0.8


def test_partial_credit():
    pred = _make_pred(groups_solved=2)
    assert partial_credit_score(None, pred) == 0.5
