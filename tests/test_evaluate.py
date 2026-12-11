import numpy as np
import pytest

from fraud_analyst_copilot.evaluate import (
    calculate_metrics,
    select_threshold,
)


def test_review_capacity():
    scores = np.linspace(0, 1, 100)
    threshold = select_threshold(scores, capacity=0.1)

    assert (scores >= threshold).sum() == 10


def test_threshold_ties():
    scores = np.array([0.9, 0.8, 0.8, 0.1])
    threshold = select_threshold(scores, capacity=0.5)

    assert (scores >= threshold).sum() == 1


def test_evaluation_metrics():
    y = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.4, 0.1]

    metrics = calculate_metrics(y, scores, threshold=0.5)

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1