"""Threshold sweep maths: keep the honesty gate explainable and testable."""

from __future__ import annotations

import pytest
from scripts.calibrate_reranker import Decision, Sample, auc, recommend, sweep


def test_auc_of_perfect_separation_is_one() -> None:
    assert auc([0.9, 0.8], [0.1, 0.2]) == pytest.approx(1.0)


def test_auc_of_reversed_order_is_zero() -> None:
    assert auc([0.1, 0.2], [0.9, 0.8]) == pytest.approx(0.0)


def test_auc_counts_ties_as_half() -> None:
    assert auc([0.5], [0.5]) == pytest.approx(0.5)


def test_auc_needs_both_classes() -> None:
    assert auc([], [0.5]) != auc([], [0.5])  # NaN is never equal to itself


def sample(answerable: bool) -> Sample:
    return Sample(query="q", documents=["d"], answerable=answerable, positive="d")


def test_sweep_reports_recall_and_refusals() -> None:
    samples = [sample(True), sample(True), sample(False), sample(False)]
    decisions = sweep(samples, [0.9, 0.3, 0.1, 0.2])
    by_threshold = {item.threshold: item for item in decisions}

    assert by_threshold[0.35].recall == pytest.approx(0.5)
    assert by_threshold[0.35].refusal == pytest.approx(1.0)
    assert by_threshold[0.95].recall == pytest.approx(0.0)
    assert by_threshold[0.05].recall == pytest.approx(1.0)
    assert by_threshold[0.05].refusal == pytest.approx(0.0)


def test_recommendation_sits_in_the_middle_of_the_empty_band() -> None:
    decisions = [
        Decision(threshold=0.02, recall=1.0, refusal=1.0, balanced=1.0, f1=1.0),
        Decision(threshold=0.05, recall=1.0, refusal=1.0, balanced=1.0, f1=1.0),
        Decision(threshold=0.09, recall=1.0, refusal=1.0, balanced=1.0, f1=1.0),
        Decision(threshold=0.20, recall=0.5, refusal=1.0, balanced=0.75, f1=0.7),
    ]
    # Observed scores: irrelevant up to 0.01, relevant from 0.10.
    best = recommend(decisions, observed=[0.01, 0.10, 0.99])

    # 0.05 is the farthest point from both edges of the empty band.
    assert best.threshold == pytest.approx(0.05)


def test_recommendation_prefers_recall_when_nothing_is_safe() -> None:
    decisions = [
        Decision(threshold=0.30, recall=0.0, refusal=1.0, balanced=0.5, f1=0.0),
        Decision(threshold=0.90, recall=0.0, refusal=0.0, balanced=0.0, f1=0.0),
    ]
    best = recommend(decisions, observed=[0.5])

    assert best.threshold == pytest.approx(0.30)
