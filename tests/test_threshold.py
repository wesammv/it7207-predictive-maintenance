"""Tests for the written threshold rule."""
import pandas as pd
import pytest

from src.threshold import THRESHOLDS, choose, f2_score, sweep


def table(rows):
    columns = ["threshold", "tp", "fp", "fn", "precision", "recall", "f2"]
    return pd.DataFrame(rows, columns=columns)


def test_there_are_91_thresholds():
    assert len(THRESHOLDS) == 91
    assert THRESHOLDS[0] == 0.05 and THRESHOLDS[-1] == 0.95 and 0.5 in THRESHOLDS


def test_f2_by_hand():
    # 5*8 / (5*8 + 4*2 + 4) = 40 / 52
    assert f2_score(tp=8, fp=4, fn=2) == pytest.approx(40 / 52)
    assert f2_score(tp=0, fp=0, fn=5) == 0


def test_score_equal_to_threshold_is_a_failure():
    row = sweep([1, 0], [0.30, 0.10]).set_index("threshold").loc[0.30]
    assert row["tp"] == 1 and row["fp"] == 0


def test_nothing_predicted_gives_zero_precision():
    row = sweep([1, 0], [0.10, 0.10]).set_index("threshold").loc[0.95]
    assert row["precision"] == 0 and row["f2"] == 0


def test_highest_f2_wins_if_precision_is_high_enough():
    result = choose(table([
        (0.10, 9, 20, 1, 9 / 29, 0.9, 0.80),   # precision too low
        (0.30, 8, 4, 2, 8 / 12, 0.8, 0.77),
        (0.50, 6, 1, 4, 6 / 7, 0.6, 0.64),
    ]))
    assert result["threshold"] == 0.30
    assert result["precision_rule_met"] is True


def test_tie_keeps_050():
    result = choose(table([
        (0.40, 8, 4, 2, 0.7, 0.8, 0.77),
        (0.50, 8, 4, 2, 0.7, 0.8, 0.7700000000001),
        (0.60, 8, 4, 2, 0.7, 0.8, 0.77),
    ]))
    assert result["threshold"] == 0.50


def test_tie_order_recall_precision_distance_lower():
    assert choose(table([
        (0.20, 8, 4, 2, 0.6, 0.8, 0.7), (0.30, 9, 6, 1, 0.6, 0.9, 0.7),
    ]))["threshold"] == 0.30
    assert choose(table([
        (0.20, 8, 4, 2, 0.6, 0.8, 0.7), (0.30, 8, 3, 2, 0.7, 0.8, 0.7),
    ]))["threshold"] == 0.30
    assert choose(table([
        (0.20, 8, 4, 2, 0.6, 0.8, 0.7), (0.30, 8, 4, 2, 0.6, 0.8, 0.7),
    ]))["threshold"] == 0.30
    assert choose(table([
        (0.40, 8, 4, 2, 0.6, 0.8, 0.7), (0.60, 8, 4, 2, 0.6, 0.8, 0.7),
    ]))["threshold"] == 0.40


def test_no_candidate_uses_all_and_says_so():
    result = choose(table([
        (0.10, 2, 10, 1, 2 / 12, 0.67, 0.42), (0.20, 1, 10, 2, 1 / 11, 0.33, 0.21),
    ]))
    assert result["threshold"] == 0.10
    assert result["precision_rule_met"] is False


def test_zero_true_positives_is_never_a_normal_candidate():
    result = choose(table([
        (0.90, 0, 0, 3, 0.0, 0.0, 0.0), (0.40, 1, 1, 2, 0.5, 0.33, 0.36),
    ]))
    assert result["threshold"] == 0.40
