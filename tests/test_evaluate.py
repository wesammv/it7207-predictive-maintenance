"""Tests for the metric calculations, checked by hand."""
import pandas as pd
import pytest

from src.evaluate import (join_labels, majority_class, metrics, percentile,
                          pick_valid_cases, wrong_answers)


def test_metrics_by_hand():
    #        TP TP FN FP TN TN TN TN
    labels = [1, 1, 1, 0, 0, 0, 0, 0]
    predicted = [1, 1, 0, 1, 0, 0, 0, 0]
    m = metrics(labels, predicted)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["tp"] + m["fn"] + m["fp"] + m["tn"] == m["records"] == 8
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["f2"] == pytest.approx(10 / 15)
    assert m["precision_defined"] is True


def test_metrics_agree_with_scikit_learn():
    from sklearn.metrics import f1_score, precision_score, recall_score
    labels = [1, 0, 0, 1, 1, 0, 1, 0, 0, 0]
    predicted = [1, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    m = metrics(labels, predicted)
    assert m["precision"] == pytest.approx(precision_score(labels, predicted))
    assert m["recall"] == pytest.approx(recall_score(labels, predicted))
    assert m["f1"] == pytest.approx(f1_score(labels, predicted))


def test_no_failure_baseline():
    m = metrics([1, 0, 0, 0], [0, 0, 0, 0])
    assert m["accuracy"] == 0.75 and m["recall"] == 0
    assert m["precision"] == 0 and m["precision_defined"] is False


def test_majority_class_comes_from_training_labels():
    assert majority_class([0, 0, 1]) == 0
    assert majority_class([1, 1, 0]) == 1


def test_labels_are_joined_by_record_id():
    predictions = pd.DataFrame({"record_id": [3, 1, 2], "predicted_class": [1, 0, 0]})
    labels = pd.DataFrame({"record_id": [1, 2, 3], "failure": [0, 0, 1]})
    assert join_labels(predictions, labels)["failure"].tolist() == [1, 0, 0]


def test_missing_or_double_predictions_are_refused():
    labels = pd.DataFrame({"record_id": [1, 2], "failure": [0, 1]})
    with pytest.raises(ValueError):
        join_labels(pd.DataFrame({"record_id": [1]}), labels)
    with pytest.raises(ValueError):
        join_labels(pd.DataFrame({"record_id": [1, 1]}), labels)


def cases(types):
    return pd.DataFrame({
        "record_id": range(1, len(types) + 1),
        "type": types,
        "failure": [1, 1, 1, 1] + [0] * (len(types) - 4),
    })


def test_case_rule_takes_first_four_of_each_class():
    chosen = pick_valid_cases(cases(list("LMHLLMHLLL")))
    assert chosen["record_id"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]


def test_case_rule_replaces_last_case_for_a_missing_type():
    chosen = pick_valid_cases(cases(list("LMLLLMLLLH")))
    assert chosen["record_id"].tolist() == [1, 2, 3, 4, 5, 6, 7, 10]
    assert set(chosen["type"]) == {"L", "M", "H"}


def test_case_rule_replaces_two_for_two_missing_types():
    chosen = pick_valid_cases(cases(list("LLLLLLLLMH")))
    assert set(chosen["type"]) == {"L", "M", "H"}
    assert len(chosen) == 8 and chosen["failure"].sum() == 4


def test_percentile_by_hand():
    assert percentile([10, 20, 30, 40, 50], 50) == 30
    assert percentile([0, 100], 95) == pytest.approx(95)


def test_wrong_answers_lists_only_the_mistakes():
    raw = pd.DataFrame({
        "Type": ["L", "M", "H", "L"], "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0, "Tool wear [min]": [10, 20, 30, 40],
        "TWF": [0, 1, 0, 0], "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0})
    joined = pd.DataFrame({"record_id": [1, 2, 3, 4], "score": [0.9, 0.01, 0.2, 0.02],
                           "predicted_class": [1, 0, 1, 0], "failure": [1, 1, 0, 0]})
    table = wrong_answers(joined, raw)
    assert table["record_id"].tolist() == [2, 3]
    assert table["error"].tolist() == ["missed failure", "false alarm"]
    assert table["Tool wear [min]"].tolist() == [20, 30]
    assert table["TWF"].tolist() == [1, 0]
