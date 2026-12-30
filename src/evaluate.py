"""Metrics for failure class 1, and the final evaluation of the saved endpoint predictions.

Run after the AWS session:
    python -m src.evaluate --data data --results results --docs docs --model model
"""
import argparse
from pathlib import Path

import pandas as pd

from src import prep
from src.threshold import ORIGINAL, f2_score

FEATURE_COLUMNS = prep.INPUT_FIELDS
RAW_READINGS = ["Type", "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


def metrics(labels, predicted):
    """Confusion matrix cells and scores for class 1."""
    labels, predicted = list(labels), list(predicted)
    if len(labels) != len(predicted):
        raise ValueError("labels and predictions must have the same length")
    pairs = list(zip(labels, predicted))
    tp = sum(1 for y, p in pairs if y == 1 and p == 1)
    fp = sum(1 for y, p in pairs if y == 0 and p == 1)
    fn = sum(1 for y, p in pairs if y == 1 and p == 0)
    tn = sum(1 for y, p in pairs if y == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "records": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(pairs),
        "precision": precision, "recall": recall, "f1": f1,
        "f2": f2_score(tp, fp, fn),
        "precision_defined": tp + fp > 0,
    }


def majority_class(training_labels):
    """The most common class in the training data."""
    labels = list(training_labels)
    return int(sum(labels) * 2 > len(labels))


def join_labels(predictions, labels):
    """Match labels to predictions by record_id. Every record must appear once."""
    if predictions["record_id"].duplicated().any():
        raise ValueError("A record_id appears more than once in the predictions")
    if set(predictions["record_id"]) != set(labels["record_id"]):
        raise ValueError("The predictions and the labels do not hold the same records")
    return predictions.merge(labels, on="record_id", validate="one_to_one")


def pick_valid_cases(test):
    """First 4 failures and first 4 non-failures by record_id, covering all Types."""
    ordered = test.sort_values("record_id")
    failures = ordered[ordered["failure"] == 1].head(4)
    normal = ordered[ordered["failure"] == 0]
    chosen = list(normal.head(4)["record_id"])
    present = set(failures["type"]) | set(normal.head(4)["type"])
    missing = [t for t in prep.TYPE_ORDER if t not in present]
    for offset, kind in enumerate(missing):
        position = len(chosen) - len(missing) + offset
        chosen[position] = normal[normal["type"] == kind]["record_id"].iloc[0]
    rows = normal.set_index("record_id").loc[chosen].reset_index()
    return pd.concat([failures, rows[failures.columns]], ignore_index=True)


def percentile(values, q):
    """Percentile with straight-line interpolation."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def missed_by_mode(joined, raw):
    """After scoring only: which failure modes the missed failures belong to."""
    modes = raw[prep.FAILURE_MODES].copy()
    modes.insert(0, "record_id", range(1, len(raw) + 1))
    failures = joined[joined["failure"] == 1].merge(modes, on="record_id")
    rows = []
    for mode in prep.FAILURE_MODES:
        part = failures[failures[mode] == 1]
        rows.append({"failure_mode": mode, "failures": len(part),
                     "caught": int((part["predicted_class"] == 1).sum()),
                     "missed": int((part["predicted_class"] == 0).sum())})
    none = failures[failures[prep.FAILURE_MODES].sum(axis=1) == 0]
    rows.append({"failure_mode": "no mode recorded", "failures": len(none),
                 "caught": int((none["predicted_class"] == 1).sum()),
                 "missed": int((none["predicted_class"] == 0).sum())})
    return pd.DataFrame(rows)


def wrong_answers(joined, raw):
    """After scoring only: the readings behind every missed failure and false alarm."""
    wrong = joined[joined["failure"] != joined["predicted_class"]]
    readings = raw.copy()
    readings.insert(0, "record_id", range(1, len(raw) + 1))
    table = wrong[["record_id", "score", "failure"]].merge(
        readings[["record_id", *RAW_READINGS, *prep.FAILURE_MODES]], on="record_id")
    table.insert(1, "error", table.pop("failure").map({1: "missed failure", 0: "false alarm"}))
    return table.sort_values(["error", "record_id"], ascending=[False, True])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the saved endpoint predictions.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--model", default="model")
    args = parser.parse_args(argv)
    data, results = Path(args.data), Path(args.results)

    frozen_path = Path(args.model) / "FROZEN.json"
    frozen = prep.require_frozen(frozen_path)
    predictions = pd.read_csv(results / "test_predictions.csv")
    labels = prep.open_test_file(data / "test_labels.csv", frozen_path)
    joined = join_labels(predictions, labels)
    train = pd.read_csv(data / "train_clean.csv")

    common = majority_class(train["failure"])
    at_original = (joined["score"] >= ORIGINAL).astype(int)
    versions = {
        "baseline": metrics(joined["failure"], [common] * len(joined)),
        "deployed": metrics(joined["failure"], joined["predicted_class"]),
        "threshold_0.50_for_information": metrics(joined["failure"], at_original),
    }
    failures = versions["deployed"]["tp"] + versions["deployed"]["fn"]
    prep.write_json(results / "test_metrics.json", {
        "source": "results/test_predictions.csv, endpoint replies only",
        "threshold": frozen["threshold"],
        "baseline_class": common,
        "failures_in_test_set": failures,
        "recall_change_per_missed_failure": 1 / failures,
        **versions,
    })
    rows = [{"version": name, **values} for name, values in versions.items()]
    prep.save_csv(pd.DataFrame(rows).round(4), results / "test_comparison.csv")

    raw_file = data / "ai4i2020.csv"
    if raw_file.exists():
        raw = pd.read_csv(raw_file)
        prep.save_csv(missed_by_mode(joined, raw), results / "missed_by_failure_mode.csv")
        prep.save_csv(wrong_answers(joined, raw), results / "wrong_answers.csv")
    from scripts.figures import confusion_figure
    confusion_figure(versions["deployed"], Path(args.docs) / "fig_confusion_matrix.png")

    for name, m in versions.items():
        print(f"{name}: TP {m['tp']} FN {m['fn']} FP {m['fp']} TN {m['tn']} | accuracy "
              f"{m['accuracy']:.4f} precision {m['precision']:.4f} "
              f"recall {m['recall']:.4f} F1 {m['f1']:.4f}")


if __name__ == "__main__":
    main()
