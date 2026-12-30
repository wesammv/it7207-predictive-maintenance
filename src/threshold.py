"""The threshold rule. It was written down before any model result existed.

1. Try 0.05 to 0.95 in steps of 0.01. A record is a failure when score >= threshold.
2. Keep thresholds with TP above 0 and precision of at least 0.50.
   If there are none, keep all of them and say so.
3. Take the highest F2, rounded to 9 decimals.
4. Ties: 0.50, then higher recall, higher precision, closest to 0.50, lower value.
"""
import pandas as pd

THRESHOLDS = [round(i / 100, 2) for i in range(5, 96)]
ORIGINAL = 0.50
MIN_PRECISION = 0.50


def f2_score(tp, fp, fn):
    """F2 counts recall more than precision."""
    return 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0


def sweep(labels, scores):
    """Count the results of every threshold on the validation set."""
    labels, scores = list(labels), list(scores)
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    rows = []
    for threshold in THRESHOLDS:
        predicted = [score >= threshold for score in scores]
        tp = sum(1 for y, p in zip(labels, predicted) if y == 1 and p)
        fp = sum(1 for y, p in zip(labels, predicted) if y == 0 and p)
        fn = sum(1 for y, p in zip(labels, predicted) if y == 1 and not p)
        rows.append({
            "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "tn": len(labels) - tp - fp - fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f2": f2_score(tp, fp, fn),
        })
    return pd.DataFrame(rows)


def choose(table):
    """Apply steps 2 to 4 and return the chosen row with a short note."""
    kept = table[(table["tp"] > 0) & (table["precision"] >= MIN_PRECISION)]
    rule_met = len(kept) > 0
    if not rule_met:
        kept = table
    f2 = kept["f2"].round(9)
    tied = kept[f2 == f2.max()].copy()
    tied["is_original"] = tied["threshold"] == ORIGINAL
    tied["distance"] = (tied["threshold"] - ORIGINAL).abs().round(9)
    best = tied.sort_values(
        ["is_original", "recall", "precision", "distance", "threshold"],
        ascending=[False, False, False, True, True],
    ).iloc[0]
    return {
        "threshold": float(best["threshold"]),
        "f2": float(best["f2"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "precision_rule_met": bool(rule_met),
        "candidates": int(len(kept)),
        "tied": int(len(tied)),
    }
