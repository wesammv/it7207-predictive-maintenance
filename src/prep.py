"""Data selection, checks, split and feature preparation.

The same `transform` function is used for training, validation, test and the client.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

SEED = 42
RAW_NAMES = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
}
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUMERIC_FIELDS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
INPUT_FIELDS = ["type"] + NUMERIC_FIELDS
UNITS = {
    "type": "L, M or H",
    "air_temperature_k": "K",
    "process_temperature_k": "K",
    "rotational_speed_rpm": "rpm",
    "torque_nm": "Nm",
    "tool_wear_min": "minutes",
}
TYPE_ORDER = ["L", "M", "H"]


class TestSetLocked(RuntimeError):
    """Raised when the test set is opened before the settings are frozen."""

    __test__ = False  # not a pytest class


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_columns(raw):
    """Keep the six inputs and the target, and number the rows from 1."""
    data = raw[list(RAW_NAMES)].rename(columns=RAW_NAMES).reset_index(drop=True)
    data.insert(0, "record_id", range(1, len(data) + 1))
    return data


def split(data):
    """70/15/15 split, stratified on the target, with a fixed seed."""
    from sklearn.model_selection import train_test_split

    train, rest = train_test_split(
        data, test_size=0.30, stratify=data["failure"], random_state=SEED
    )
    validation, test = train_test_split(
        rest, test_size=0.50, stratify=rest["failure"], random_state=SEED
    )
    parts = {"train": train, "validation": validation, "test": test}
    return {name: part.sort_values("record_id").reset_index(drop=True)
            for name, part in parts.items()}


def fit_preprocessing(train):
    """Learn the Type categories from the training set only."""
    seen = set(train["type"].unique())
    categories = [t for t in TYPE_ORDER if t in seen] + sorted(seen - set(TYPE_ORDER))
    return {
        "encoding": "one-hot for type, no scaling",
        "type_categories": categories,
        "feature_order": NUMERIC_FIELDS + [f"type_{c}" for c in categories],
        "units": UNITS,
        "learned_from": "training set only",
    }


def transform(data, settings):
    """Apply the saved settings. Fails on a Type that was not in training."""
    unknown = sorted(set(data["type"]) - set(settings["type_categories"]))
    if unknown:
        raise ValueError(f"Unknown type value: {', '.join(map(str, unknown))}")
    out = data[NUMERIC_FIELDS].astype(float).copy()
    for category in settings["type_categories"]:
        out[f"type_{category}"] = (data["type"] == category).astype(int)
    return out[settings["feature_order"]]


def to_payload(features):
    """CSV text for the endpoint: no header, no index, no empty last line."""
    return features.to_csv(header=False, index=False, lineterminator="\n").rstrip("\n")


def save_csv(frame, path, header=True):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, header=header, lineterminator="\n")


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_frozen(frozen_path):
    """Return the frozen settings, or refuse if they are missing or incomplete."""
    path = Path(frozen_path)
    if not path.exists():
        raise TestSetLocked("The test set is locked: FROZEN.json does not exist.")
    frozen = read_json(path)
    missing = [k for k in ("frozen_at", "threshold", "model_sha256") if k not in frozen]
    if missing:
        raise TestSetLocked(f"The test set is locked: FROZEN.json lacks {missing}.")
    return frozen


def open_test_file(path, frozen_path):
    """The only function that reads a test file."""
    require_frozen(frozen_path)
    return pd.read_csv(path)
