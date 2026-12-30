"""Tests for data checks, the split and the feature preparation."""
import json

import numpy as np
import pandas as pd
import pytest

from src import prep


def make_raw(n=400, seed=0):
    """Made-up rows with the same columns as the dataset file."""
    rng = np.random.default_rng(seed)
    failure = np.zeros(n, dtype=int)
    failure[: n // 20] = 1
    rng.shuffle(failure)
    return pd.DataFrame(
        {
            "UDI": range(1, n + 1),
            "Product ID": [f"M{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n).round(1),
            "Process temperature [K]": rng.normal(310, 1.5, n).round(1),
            "Rotational speed [rpm]": rng.integers(1200, 2800, n),
            "Torque [Nm]": rng.normal(40, 10, n).round(1),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": failure,
            "TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0,
        }
    )


@pytest.fixture
def clean():
    return prep.select_columns(make_raw())


def test_left_out_columns_are_absent(clean):
    left_out = {"UDI", "UID", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"}
    assert not left_out & set(clean.columns)
    encoder = prep.fit_preprocessing(clean)
    features = prep.transform(clean, encoder)
    assert not left_out & set(features.columns)
    assert "failure" not in features.columns
    assert "record_id" not in features.columns


def test_record_id_is_row_number_from_one(clean):
    assert clean["record_id"].tolist() == list(range(1, len(clean) + 1))


def test_split_sizes_and_no_shared_record_id():
    data = prep.select_columns(make_raw(1000))
    parts = prep.split(data)
    assert [len(parts[k]) for k in ("train", "validation", "test")] == [700, 150, 150]
    ids = [set(parts[k]["record_id"]) for k in ("train", "validation", "test")]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert len(ids[0] | ids[1] | ids[2]) == 1000


def test_split_is_stratified_and_repeatable():
    data = prep.select_columns(make_raw(1000))
    first, second = prep.split(data), prep.split(data)
    for name in first:
        assert first[name]["record_id"].tolist() == second[name]["record_id"].tolist()
        assert abs(first[name]["failure"].mean() - 0.05) < 0.01


def test_categories_come_from_training_only(clean):
    train = clean[clean["type"] != "H"]
    settings = prep.fit_preprocessing(train)
    assert settings["type_categories"] == ["L", "M"]
    with pytest.raises(ValueError, match="H"):
        prep.transform(clean, settings)


def test_feature_order_is_fixed(clean):
    settings = prep.fit_preprocessing(clean)
    expected = [
        "air_temperature_k", "process_temperature_k", "rotational_speed_rpm",
        "torque_nm", "tool_wear_min", "type_L", "type_M", "type_H",
    ]
    assert settings["feature_order"] == expected
    shuffled = clean[clean.columns[::-1]]
    assert list(prep.transform(shuffled, settings).columns) == expected


def test_one_hot_values():
    row = pd.DataFrame([{
        "type": "M", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
        "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 10,
    }])
    settings = {"type_categories": ["L", "M", "H"],
                "feature_order": prep.NUMERIC_FIELDS + ["type_L", "type_M", "type_H"]}
    assert prep.transform(row, settings).iloc[0].tolist() == [300, 310, 1500, 40, 10, 0, 1, 0]


def test_settings_survive_json(clean):
    settings = prep.fit_preprocessing(clean)
    again = json.loads(json.dumps(settings))
    pd.testing.assert_frame_equal(prep.transform(clean, settings), prep.transform(clean, again))


def test_test_set_is_locked_without_frozen_file(tmp_path):
    prep.save_csv(pd.DataFrame({"record_id": [1]}), tmp_path / "test_inputs.csv")
    with pytest.raises(prep.TestSetLocked):
        prep.open_test_file(tmp_path / "test_inputs.csv", tmp_path / "FROZEN.json")


def test_test_set_opens_after_freeze(tmp_path):
    prep.save_csv(pd.DataFrame({"record_id": [1]}), tmp_path / "test_inputs.csv")
    frozen = {"frozen_at": "x", "threshold": 0.5, "model_sha256": "a" * 64}
    (tmp_path / "FROZEN.json").write_text(json.dumps(frozen))
    assert len(prep.open_test_file(tmp_path / "test_inputs.csv", tmp_path / "FROZEN.json")) == 1


def test_incomplete_frozen_file_stays_locked(tmp_path):
    prep.save_csv(pd.DataFrame({"record_id": [1]}), tmp_path / "test_inputs.csv")
    (tmp_path / "FROZEN.json").write_text("{}")
    with pytest.raises(prep.TestSetLocked):
        prep.open_test_file(tmp_path / "test_inputs.csv", tmp_path / "FROZEN.json")


def test_payload_has_no_header_label_or_last_empty_line(clean):
    settings = prep.fit_preprocessing(clean)
    text = prep.to_payload(prep.transform(clean.head(3), settings))
    lines = text.split("\n")
    assert len(lines) == 3
    assert all(len(line.split(",")) == 8 for line in lines)
    float(lines[0].split(",")[0])
