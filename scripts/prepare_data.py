"""Check the dataset, split it, save the prepared files and draw two plots.

    python -m scripts.prepare_data
"""
from pathlib import Path

import pandas as pd

from scripts.figures import class_balance_figure, torque_speed_figure, workflow_figure
from scripts.get_data import SHA256
from src import prep

DATA, RESULTS, MODEL, DOCS = Path("data"), Path("results"), Path("model"), Path("docs")


def data_checks(raw, checksum):
    data = prep.select_columns(raw)
    inputs_and_target = data.drop(columns="record_id")
    return {
        "source": "UCI AI4I 2020 Predictive Maintenance Dataset, DOI 10.24432/C5HS5C, CC BY 4.0",
        "file": "ai4i2020.csv",
        "sha256": checksum,
        "records": len(raw),
        "columns_in_file": len(raw.columns),
        "data_types": {c: str(t) for c, t in raw.dtypes.items()},
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows_full_file": int(raw.duplicated().sum()),
        "duplicate_product_ids": int(raw["Product ID"].duplicated().sum()),
        "duplicate_rows_inputs_and_target": int(inputs_and_target.duplicated().sum()),
        "type_counts": {k: int(v) for k, v in data["type"].value_counts().items()},
        "class_counts": {str(k): int(v) for k, v in data["failure"].value_counts().items()},
        "failure_share": round(float(data["failure"].mean()), 4),
        "left_out": ["UDI", "Product ID"] + prep.FAILURE_MODES,
    }


def main():
    source = DATA / "ai4i2020.csv"
    checksum = prep.sha256_file(source)
    if checksum != SHA256:
        raise SystemExit("The dataset checksum is not the expected one.")
    raw = pd.read_csv(source)
    prep.write_json(RESULTS / "data_checks.json", data_checks(raw, checksum))

    parts = prep.split(prep.select_columns(raw))
    train = parts["train"]
    settings = prep.fit_preprocessing(train)
    prep.write_json(MODEL / "preprocessing.json", settings)
    prep.write_json(MODEL / "schema.json", {
        "inputs": [{"name": f, "unit": prep.UNITS[f]} for f in prep.INPUT_FIELDS],
        "feature_order_sent_to_endpoint": settings["feature_order"],
        "target": "failure (1 = failure, 0 = no failure), never sent",
        "output": "score from 0 to 1, not a calibrated probability",
        "training_ranges": {f: {"min": float(train[f].min()), "max": float(train[f].max())}
                            for f in prep.NUMERIC_FIELDS},
    })

    counts = pd.DataFrame([{
        "split": name, "records": len(part),
        "no_failure": int((part["failure"] == 0).sum()),
        "failure": int((part["failure"] == 1).sum()),
        "failure_share": round(float(part["failure"].mean()), 4),
    } for name, part in parts.items()])
    prep.save_csv(counts, RESULTS / "split_counts.csv")

    for name in ("train", "validation"):
        part = parts[name]
        features = prep.transform(part, settings)
        features.insert(0, "failure", part["failure"].values)
        prep.save_csv(features, DATA / f"{name}.csv", header=False)
        prep.save_csv(part, DATA / f"{name}_clean.csv")
    test = parts["test"]
    prep.save_csv(test[["record_id"] + prep.INPUT_FIELDS], DATA / "test_inputs.csv")
    prep.save_csv(test[["record_id", "failure"]], DATA / "test_labels.csv")

    class_balance_figure(counts, DOCS / "fig_class_balance.png")
    torque_speed_figure(train, DOCS / "fig_torque_speed.png")
    workflow_figure(DOCS / "architecture.png")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
