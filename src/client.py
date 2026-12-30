"""Client for the technician: six raw readings in, class and model version out.

Example:
    python -m src.client --endpoint it7207cap-ep-a --input examples/valid_reading.json
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd

from src import prep
from src.validate import ReadingError, range_warnings, validate_reading

LABELS = {0: "no failure", 1: "failure"}


class ReplyError(RuntimeError):
    """The endpoint reply cannot be matched to the rows that were sent."""


def parse_scores(text, expected):
    """Split on new lines and commas, then check the count and the values."""
    parts = [p for p in re.split(r"[\s,]+", text.strip()) if p]
    try:
        scores = [float(p) for p in parts]
    except ValueError:
        raise ReplyError("The endpoint reply is not a list of numbers") from None
    if len(scores) != expected:
        raise ReplyError(f"The endpoint returned {len(scores)} scores for {expected} rows")
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ReplyError("The endpoint returned a score outside 0 to 1")
    return scores


class Client:
    """Loads the saved settings once and sends readings to one endpoint."""

    def __init__(self, runtime, endpoint_name, package_dir="model"):
        package = Path(package_dir)
        self.runtime = runtime
        self.endpoint_name = endpoint_name
        self.settings = prep.read_json(package / "preprocessing.json")
        self.ranges = prep.read_json(package / "schema.json")["training_ranges"]
        self.threshold = prep.read_json(package / "threshold.json")["threshold"]
        self.model_version = prep.read_json(package / "versions.json")["model_version"]
        self.requests_sent = 0
        self.private_log = []

    def payload(self, clean_readings):
        features = prep.transform(pd.DataFrame(clean_readings), self.settings)
        return prep.to_payload(features)

    def _send(self, body, rows):
        self.requests_sent += 1
        start = time.perf_counter()
        reply = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="text/csv",
            Accept="text/csv",
            Body=body,
        )
        text = reply["Body"].read().decode("utf-8")
        elapsed_ms = (time.perf_counter() - start) * 1000
        meta = reply["ResponseMetadata"]
        self.private_log.append({"request_id": meta.get("RequestId"), "rows": rows})
        return parse_scores(text, rows), meta["HTTPStatusCode"], elapsed_ms

    def predict_many(self, readings, group_size=100):
        """Check every reading first, then send them in order, in groups."""
        clean = [validate_reading(r) for r in readings]
        results = []
        for start in range(0, len(clean), group_size):
            group = clean[start:start + group_size]
            scores, status, elapsed_ms = self._send(self.payload(group), len(group))
            for reading, score in zip(group, scores):
                predicted = int(score >= self.threshold)
                results.append({
                    "predicted_class": predicted,
                    "label": LABELS[predicted],
                    "score": score,
                    "threshold": self.threshold,
                    "model_version": self.model_version,
                    "endpoint_name": self.endpoint_name,
                    "http_status": status,
                    "request_ms": round(elapsed_ms, 1),
                    "request_group": start // group_size + 1,
                    "warnings": range_warnings(reading, self.ranges),
                })
        return results

    def predict(self, reading):
        return self.predict_many([reading])[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict equipment failure for one reading.")
    parser.add_argument("--endpoint", required=True, help="SageMaker endpoint name")
    parser.add_argument("--region", help="AWS region, for example us-east-1")
    parser.add_argument("--package", default="model", help="folder with the saved model package")
    parser.add_argument("--input", help="JSON file with the six readings")
    for field in prep.INPUT_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), help=prep.UNITS[field])
    args = parser.parse_args(argv)
    if args.input:
        reading = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        reading = {f: getattr(args, f) for f in prep.INPUT_FIELDS
                   if getattr(args, f) is not None}
    try:
        validate_reading(reading)
    except ReadingError as error:
        print(f"Input error: {error}")
        print("Nothing was sent to AWS.")
        return 2
    import boto3

    runtime = boto3.client("sagemaker-runtime", region_name=args.region)
    print(json.dumps(Client(runtime, args.endpoint, args.package).predict(reading), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
