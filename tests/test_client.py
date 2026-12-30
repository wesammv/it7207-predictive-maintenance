"""Tests for the client, using a fake AWS client that counts requests."""
import io
import json

import pytest

from src import prep
from src.client import Client, ReplyError, parse_scores
from src.validate import ReadingError

GOOD = {
    "type": "M", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 10,
}


class FakeRuntime:
    """Stands in for the SageMaker runtime client."""

    def __init__(self, reply="0.42\n"):
        self.reply = reply
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "Body": io.BytesIO(self.reply.encode()),
            "ResponseMetadata": {"HTTPStatusCode": 200, "RequestId": "fake-id"},
        }


@pytest.fixture
def package(tmp_path):
    settings = {
        "type_categories": ["L", "M", "H"],
        "feature_order": prep.NUMERIC_FIELDS + ["type_L", "type_M", "type_H"],
    }
    prep.write_json(tmp_path / "preprocessing.json", settings)
    prep.write_json(tmp_path / "schema.json", {"training_ranges": {}})
    prep.write_json(tmp_path / "threshold.json", {"threshold": 0.40})
    prep.write_json(tmp_path / "versions.json", {"model_version": "1.0.0"})
    return tmp_path


def make(package, reply="0.42\n"):
    runtime = FakeRuntime(reply)
    return Client(runtime, "it7207cap-ep-a", package), runtime


def test_prediction_and_payload(package):
    client, runtime = make(package)
    out = client.predict(GOOD)
    assert out["predicted_class"] == 1 and out["label"] == "failure"
    assert out["score"] == 0.42 and out["threshold"] == 0.40
    assert out["model_version"] == "1.0.0" and out["http_status"] == 200
    call = runtime.calls[0]
    assert call["Body"] == "300.0,310.0,1500.0,40.0,10.0,0,1,0"
    assert call["ContentType"] == "text/csv" and call["Accept"] == "text/csv"


def test_score_on_the_threshold_is_a_failure(package):
    assert make(package, "0.40")[0].predict(GOOD)["predicted_class"] == 1
    assert make(package, "0.3999")[0].predict(GOOD)["predicted_class"] == 0


@pytest.mark.parametrize("bad", [
    {k: v for k, v in GOOD.items() if k != "torque_nm"},
    {**GOOD, "type": "X"},
    {**GOOD, "rotational_speed_rpm": "fast"},
    {**GOOD, "air_temperature_k": float("inf")},
    {**GOOD, "torque_nm": -5},
    {**GOOD, "failure": 1},
])
def test_invalid_input_sends_nothing(package, bad):
    client, runtime = make(package)
    with pytest.raises(ReadingError):
        client.predict(bad)
    assert runtime.calls == [] and client.requests_sent == 0


def test_one_bad_reading_in_a_list_sends_nothing(package):
    client, runtime = make(package)
    with pytest.raises(ReadingError):
        client.predict_many([GOOD, {**GOOD, "type": "X"}])
    assert runtime.calls == []


@pytest.mark.parametrize("text", ["0.1\n0.2\n0.3", "0.1,0.2,0.3", "0.1\n0.2,0.3\n"])
def test_reply_can_use_new_lines_and_commas(text):
    assert parse_scores(text, 3) == [0.1, 0.2, 0.3]


def test_reply_count_must_match():
    with pytest.raises(ReplyError, match="2 scores for 3 rows"):
        parse_scores("0.1\n0.2", 3)


@pytest.mark.parametrize("text", ["nan", "1.7", "hello"])
def test_reply_must_hold_scores(text):
    with pytest.raises(ReplyError):
        parse_scores(text, 1)


def test_many_readings_keep_order_and_group_size(package):
    client, runtime = make(package, "0.1\n0.9")
    out = client.predict_many([GOOD] * 4, group_size=2)
    assert [r["predicted_class"] for r in out] == [0, 1, 0, 1]
    assert [r["request_group"] for r in out] == [1, 1, 2, 2]
    assert len(runtime.calls) == 2


def test_example_files_are_usable():
    from pathlib import Path
    folder = Path(__file__).parents[1] / "examples"
    valid = json.loads((folder / "valid_reading.json").read_text())
    from src.validate import validate_reading
    validate_reading(valid)
    for case in json.loads((folder / "invalid_readings.json").read_text()):
        with pytest.raises(ReadingError, match=case["expected_message"]):
            validate_reading(case["reading"])
