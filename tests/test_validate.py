"""Tests for the checks made on raw readings."""
import pytest

from src.validate import ReadingError, range_warnings, validate_reading

GOOD = {
    "type": "L",
    "air_temperature_k": 300.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 10,
}


def changed(**updates):
    return {**GOOD, **updates}


def test_good_reading_is_returned_as_numbers():
    out = validate_reading(changed(torque_nm="40.5"))
    assert out["torque_nm"] == 40.5
    assert out["type"] == "L"


def test_missing_field():
    reading = dict(GOOD)
    del reading["torque_nm"]
    with pytest.raises(ReadingError, match="Missing field: torque_nm") as info:
        validate_reading(reading)
    assert info.value.field == "torque_nm"


@pytest.mark.parametrize("updates, message", [
    ({"type": "X"}, "type must be L, M or H"),
    ({"type": None}, "type must be L, M or H"),
    ({"rotational_speed_rpm": "fast"}, "rotational_speed_rpm must be a number"),
    ({"rotational_speed_rpm": True}, "rotational_speed_rpm must be a number"),
    ({"rotational_speed_rpm": None}, "rotational_speed_rpm must be a number"),
    ({"air_temperature_k": float("inf")}, "air_temperature_k must be a finite number"),
    ({"air_temperature_k": float("nan")}, "air_temperature_k must be a finite number"),
    ({"torque_nm": -1}, "torque_nm must not be negative"),
])
def test_bad_values(updates, message):
    with pytest.raises(ReadingError, match=message):
        validate_reading(changed(**updates))


def test_unknown_field():
    with pytest.raises(ReadingError, match="Unknown field: colour"):
        validate_reading(changed(colour="red"))


def test_reading_must_be_a_record():
    with pytest.raises(ReadingError, match="one record"):
        validate_reading([1, 2, 3])


def test_value_outside_training_range_is_only_a_warning():
    ranges = {"torque_nm": {"min": 3.8, "max": 76.6}}
    reading = validate_reading(changed(torque_nm=90))
    assert range_warnings(reading, ranges) == [
        "torque_nm = 90 is outside the training range 3.8 to 76.6"
    ]
    assert range_warnings(validate_reading(GOOD), ranges) == []
