"""Checks on raw readings. They run in the client, before any call to AWS."""
import math

from src.prep import INPUT_FIELDS, NUMERIC_FIELDS

ALLOWED_TYPES = ("L", "M", "H")


class ReadingError(ValueError):
    """A reading that cannot be used. `field` names the problem field."""

    def __init__(self, message, field=None):
        super().__init__(message)
        self.field = field


def validate_reading(reading):
    """Return a clean copy of the reading, or raise ReadingError."""
    if not isinstance(reading, dict):
        raise ReadingError("A reading must be one record with six named fields")
    for field in INPUT_FIELDS:
        if field not in reading:
            raise ReadingError(f"Missing field: {field}", field)
    for field in reading:
        if field not in INPUT_FIELDS:
            raise ReadingError(f"Unknown field: {field}", field)
    if reading["type"] not in ALLOWED_TYPES:
        raise ReadingError("type must be L, M or H", "type")
    clean = {"type": reading["type"]}
    for field in NUMERIC_FIELDS:
        clean[field] = _number(field, reading[field])
    return clean


def _number(field, value):
    if value is None or isinstance(value, bool):
        raise ReadingError(f"{field} must be a number", field)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ReadingError(f"{field} must be a number", field) from None
    if not math.isfinite(number):
        raise ReadingError(f"{field} must be a finite number", field)
    if number < 0:
        raise ReadingError(f"{field} must not be negative", field)
    return number


def range_warnings(reading, ranges):
    """Warn, but do not refuse, when a value is outside the training range."""
    warnings = []
    for field, limits in ranges.items():
        value = reading[field]
        if value < limits["min"] or value > limits["max"]:
            warnings.append(
                f"{field} = {value:g} is outside the training range "
                f"{limits['min']:g} to {limits['max']:g}"
            )
    return warnings
