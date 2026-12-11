"""C111 phase1: stdlib-only exact values; no market/source execution."""

from datetime import date, datetime
from fractions import Fraction
import re


class DataError(ValueError):
    """Defined selected data or immutable metadata violate the contract."""


def integer(value, name="integer", minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise DataError(f"invalid {name}")
    return value


def identifier(value, name="identifier"):
    if not isinstance(value, str) or not value or value != value.strip():
        raise DataError(f"invalid {name}")
    return value


def timestamp(value):
    try:
        result = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError as exc:
        raise DataError("invalid timestamp") from exc
    if type(result) is not datetime or result.tzinfo is not None:
        raise DataError("timestamp must be naive MSK datetime")
    return result


def day(value):
    try:
        result = date.fromisoformat(value) if isinstance(value, str) else value
    except ValueError as exc:
        raise DataError("invalid financial date") from exc
    if type(result) is not date:
        raise DataError("financial date must be date")
    return result


def strategy_name(value):
    if value not in ("S5", "S6"):
        raise DataError("strategy must be S5 or S6")
    return value


def shrink_strength(value):
    if integer(value, "lambda") not in (50, 100, 200):
        raise DataError("lambda must be fixed 50/100/200")
    return value


def cell_key(value):
    if type(value) not in (tuple, list) or len(value) != 2:
        raise DataError("cell must have two binary coordinates")
    if any(type(x) is not int or x not in (0, 1) for x in value):
        raise DataError("invalid cell coordinates")
    return tuple(value)


def ticker_names(values):
    if type(values) not in (tuple, list) or len(values) != 17:
        raise DataError("exactly17 tickers required")
    result = tuple(identifier(x, "ticker") for x in values)
    if len(set(result)) != 17:
        raise DataError("duplicate ticker")
    return result


def counts(w, a):
    integer(w, "W", 0)
    integer(a, "A", 0)
    if w > a:
        raise DataError("W exceeds A")
    return w, a


def ratio(w, a):
    counts(w, a)
    return Fraction(w, a) if a else Fraction(0)


def encode_int(value):
    return str(integer(value))


def decode_int(value):
    if not isinstance(value, str) or not re.fullmatch(r"0|-?[1-9][0-9]*", value):
        raise DataError("noncanonical decimal integer")
    return int(value)


def encode_fraction(value):
    if type(value) is not Fraction:
        raise DataError("exact Fraction required")
    return [str(value.numerator), str(value.denominator)]


def decode_fraction(value):
    if type(value) is not list or len(value) != 2:
        raise DataError("fraction must contain numerator/denominator strings")
    numerator, denominator = map(decode_int, value)
    if denominator <= 0:
        raise DataError("fraction denominator must be positive")
    result = Fraction(numerator, denominator)
    if (result.numerator, result.denominator) != (numerator, denominator):
        raise DataError("fraction must be reduced")
    return result


def exact_keys(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise DataError("invalid exact schema")
