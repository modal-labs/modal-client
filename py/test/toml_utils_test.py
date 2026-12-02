# Copyright Modal Labs 2026
import datetime
import math
import pytest
import tomllib
from typing import Any

from modal._utils import toml_utils


def _typed(data: dict[str, dict[str, Any]]) -> dict[str, dict[str, tuple[type, str]]]:
    # Map each value to (type, repr), since `==` treats True == 1 == 1.0 and -0.0 == 0.0 as equal.
    return {table: {key: (type(value), repr(value)) for key, value in values.items()} for table, values in data.items()}


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"default": {}},
        {"default": {"token_id": "ak-abc", "active": True, "inactive": False, "retries": 3, "ratio": 0.5}},
        {"default": {"big": 2**63 - 1, "small": -(2**63), "tiny": 1e-300, "huge": 1e300, "neg_zero": -0.0}},
        {"default": {"pos_inf": math.inf, "neg_inf": -math.inf}},
        {"default": {"s": 'quote " backslash \\ tab \t newline \n return \r nul \x00 esc \x1b del \x7f'}},
        {"default": {"s": "é ü ß 中文 😀   ﻿"}},
        {"default": {"s": ""}},
        {
            "team.prod": {"key with spaces": "v"},
            "": {"": "empty names"},
            'quote"name': {"back\\slash": "v"},
            "josé": {"日本": "v"},
            "1234": {"true": "keywords and digits are bare keys"},
        },
        {"default": {"a.b": "dotted key stays a single key"}},
        {"a": {"b": 1}, "a.b": {"c": 2}},
        {"default": {"line\nbreak nul\x00 del\x7f": "control characters in a key"}},
        {"default": {"one": 1.0, "e16": 1e16, "min_subnormal": 5e-324, "max": 1.7976931348623157e308}},
        {"default": {"true": True, "one": 1, "one_float": 1.0, "false": False, "zero": 0, "zero_float": 0.0}},
    ],
)
def test_dumps_round_trips(data):
    assert _typed(tomllib.loads(toml_utils.dumps(data).decode())) == _typed(data)


def test_dumps_round_trips_every_unicode_scalar():
    # String escaping is per character, so a string holding every Unicode scalar value (all code points
    # except surrogates) covers every string.
    every_scalar = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF)
    data = {every_scalar: {every_scalar: every_scalar}}
    assert tomllib.loads(toml_utils.dumps(data).decode()) == data


def test_dumps_format():
    data: dict[str, dict[str, Any]] = {"default": {"token_id": "ak-abc", "active": True}, "team.prod": {"retries": 3}}
    assert toml_utils.dumps(data) == b'[default]\ntoken_id = "ak-abc"\nactive = true\n\n["team.prod"]\nretries = 3\n'


@pytest.mark.parametrize(
    "value",
    [
        None,
        datetime.date(2024, 1, 1),
        datetime.datetime(2024, 1, 1),
        {"nested": "table"},
        ["list"],
        ("tuple",),
        b"bytes",
    ],
)
def test_dumps_rejects_unsupported_types(value):
    with pytest.raises(TypeError, match="Can't write key 'key' of table 'default'"):
        toml_utils.dumps({"default": {"key": value}})


@pytest.mark.parametrize("value", [["as-secret-token"], b"as-secret-token", 2**63 + 424242])
def test_dumps_errors_do_not_include_the_value(value):
    # Config values can be credentials, and error messages end up in terminals and logs.
    with pytest.raises((TypeError, ValueError)) as excinfo:
        toml_utils.dumps({"default": {"token_secret": value}})
    message = str(excinfo.value)
    assert "token_secret" in message
    assert "as-secret-token" not in message
    assert "424242" not in message


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1])
def test_dumps_rejects_integers_outside_64_bits(value):
    # TOML integers are 64-bit signed; tomllib reads larger ones, but other TOML parsers reject them.
    with pytest.raises(ValueError, match="64-bit"):
        toml_utils.dumps({"default": {"key": value}})


def test_dumps_rejects_values_that_do_not_round_trip():
    with pytest.raises(ValueError, match="round-trip"):
        toml_utils.dumps({"default": {"key": math.nan}})


def test_dumps_rejects_lone_surrogates():
    # A lone surrogate can be held in a Python str but has no UTF-8 encoding, so it can't appear in TOML.
    with pytest.raises(ValueError):
        toml_utils.dumps({"table": {"key": "\ud800"}})
