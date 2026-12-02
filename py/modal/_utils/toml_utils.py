# Copyright Modal Labs 2026
"""A TOML writer for documents made of top-level tables of scalar values."""

import json
import re
import tomllib
from typing import Any

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else _string(key)


def _string(value: str) -> str:
    # TOML forbids the DEL control character ("\x7f") unescaped in strings, but json.dumps leaves it as is.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _value(value: Any, where: str) -> str:
    # `where` names the value's table and key. Error messages leave out the value, which may be a credential.
    if isinstance(value, bool):  # Checked before int, since bool is a subclass of int
        return "true" if value else "false"
    if isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            raise ValueError(f"Can't write {where} as TOML: it holds an integer outside the supported 64-bit range")
        return repr(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _string(value)
    raise TypeError(f"Can't write {where} as TOML: it holds a value of type {type(value).__name__}")


def dumps(data: dict[str, dict[str, Any]]) -> bytes:
    """Serialize `data` as UTF-8 encoded TOML, with one table per top-level key.

    Table values may be booleans, integers, floats, or strings. Error messages identify an offending value
    by its table and key and never include the value itself.

    Raises:
        TypeError: A value has an unsupported type.
        ValueError: An integer is outside the 64-bit signed range, the output would not parse back to
            `data`, or the output contains text that is not valid Unicode, such as a lone surrogate.
    """
    sections = []
    for table, values in data.items():
        lines = [f"[{_key(table)}]"]
        lines += [f"{_key(key)} = {_value(value, f'key {key!r} of table {table!r}')}" for key, value in values.items()]
        sections.append("\n".join(lines))
    content = "\n\n".join(sections) + "\n"
    if tomllib.loads(content) != data:
        raise ValueError("Data does not round-trip through TOML")
    # UnicodeEncodeError is a ValueError
    return content.encode("utf-8")
