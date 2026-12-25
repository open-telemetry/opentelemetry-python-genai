# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from typing import (
    Any,
    Protocol,
    TypeGuard,
    Union,
    cast,
)

Primitive = Union[bool, str, int, float]
BoolList = list[bool]
StringList = list[str]
IntList = list[int]
FloatList = list[float]
HomogenousPrimitiveList = Union[BoolList, StringList, IntList, FloatList]
FlattenedValue = Union[Primitive, HomogenousPrimitiveList]
FlattenedDict = dict[str, FlattenedValue]


class _ModelDumpable(Protocol):
    def model_dump(self) -> dict[str, Any]: ...


_logger = logging.getLogger(__name__)


def _is_homogenous_primitive_list(
    v: list[Any],
) -> TypeGuard[HomogenousPrimitiveList]:
    if len(v) == 0:
        return True
    first = v[0]
    if not isinstance(first, (str, bool, int, float)):
        return False
    first_entry_value_type: type[Primitive] = type(first)
    for entry in v[1:]:
        if not isinstance(entry, first_entry_value_type):
            return False
    return True


def _flatten_compound_value_using_json(
    key: str,
    value: Any,
    exclude_keys: set[str],
    _from_json: bool = False,
) -> FlattenedDict:
    if _from_json:
        _logger.debug(
            "Cannot flatten value with key %s; value: %s", key, value
        )
        return {}
    try:
        json_string = json.dumps(value)
    except TypeError:
        _logger.debug(
            "Cannot flatten value with key %s; value: %s. Not JSON serializable.",
            key,
            value,
        )
        return {}
    return _flatten_value(
        key,
        json.loads(json_string),
        exclude_keys,
        # Ensure that we don't recurse indefinitely if "json.loads()" somehow returns
        # a complex, compound object that does not get handled by the "primitive", "list",
        # or "dict" cases. Prevents falling back on the JSON serialization fallback path.
        True,
    )


def _flatten_compound_value(
    key: str,
    value: Any,
    exclude_keys: set[str],
    _from_json: bool = False,
) -> FlattenedDict:
    if isinstance(value, dict):
        return flatten_dict(cast(dict[str, Any], value), key, exclude_keys)
    if isinstance(value, list):
        items = cast(list[Any], value)
        if _is_homogenous_primitive_list(items):
            return {key: items}
        result: FlattenedDict = {f"{key}.length": len(items)}
        for idx, val in enumerate(items):
            result.update(_flatten_value(f"{key}[{idx}]", val, exclude_keys))
        return result
    if hasattr(value, "model_dump"):
        try:
            return flatten_dict(
                cast(_ModelDumpable, value).model_dump(), key, exclude_keys
            )
        except TypeError:
            return {key: str(value)}
    return _flatten_compound_value_using_json(
        key, value, exclude_keys, _from_json
    )


def _flatten_value(
    key: str,
    value: Any,
    exclude_keys: set[str],
    _from_json: bool = False,
) -> FlattenedDict:
    if value is None or key in exclude_keys:
        return {}
    if isinstance(value, (str, bool, int, float)):
        return {key: value}
    return _flatten_compound_value(key, value, exclude_keys, _from_json)


def flatten_dict(
    d: dict[str, Any],
    key_prefix: str,
    exclude_keys: set[str],
) -> FlattenedDict:
    result: FlattenedDict = {}
    for key, value in d.items():
        if key not in exclude_keys:
            result.update(
                _flatten_value(f"{key_prefix}.{key}", value, exclude_keys)
            )
    return result
