# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""JSON Schema conversion for GenAI tool definitions."""

from __future__ import annotations

from collections.abc import Mapping

from opentelemetry.util.types import AnyValue

_UNSUPPORTED = {
    "$defs",
    "$ref",
    "$dynamicRef",
    "$recursiveRef",
    "dependentRequired",
    "dependentSchemas",
    "minContains",
    "maxContains",
    "unevaluatedItems",
    "unevaluatedProperties",
}


def to_draft7_schema(
    schema: Mapping[str, AnyValue],
) -> dict[str, AnyValue] | None:
    """Convert inline tool parameters to Draft 7 without mutating the input.

    Return None for invalid schemas, references or unsupported constraints.
    Requires the ``jsonschema`` extra.
    """
    from jsonschema import Draft7Validator, SchemaError

    try:
        result = _convert(schema)
        Draft7Validator.check_schema(result)
    except (SchemaError, TypeError, ValueError, OverflowError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def _convert(schema: AnyValue) -> dict[str, AnyValue] | bool:
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, Mapping) or not _UNSUPPORTED.isdisjoint(schema):
        raise ValueError("Invalid or unsupported tool schema")

    result = dict(schema)
    result.pop("$schema", None)
    if "prefixItems" in result:
        if not isinstance(result["prefixItems"], list):
            raise ValueError("Expected a list of positional schemas")
        if "items" in result:
            result["additionalItems"] = result["items"]
        result["items"] = result.pop("prefixItems")
    for key, value in result.items():
        if key in (
            "properties",
            "patternProperties",
            "definitions",
        ) and isinstance(value, Mapping):
            result[key] = {k: _convert(v) for k, v in value.items()}
        elif key == "dependencies" and isinstance(value, Mapping):
            result[key] = {
                name: dep if isinstance(dep, list) else _convert(dep)
                for name, dep in value.items()
            }
        elif key in ("allOf", "anyOf", "oneOf", "items") and isinstance(
            value, list
        ):
            result[key] = [_convert(v) for v in value]
        elif key in (
            "items",
            "additionalItems",
            "additionalProperties",
            "contains",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
        ):
            result[key] = _convert(value)
    return result
