# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""JSON Schema conversion for GenAI tool definitions."""

from __future__ import annotations

from collections.abc import Mapping

from opentelemetry.util.types import AnyValue

_DRAFT7 = "http://json-schema.org/draft-07/schema"
_DRAFT2020_12 = "https://json-schema.org/draft/2020-12/schema"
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

    Honor Draft 7 and 2020-12 declarations. Return None for references,
    invalid schemas, or unsupported dialects or constraints.
    Requires the ``jsonschema`` extra.
    """
    from jsonschema import Draft7Validator, SchemaError

    try:
        result = _convert(schema)
        Draft7Validator.check_schema(result)
    except (SchemaError, TypeError, ValueError, OverflowError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def _convert(
    schema: AnyValue, dialect: str | None = None
) -> dict[str, AnyValue] | bool:
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, Mapping) or not _UNSUPPORTED.isdisjoint(schema):
        raise ValueError("Invalid or unsupported tool schema")

    result = dict(schema)
    if "$schema" in result:
        uri = result.pop("$schema")
        dialect = uri.removesuffix("#") if isinstance(uri, str) else None
        if dialect not in (_DRAFT7, _DRAFT2020_12):
            raise ValueError("Unsupported JSON Schema dialect")

    # Keywords ignored by the source dialect must not become constraints.
    if dialect == _DRAFT7:
        result.pop("prefixItems", None)
    elif dialect == _DRAFT2020_12:
        result.pop("additionalItems", None)
        result.pop("dependencies", None)
        if isinstance(result.get("items"), list):
            raise ValueError("Expected a schema for items")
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
            result[key] = {k: _convert(v, dialect) for k, v in value.items()}
        elif key == "dependencies" and isinstance(value, Mapping):
            result[key] = {
                name: dep if isinstance(dep, list) else _convert(dep, dialect)
                for name, dep in value.items()
            }
        elif key in ("allOf", "anyOf", "oneOf", "items") and isinstance(
            value, list
        ):
            result[key] = [_convert(v, dialect) for v in value]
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
            result[key] = _convert(value, dialect)
    return result
