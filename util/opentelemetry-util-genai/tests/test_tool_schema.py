# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from jsonschema import Draft7Validator

from opentelemetry.util.genai.tool_schema import to_draft7_schema
from opentelemetry.util.types import AnyValue


def test_tuple_conversion_preserves_tail_and_property_names() -> None:
    pair = [{"type": "integer"}, {"type": "string"}]
    schema: dict[str, AnyValue] = {
        "properties": {
            "prefixItems": {"prefixItems": pair, "items": False},
        },
    }
    original = deepcopy(schema)
    assert to_draft7_schema(schema) == {
        "properties": {
            "prefixItems": {"items": pair, "additionalItems": False},
        },
    }
    assert schema == original


def test_draft7_ignores_prefix_items_in_nested_arrays() -> None:
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "properties": {
            "data": {
                "type": "array",
                "items": {"type": "integer"},
                "prefixItems": [{"type": "string"}],
            }
        },
    }
    converted = to_draft7_schema(schema)
    assert converted is not None
    validator = Draft7Validator(converted)
    assert validator.is_valid({"data": [1, 2]})
    assert not validator.is_valid({"data": ["a", 2]})


def test_explicit_2020_12_ignores_additional_items() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "prefixItems": [{"type": "integer"}],
        "additionalItems": False,
        "dependencies": {"start": ["end"]},
    }
    assert to_draft7_schema(schema) == {"items": [{"type": "integer"}]}


def test_dependencies_convert_schemas_and_preserve_property_lists() -> None:
    pair = [{"type": "integer"}, {"type": "string"}]
    dependencies = {
        "start": ["end"],
        "end": {"properties": {"point": {"prefixItems": pair}}},
    }
    assert to_draft7_schema({"dependencies": dependencies}) == {
        "dependencies": {
            "start": ["end"],
            "end": {"properties": {"point": {"items": pair}}},
        },
    }


@pytest.mark.parametrize(
    "invalid",
    [
        {"prefixItems": False},
        {"$schema": "https://example.org/unknown"},
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "items": [{}],
        },
        {"minItems": -1},
        {"unevaluatedItems": False},
        {"$ref": "#/$defs/data", "minItems": 2},
        {"pattern": "X{99999999999999999999}"},
    ],
)
def test_invalid_or_unsupported_branch_omits_parameters(
    invalid: dict[str, AnyValue],
) -> None:
    assert to_draft7_schema({"anyOf": [invalid, {"type": "null"}]}) is None
    assert to_draft7_schema({"dependencies": {"key": invalid}}) is None
