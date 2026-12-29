# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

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
