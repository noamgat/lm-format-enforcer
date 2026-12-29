"""Constraints next to a list of JSON Schema types apply to each matching type."""

import pytest

from lmformatenforcer import JsonSchemaParser


@pytest.mark.parametrize(
    "schema,valid,invalid",
    [
        ({"type": ["string"], "maxLength": 2}, '"ab"', '"abc"'),
        ({"type": ["string", "null"], "minLength": 3}, '"abc"', '"ab"'),
        ({"type": ["null", "string"], "pattern": "a+"}, '"aa"', '"b"'),
        (
            {"type": "array", "items": {"type": ["string", "null"], "minLength": 2}},
            '["ab",null,"cd"]',
            '["ab",null,"c"]',
        ),
        ({"type": ["array", "null"], "minItems": 1}, "[1]", "[]"),
        ({"type": ["array", "null"], "items": {"type": "boolean"}}, "[true]", "[1]"),
        (
            {
                "type": ["object", "null"],
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            '{"name":"Ada"}',
            "{}",
        ),
    ],
)
def test_type_array_constraints(schema, valid, invalid):
    def accepts(text):
        parser = JsonSchemaParser(schema)
        for character in text:
            if character not in parser.get_allowed_characters():
                return False
            parser = parser.add_character(character)
        return parser.can_end()

    assert accepts(valid)
    assert not accepts(invalid)
    assert accepts("null") == ("null" in schema["type"])
