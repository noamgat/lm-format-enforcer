import pytest

from lmformatenforcer import JsonSchemaParser


def accepts(schema, text):
    parser = JsonSchemaParser(schema)
    for character in text:
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


@pytest.mark.parametrize("required_first", [True, False])
def test_allof_required_without_properties(required_first):
    base = {"type": "object", "properties": {"a": {"type": "integer"}}}
    extra = {"type": "object", "required": ["a"]}
    schema = {"allOf": [extra, base] if required_first else [base, extra]}

    assert accepts(schema, '{"a": 1}')
    assert not accepts(schema, "{}")
    assert not accepts(schema, '{"a": "1"}')
