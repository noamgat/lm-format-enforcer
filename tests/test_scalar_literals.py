"""Scalar schema constraints, exercised without tokenizer/model downloads."""
import json

import pytest

from lmformatenforcer import JsonSchemaParser


def accepts(schema, text):
    parser = JsonSchemaParser(schema)
    for character in text:
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


@pytest.mark.parametrize(
    "value,bad",
    [
        (42, 43),
        (-3, -2),
        (1.5, 1.6),
        (True, False),
        (False, True),
        (None, 0),
        ("hello", "different"),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_scalar_const(value, bad, nested):
    schema = {"const": value}
    good = value
    if nested:
        schema = {
            "type": "object",
            "properties": {"value": schema},
            "required": ["value"],
        }
        good = {"value": good}
        bad = {"value": bad}
    assert accepts(schema, json.dumps(good))
    assert not accepts(schema, json.dumps(bad))


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("typed", [False, True])
def test_boolean_enum(value, typed):
    schema = {"enum": [value]}
    if typed:
        schema["type"] = "boolean"
    assert accepts(schema, json.dumps(value))
    assert not accepts(schema, json.dumps(not value))
    assert not accepts(schema, str(value))


@pytest.mark.parametrize("value", [42, -3, 1.5, "hello"])
def test_existing_enum(value):
    assert accepts({"enum": [value]}, json.dumps(value))
    assert not accepts({"enum": [value]}, json.dumps("different"))


def test_mixed_boolean_numeric_enum():
    schema = {"enum": [True, 2]}
    for text in ["true", "2"]:
        assert accepts(schema, text)
    for text in ["false", "1", "3", "True"]:
        assert not accepts(schema, text)


def test_scalar_const_delimiters():
    schema = {
        "type": "object",
        "properties": {"value": {"const": True}, "next": {"const": None}},
        "required": ["value", "next"],
    }
    assert accepts(schema, ' { "value" : true , "next" : null } ')
    assert not accepts(schema, '{"value":false,"next":null}')
    assert not accepts(schema, '{"value":true,"next":0}')


MIXED_ENUM = ["auto", 0, None]


def test_mixed_scalar_enum_pydantic_literal():
    from typing import Literal
    from pydantic import BaseModel

    class VoiceOptions(BaseModel):
        channel: Literal["auto", 0, None]

    schema = VoiceOptions.model_json_schema()
    for value in MIXED_ENUM:
        assert accepts(schema, json.dumps({"channel": value}))
    for bad in ['{"channel":"0"}', '{"channel":"null"}', '{"channel":1}', '{"channel":auto}']:
        assert not accepts(schema, bad)


@pytest.mark.parametrize("nested", [False, True])
def test_mixed_scalar_enum_spellings(nested):
    schema = {"enum": MIXED_ENUM}
    if nested:
        schema = {"type": "array", "items": schema}
    for value in MIXED_ENUM + [1.5, -2]:
        text = json.dumps(value)
        assert accepts(schema, json.dumps([value]) if nested else text) == (value in MIXED_ENUM)
    for text in ['"0"', '"null"', "1", "false"] + ([] if nested else ["auto"]):
        assert not accepts(schema, json.dumps([text]) if nested else text)


def test_mixed_enum_with_object_member_still_unsupported():
    with pytest.raises(Exception, match="Unsupported enum type"):
        JsonSchemaParser({"enum": ["a", {"b": 1}]}).get_allowed_characters()
