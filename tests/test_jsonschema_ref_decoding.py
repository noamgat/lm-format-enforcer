"""JSON Pointer escape decoding for definition references, tested offline."""

import json
from copy import deepcopy

import pytest

from lmformatenforcer import (
    CharacterLevelParser,
    JsonSchemaParser,
    TokenEnforcer,
    TokenEnforcerTokenizerData,
)


def _accepts(schema: dict, text: str) -> bool:
    parser: CharacterLevelParser = JsonSchemaParser(schema)
    for character in text:
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


@pytest.mark.parametrize("container", ["$defs", "definitions"])
@pytest.mark.parametrize(
    "def_name,escaped_token,valid_value,invalid_value",
    [
        ("a/b", "a~1b", "ok", 1),
        ("a~b", "a~0b", "ok", 1),
        ("~1", "~01", "ok", 1),
        ("/0", "~10", "ok", 1),
        ("a~/b", "a~0~1b", "ok", 1),
        ("a/~b", "a~1~0b", "ok", 1),
        ("", "", "ok", 1),
        ("PlainName", "PlainName", "ok", 1),
    ],
)
def test_definition_ref_decodes_json_pointer_tokens(
    container: str,
    def_name: str,
    escaped_token: str,
    valid_value: str,
    invalid_value: int,
) -> None:
    schema = {
        container: {def_name: {"type": "string"}},
        "$ref": f"#/{container}/{escaped_token}",
    }
    assert _accepts(schema, json.dumps(valid_value))
    assert not _accepts(schema, json.dumps(invalid_value))


@pytest.mark.parametrize("container", ["$defs", "definitions"])
def test_definition_ref_collision_prefers_decoded_key(container: str) -> None:
    schema = {
        container: {
            "a/b": {"type": "string"},
            "a~1b": {"type": "integer"},
        },
        "$ref": f"#/{container}/a~1b",
    }
    parser = JsonSchemaParser(schema)
    allowed = parser.get_allowed_characters()
    assert '"' in allowed
    assert "0" not in allowed
    assert _accepts(schema, '"hello"')
    assert not _accepts(schema, "42")


@pytest.mark.parametrize("container", ["$defs", "definitions"])
def test_definition_ref_decode_order_tilde_before_slash(
    container: str,
) -> None:
    schema = {
        container: {
            "~1": {"type": "string"},
            "/": {"type": "integer"},
        },
        "$ref": f"#/{container}/~01",
    }
    assert _accepts(schema, '"tilde-one"')
    assert not _accepts(schema, "42")


@pytest.mark.parametrize("container", ["$defs", "definitions"])
def test_definition_ref_missing_decoded_key_raises_keyerror(
    container: str,
) -> None:
    schema = {
        container: {"a/b": {"type": "string"}},
        "$ref": f"#/{container}/missing~1name",
    }
    with pytest.raises(KeyError) as exc_info:
        JsonSchemaParser(schema)
    assert exc_info.value.args == ("missing/name",)


@pytest.mark.parametrize("container", ["$defs", "definitions"])
def test_nested_property_and_array_item_refs_decode_tokens(
    container: str,
) -> None:
    schema = {
        container: {
            "ns/Item": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            "tag~v1": {"type": "integer"},
        },
        "type": "object",
        "properties": {
            "item": {"$ref": f"#/{container}/ns~1Item"},
            "tags": {
                "type": "array",
                "items": {"$ref": f"#/{container}/tag~0v1"},
            },
        },
        "required": ["item", "tags"],
    }
    assert _accepts(schema, '{"item":{"name":"x"},"tags":[1,2]}')
    assert not _accepts(schema, '{"item":{"name":1},"tags":[1]}')
    assert not _accepts(schema, '{"item":{"name":"x"},"tags":["bad"]}')


def test_caller_schema_not_mutated() -> None:
    schema = {
        "$defs": {
            "a/b": {"type": "string"},
            "a~1b": {"type": "integer"},
        },
        "$ref": "#/$defs/a~1b",
    }
    original = deepcopy(schema)
    assert _accepts(schema, '"text"')
    assert schema == original


def test_token_enforcer_respects_decoded_ref_definition() -> None:
    schema = {
        "$defs": {
            "a/b": {"type": "string"},
            "a~1b": {"type": "integer"},
        },
        "$ref": "#/$defs/a~1b",
    }
    words = ['"', "a", "b", "1", "2", '"a"', "12"]
    eos_id = len(words)
    data = TokenEnforcerTokenizerData(
        [(i, word, False) for i, word in enumerate(words)],
        lambda ids: "".join(words[i] for i in ids),
        eos_token_id=eos_id,
        use_bitmask=False,
        vocab_size=eos_id + 1,
    )
    enforcer = TokenEnforcer(data, JsonSchemaParser(schema))
    allowed = enforcer.get_allowed_tokens([])
    assert allowed.is_token_allowed(0)
    assert allowed.is_token_allowed(5)
    assert not allowed.is_token_allowed(3)
    assert not allowed.is_token_allowed(6)
    assert not allowed.is_token_allowed(eos_id)
    finished = enforcer.get_allowed_tokens([5])
    assert finished.is_token_allowed(eos_id)
