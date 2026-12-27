"""Object alternatives share the same syntax up to the opening brace."""

import pytest

from lmformatenforcer import (
    CharacterLevelParserConfig,
    JsonSchemaParser,
    TokenEnforcer,
    TokenEnforcerTokenizerData,
)
from lmformatenforcer.jsonschemaparser import ObjectParsingState


def object_schema(name):
    return {
        "type": "object",
        "properties": {name: {"type": "string"}},
        "required": [name],
    }


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_object_union_shares_leading_whitespace(monkeypatch, keyword):
    schema = {keyword: [object_schema(key) for key in ("a", "b", "c")]}
    parser = JsonSchemaParser(
        schema, CharacterLevelParserConfig(max_consecutive_whitespaces=2)
    )
    tokens = [" ", "  ", "\n", "\t\r", "{", ' {"a"', ' {"d"', "}", "   "]
    data = TokenEnforcerTokenizerData(
        [(i, token, False) for i, token in enumerate(tokens)],
        lambda ids: "".join(tokens[i] for i in ids),
        eos_token_id=len(tokens),
        use_bitmask=False,
        vocab_size=len(tokens) + 1,
    )
    enforcer = TokenEnforcer(data, parser)
    advance = ObjectParsingState.add_character
    whitespace_steps = []

    def counted(state, character):
        if character.isspace():
            whitespace_steps.append(character)
        return advance(state, character)

    monkeypatch.setattr(ObjectParsingState, "add_character", counted)

    def allowed(prefix):
        return sorted(enforcer.get_allowed_tokens(prefix).allowed_tokens)

    assert allowed([]) == [0, 1, 2, 3, 4, 5]
    assert allowed([0]) == [0, 2, 4, 5]
    assert allowed([0, 2]) == [4]
    assert not whitespace_steps


def test_nested_object_union_keeps_distinct_required_fields():
    item = {"anyOf": [object_schema("a"), object_schema("b")]}
    parser = JsonSchemaParser({"type": "array", "items": item})
    for text in ("[]", '[ \n{"a":"x"}, {"b":"y"}]', '[{"b":"x"}]'):
        state = parser
        for character in text:
            assert character in state.get_allowed_characters()
            state = state.add_character(character)
        assert state.can_end()

    for character in "[ \n{":
        parser = parser.add_character(character)
    assert "}" not in parser.get_allowed_characters()
    key = parser.add_character('"')
    assert set(key.get_allowed_characters()) == {"a", "b"}


def test_mixed_union_keeps_non_object_alternatives():
    schema = {"anyOf": [object_schema("a"), {"type": "null"}]}
    parser = JsonSchemaParser(schema).add_character(" ")
    letters = set(parser.get_allowed_characters()) - set(" \t\n\r")
    assert letters == {"{", "n"}
    for character in "null":
        parser = parser.add_character(character)
    assert parser.can_end()


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("prefix, invalid", [(" ", " "), ("[", "]"), ('{"p":', "}")])
def test_deferred_union_rejects_disallowed_continuations(keyword, prefix, invalid):
    alternatives = {keyword: [object_schema("a"), object_schema("b")]}
    if prefix == "[":
        schema = {"type": "array", "items": alternatives, "minItems": 1}
    elif prefix.startswith("{"):
        schema = {
            "type": "object",
            "properties": {"p": alternatives},
            "required": ["p"],
        }
    else:
        schema = alternatives
    parser = JsonSchemaParser(
        schema, CharacterLevelParserConfig(max_consecutive_whitespaces=1)
    )
    for character in prefix:
        parser = parser.add_character(character)
    assert invalid not in parser.get_allowed_characters()
    rejected = parser.add_character(invalid)
    assert not rejected.can_end()
    assert not rejected.get_allowed_characters()
