import pytest

from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData


@pytest.mark.parametrize("pattern", [".+", "[^x]+", "a.*"])
@pytest.mark.parametrize("alphabets", [("abc", "ade"), ("ade", "abc")])
def test_json_schema_regex_cache_respects_each_alphabet(pattern, alphabets):
    schema = {"type": "string", "pattern": pattern}
    first, second = [
        JsonSchemaParser(schema, CharacterLevelParserConfig(alphabet=alphabet))
        .add_character('"')
        .add_character("a")
        for alphabet in alphabets
    ]

    first_allowed = set(first.get_allowed_characters())
    assert first_allowed == set(alphabets[0] + '"')
    assert set(second.get_allowed_characters()) == set(alphabets[1] + '"')
    assert set(first.get_allowed_characters()) == first_allowed


def test_json_schema_regex_cache_does_not_cross_tokenizers():
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string", "pattern": "[^z]+"}},
        "required": ["value"],
    }
    enforcers = []
    for extra_character in ("x", "y"):
        characters = list(dict.fromkeys('{"value":}' + extra_character))
        eos_id = len(characters)
        tokenizer = TokenEnforcerTokenizerData(
            [(i, character, False) for i, character in enumerate(characters)],
            lambda ids, chars=characters: "".join(chars[i] for i in ids),
            eos_id,
            False,
            eos_id + 1,
        )
        enforcer = TokenEnforcer(tokenizer, JsonSchemaParser(schema))
        prefix = []
        for character in '{"value":"':
            allowed = enforcer.get_allowed_tokens(prefix)
            token_id = characters.index(character)
            assert allowed.is_token_allowed(token_id)
            prefix.append(token_id)
        enforcers.append((enforcer, prefix, characters.index(extra_character)))

    for enforcer, prefix, token_id in enforcers:
        assert enforcer.get_allowed_tokens(prefix).is_token_allowed(token_id)
