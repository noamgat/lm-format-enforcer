"""Integer schema enforcement with local character and token vocabularies."""

import json

import pytest

from lmformatenforcer import JsonSchemaParser, TokenEnforcer, TokenEnforcerTokenizerData


def accepts(schema, text):
    parser = JsonSchemaParser(schema)
    for character in text:
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "-0.5",
        "-0.01",
        "1.5",
        "1e-1",
        "-1E-1",
        "100e-3",
        "120e-2",
        "100e-0003",
        "1.5e0",
        "1.5e-0",
        "1.5e-1",
    ],
)
def test_integer_rejects_fractional_values(text, nested):
    schema = {"type": "integer"}
    assert not json.loads(text).is_integer()
    if nested:
        schema = {"type": "array", "items": schema}
        text = "[" + text + "]"
    assert not accepts(schema, text)
    assert not accepts(schema, text + " ")


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "-0",
        "42",
        "-42",
        "1.0",
        "-0.0",
        "0.00",
        "-1.000",
        "1e2",
        "-1E+2",
        "1e-0",
        "10e-1",
        "1.2e1",
        "0.01e2",
        "120.00e-1",
        "1.20e+1",
        "100e-2",
        "120e-1",
        "100e-0002",
        "0e-9999",
        "-0e-9999",
        "100e-" + "0" * 5000 + "2",
        "1e" + "9" * 100,
    ],
)
def test_integer_keeps_integral_exponents(text):
    assert accepts({"type": "integer"}, text)
    assert accepts({"type": "integer"}, " " + text + " ")


@pytest.mark.parametrize("text", ["-0.5", "1e-1", "-1E-1", "100e-3", "120e-2"])
def test_number_keeps_fractional_values(text):
    assert accepts({"type": "number"}, text)


def test_integer_exponent_token_filter():
    words = ["1e-", "0", "1", "10e-1", "10e-2", "-0.5", "42", "e1", " "]
    data = TokenEnforcerTokenizerData(
        [(i, word, False) for i, word in enumerate(words)],
        lambda ids: "".join(words[i] for i in ids),
        eos_token_id=9,
        use_bitmask=False,
        vocab_size=10,
    )
    enforcer = TokenEnforcer(data, JsonSchemaParser({"type": "integer"}))
    initial = enforcer.get_allowed_tokens([])
    for token in [0, 1, 2, 3, 5, 6, 8]:
        assert initial.is_token_allowed(token)
    for token in [4, 7, 9]:
        assert not initial.is_token_allowed(token)
    after_negative_exponent = enforcer.get_allowed_tokens([0])
    assert after_negative_exponent.is_token_allowed(1)
    assert not after_negative_exponent.is_token_allowed(2)
    assert not after_negative_exponent.is_token_allowed(9)
    assert enforcer.get_allowed_tokens([0, 1]).is_token_allowed(9)
    after_fraction = enforcer.get_allowed_tokens([5])
    assert not after_fraction.is_token_allowed(9)
    assert not after_fraction.is_token_allowed(8)
    assert after_fraction.is_token_allowed(7)
    assert enforcer.get_allowed_tokens([5, 7]).is_token_allowed(9)
