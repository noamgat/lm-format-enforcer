
import pytest

from lmformatenforcer import JsonSchemaParser, TokenEnforcer, TokenEnforcerTokenizerData
from lmformatenforcer.tokenizerprefixtree import JsonFreetextTokenCache


def _title_prefix(vocab, min_length):
    data = TokenEnforcerTokenizerData(
        [(i, token, False) for i, token in enumerate(vocab)],
        lambda ids: "".join(vocab[i] for i in ids),
        eos_token_id=len(vocab),
        use_bitmask=False,
        vocab_size=len(vocab) + 1,
    )
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string", "minLength": min_length}},
        "required": ["title"],
    }
    enforcer = TokenEnforcer(data, JsonSchemaParser(schema))
    prefix = []
    allowed = enforcer.get_allowed_tokens(prefix)
    assert allowed.is_token_allowed(ord("\t"))  # valid whitespace outside a string
    for char in '{"title":"abc':
        assert allowed.is_token_allowed(ord(char))
        prefix.append(ord(char))
        allowed = enforcer.get_allowed_tokens(prefix)
    return enforcer, prefix, allowed


def test_json_freetext_rejects_raw_control_characters():
    vocab = [chr(i) for i in range(128)] + ["a\tb", r"\t"]
    _, _, allowed = _title_prefix(vocab, min_length=6)
    assert not allowed.is_token_allowed(ord('"'))  # still below minLength
    assert not any(allowed.is_token_allowed(i) for i in range(32))
    assert not allowed.is_token_allowed(vocab.index("a\tb"))
    assert allowed.is_token_allowed(vocab.index(r"\t"))
    assert allowed.is_token_allowed(ord(" "))


@pytest.mark.parametrize("min_length", [0, 6])
def test_json_freetext_after_escaped_quote(min_length):
    raw_controls = ['"' + chr(i) for i in range(32)]
    vocab = [chr(i) for i in range(128)] + raw_controls + ["雪", '"雪', r'"\n']
    enforcer, prefix, allowed = _title_prefix(vocab, min_length)

    # A newline after a closing quote is whitespace outside the string.
    assert allowed.is_token_allowed(vocab.index('"\n')) == (min_length == 0)
    assert allowed.is_token_allowed(ord("\\"))
    allowed = enforcer.get_allowed_tokens(prefix + [ord("\\")])
    # An escaped quote leaves the rest of the token inside the string.
    assert not any(allowed.is_token_allowed(vocab.index(token)) for token in raw_controls)
    assert allowed.is_token_allowed(vocab.index('"雪'))
    assert allowed.is_token_allowed(vocab.index(r'"\n'))


def test_json_freetext_cache():
    token_to_str = {}
    cache = JsonFreetextTokenCache(False, 0)
    test_length = 500
    letters = "abcde"
    num_letters = len(letters)
    def _register_token(token_str: str):
        token_idx = len(token_to_str)
        token_to_str[token_idx] = token_str
        cache.add_token(token_str, token_idx)
    _register_token("\"")
    for i in range(1, test_length):
        for letter in letters:
            _register_token(letter * i)
            _register_token(letter * i + '"')
    cache.freeze()

    def _assert_allowed_tokens(_min_remaining, _max_length, _num_expected_tokens):
        allowed_tokens = cache.lookup_allowed_tokens(_min_remaining, _max_length).allowed_tokens
        if len(allowed_tokens) != _num_expected_tokens:
            allowed_token_strs = "|".join(token_to_str[token_idx] for token_idx in allowed_tokens)
            raise Exception(f"Min={_min_remaining}, Max={_max_length}, Expected {_num_expected_tokens}, got {len(allowed_tokens)} : {allowed_token_strs}")
        
    for min_remaining in range(0, test_length):
        for max_length in range(min_remaining, test_length):
            
            num_expected_quote_tokens = num_letters * (max_length - min_remaining + 1)
            if min_remaining == 0:
                # at 0, there is only one quoted string (")
                num_expected_quote_tokens -= (num_letters - 1)
                
            num_expected_regular_tokens = max_length * num_letters
            num_expected_tokens = num_expected_quote_tokens + num_expected_regular_tokens
            _assert_allowed_tokens(min_remaining, max_length, num_expected_tokens)
            
    _assert_allowed_tokens(0, test_length + 1, len(token_to_str))
    num_nonquote_tokens = (test_length - 1) * num_letters
    _assert_allowed_tokens(test_length + 1, test_length + 1, num_nonquote_tokens)
