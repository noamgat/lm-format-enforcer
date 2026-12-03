import pickle

import pytest

from lmformatenforcer.tokenizerprefixtree import JsonFreetextTokenCache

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


@pytest.mark.parametrize("use_bitmask", [False, True])
def test_freetext_cache_evicts_least_recent_allowlist(monkeypatch, use_bitmask):
    if use_bitmask:
        pytest.importorskip("torch")
    cache = JsonFreetextTokenCache(use_bitmask, 64)
    monkeypatch.setattr(cache, "_MAX_CACHED_ALLOWLISTS", 2, raising=False)
    for token_id, token in [(2, 'a'), (33, '"'), (34, 'a"'), (40, 'bb')]:
        cache.add_token(token, token_id)
    cache.freeze()

    first = cache.lookup_allowed_tokens(0, 1)
    second = cache.lookup_allowed_tokens(1, 2)
    assert cache.lookup_allowed_tokens(0, 1) is first
    cache.lookup_allowed_tokens(2, 2)
    assert cache.lookup_allowed_tokens(0, 1) is first

    rebuilt = cache.lookup_allowed_tokens(1, 2)
    assert rebuilt is not second
    assert [i for i in range(64) if rebuilt.is_token_allowed(i)] == [2, 34, 40]


def test_load_previous_freetext_cache():
    cache = JsonFreetextTokenCache(False, 4)
    cache.add_token('x', 1)
    cache.add_token('"', 2)
    cache.freeze()
    expected = cache.lookup_allowed_tokens(0, 1).allowed_tokens
    cache.allowlist_cache = dict(cache.allowlist_cache)

    restored = pickle.loads(pickle.dumps(cache))
    assert restored.lookup_allowed_tokens(0, 1).allowed_tokens == expected
    assert restored.lookup_allowed_tokens(1, 1).allowed_tokens == [1]
