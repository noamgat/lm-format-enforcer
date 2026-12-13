import pytest

from lmformatenforcer import StringParser, TokenEnforcer, TokenEnforcerTokenizerData


@pytest.mark.parametrize("use_bitmask", [False, True])
def test_vocabulary_boundary_preserves_last_valid_token(use_bitmask):
    if use_bitmask:
        pytest.importorskip("torch")

    # A tokenizer can have more pieces than the model has logits. At a
    # 32-token boundary an extra ID would address the next bitmask word.
    pieces = {-2: "abc", 31: "a", 32: "ab", 33: "abc"}
    data = TokenEnforcerTokenizerData(
        regular_tokens=[(i, piece, False) for i, piece in pieces.items()],
        decoder=lambda ids: "".join(pieces[i] for i in ids),
        eos_token_id=0,
        use_bitmask=use_bitmask,
        vocab_size=32,
    )
    allowed = TokenEnforcer(data, StringParser("abc")).get_allowed_tokens([])

    assert allowed.is_token_allowed(31)
    assert not allowed.is_token_allowed(0)
    assert not allowed.is_token_allowed(30)
    if not use_bitmask:
        assert allowed.allowed_tokens == [31]
