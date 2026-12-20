"""Exercise prefix tree traversal without downloading a tokenizer."""

from lmformatenforcer import RegexParser, TokenEnforcer
from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData


def test_sparse_prefix_does_not_rescan_the_regex_alphabet(monkeypatch):
    words = ["a", "ab", "ac", "ax", "abx", "b", "c", "x"]
    data = TokenEnforcerTokenizerData(
        [(i, word, False) for i, word in enumerate(words)],
        lambda ids: "".join(words[i] for i in ids),
        eos_token_id=len(words),
        use_bitmask=False,
        vocab_size=len(words) + 1,
    )
    scans = []

    class Alphabet(str):
        def __iter__(self):
            scans.append(self)
            return super().__iter__()

    get_allowed = RegexParser.get_allowed_characters

    def counted(parser):
        return Alphabet(get_allowed(parser))

    monkeypatch.setattr(RegexParser, "get_allowed_characters", counted)
    enforcer = TokenEnforcer(data, RegexParser("[^x]*"))

    allowed = enforcer.get_allowed_tokens([]).allowed_tokens
    assert sorted(allowed) == [0, 1, 2, 5, 6, 8]
    # The root can scan the alphabet once. Below it only a few edges remain.
    assert len(scans) <= 1
