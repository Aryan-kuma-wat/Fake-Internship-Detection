"""Text normalisation shared by training and inference.

`web/engine.js` mirrors this file line for line. If you change one, change the
other; `tests/test_parity.py` fails when they drift apart.
"""

import re

# Order matters: placeholders are inserted before digits are dropped.
# The EMSCAD dataset anonymises links as #URL_<hash>#, #EMAIL_<hash># and
# #PHONE_<hash>#, so real links in user input must map to the same token.
_REPLACEMENTS = [
    (re.compile(r"<[^<>]{0,200}>", re.A), " "),
    (re.compile(r"#url_[0-9a-z]+#|https?://\S+|www\.\S+", re.A), " xxurl "),
    (re.compile(r"#email_[0-9a-z]+#|[0-9a-z._%+-]+@[0-9a-z.-]+", re.A), " xxemail "),
    (re.compile(r"#phone_[0-9a-z]+#|\+?[0-9][0-9 ().-]{7,}[0-9]", re.A), " xxphone "),
    (re.compile(r"(?:[$€£₹]|\brs\.?|\binr|\busd) ?[0-9][0-9,.]*", re.A), " xxmoney "),
]
# Keeping only printable ASCII plus currency signs makes \b and \s behave
# identically in Python and JavaScript.
_UNSUPPORTED = re.compile(r"[^\x20-\x7e€£₹]+")
_TOKEN = re.compile(r"[a-z]{2,}")


def normalise(text: str) -> str:
    text = _UNSUPPORTED.sub(" ", text.lower())
    for pattern, replacement in _REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return text


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall(normalise(text))


def ngrams(tokens: list[str]) -> list[str]:
    """Unigrams followed by bigrams."""
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
