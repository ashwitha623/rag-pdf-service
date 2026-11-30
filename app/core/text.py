"""Small text utilities shared by the offline embedding model and the extractive LLM."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its may me might my no not of on or our should so such than that the their them
    then there these they this to too was we were what when where which while who whom why will
    with would you your about above after again all also am any because before being below between
    both during each few further here more most other over own same some through under until up
    very""".split()  # noqa: SIM905 - easier to maintain than a 100-item literal
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_question(text: str) -> str:
    """Canonical form used for cache keys: case/whitespace/trailing-punctuation insensitive."""
    return normalize_whitespace(text).lower().rstrip("?!. ")
