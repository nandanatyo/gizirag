"""Text preprocessing for sparse retrieval (Subbab 4.3.2).

Steps: case folding, tokenization that keeps alphabetic tokens only (punctuation and
numbers are dropped), removal of single-letter tokens, and stopword removal. Stemming
is off for the main scenario and can be switched on for a sensitivity analysis.
Dense retrieval does not use this module: the model receives the raw text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from importlib import resources

TOKEN_PATTERN = re.compile(r"[a-z]+")


def load_stopwords(path: str | None = None) -> frozenset[str]:
    """Load the stopword list shipped with the package, or a custom file."""
    if path is None:
        text = (
            resources.files("gizirag.resources")
            .joinpath("stopwords_id.txt")
            .read_text(encoding="utf-8")
        )
    else:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    words = (ln.strip() for ln in text.splitlines())
    return frozenset(w for w in words if w and not w.startswith("#"))


def sastrawi_stemmer() -> Callable[[str], str]:
    """Return a cached Sastrawi stemmer (Nazief-Adriani based)."""
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    stemmer = StemmerFactory().create_stemmer()
    return lru_cache(maxsize=None)(stemmer.stem)


class Preprocessor:
    def __init__(
        self,
        stopwords: frozenset[str] | None = None,
        min_token_length: int = 2,
        stemmer: Callable[[str], str] | None = None,
    ) -> None:
        self.stopwords = load_stopwords() if stopwords is None else stopwords
        self.min_token_length = min_token_length
        self.stemmer = stemmer

    def __call__(self, text: str) -> list[str]:
        tokens = TOKEN_PATTERN.findall(text.lower())  # case folding + tokenization
        tokens = [t for t in tokens if len(t) >= self.min_token_length]
        tokens = [t for t in tokens if t not in self.stopwords]  # stopword removal
        if self.stemmer is not None:
            tokens = [self.stemmer(t) for t in tokens]
        return tokens
