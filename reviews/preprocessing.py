"""Text preprocessing utilities for TiffinRocket review classification.

Designed to preserve sentiment-bearing negations, contrast markers, numbers,
and emojis while normalizing whitespace, contractions, and character elongations.
"""
from __future__ import annotations

import re
import unicodedata

# Common English contractions expanded so negation tokens are shared consistently.
_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bcan't\b", re.I), "cannot"),
    (re.compile(r"\bshan't\b", re.I), "shall not"),
    (re.compile(r"n't\b", re.I), " not"),
    (re.compile(r"'re\b", re.I), " are"),
    (re.compile(r"'ve\b", re.I), " have"),
    (re.compile(r"'ll\b", re.I), " will"),
    (re.compile(r"'m\b", re.I), " am"),
    (re.compile(r"'d\b", re.I), " would"),
)

_ELONGATION_RE = re.compile(r"([a-z])\1{2,}")
_EMOJI_OR_SYMBOL_RE = re.compile(r"([^\x00-\x7F])")
_MULTI_PUNCT_RE = re.compile(r"([!?]+)")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]")


def normalize_for_grouping(text: str) -> str:
    """Create a canonical key to group duplicate and near-identical reviews.

    Used during train/test splitting so identical or punctuation-variant
    reviews stay in the same fold and never leak across evaluation boundaries.
    """
    cleaned = unicodedata.normalize("NFKC", text).lower().strip()
    without_punct = _PUNCT_STRIP_RE.sub(" ", cleaned)
    collapsed = _WHITESPACE_RE.sub(" ", without_punct).strip()
    if collapsed:
        return collapsed
    return _WHITESPACE_RE.sub(" ", cleaned)


def preprocess_text(text: str) -> str:
    """Normalize a review while keeping negations, numbers, and emojis intact."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    for pattern, replacement in _CONTRACTIONS:
        normalized = pattern.sub(replacement, normalized)

    # Collapse exaggerated letter stretches (e.g. "coooold" -> "coold")
    # while keeping normal double letters ("food", "good", "poor", "fee").
    normalized = _ELONGATION_RE.sub(r"\1\1", normalized)

    # Space-pad non-ASCII symbols/emojis so repeated emojis become separate tokens.
    normalized = _EMOJI_OR_SYMBOL_RE.sub(r" \1 ", normalized)

    # Keep ! and ? separated from words so exclamation intensity is preserved.
    normalized = _MULTI_PUNCT_RE.sub(r" \1 ", normalized)

    return _WHITESPACE_RE.sub(" ", normalized).strip()


def preprocess_batch(texts: list[str]) -> list[str]:
    """Apply preprocess_text to a list of review strings."""
    return [preprocess_text(t) for t in texts]
