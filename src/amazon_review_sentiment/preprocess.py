"""Preprocessing functions.

For sentiment classification we deliberately avoid aggressive preprocessing: negations
("not", "never", "n't") and punctuation such as "!" carry sentiment, so they are kept.
"""

from __future__ import annotations

import html
import re

import pandas as pd

VALID_RATINGS = {1, 2, 3, 4, 5}

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SPACE_RE = re.compile(r"\s+")


def rating_to_label(rating: int | float) -> int:
    """Map a 1-5 star rating R to the 3-level label Y.

    Y = 0 if R in {1, 2}, Y = 1 if R = 3, Y = 2 if R in {4, 5}.
    """
    if pd.isna(rating):
        raise ValueError("rating is missing")
    r = int(rating)
    if r != rating or r not in VALID_RATINGS:
        raise ValueError(f"invalid star rating: {rating!r}")
    if r <= 2:
        return 0
    if r == 3:
        return 1
    return 2


def clean_text(text: object) -> str:
    """Light cleaning: unescape HTML, drop tags and URLs, lower-case, squeeze spaces.

    Negation words and punctuation are kept on purpose.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = _TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = s.lower()
    return _SPACE_RE.sub(" ", s).strip()


def combine_text(headline: object, body: object) -> str:
    """Join review_headline and review_body into one predictor string."""
    parts = [clean_text(headline), clean_text(body)]
    return " . ".join(p for p in parts if p)


def add_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 'text' predictor and the 3-level 'label' target to a reviews frame.

    Rows with an invalid rating or empty text are dropped.
    helpful_votes / total_votes are not used: they accumulate after a review is posted.
    """
    out = df.copy()
    ratings = pd.to_numeric(out["star_rating"], errors="coerce")
    out = out[ratings.isin(VALID_RATINGS)].copy()
    out["label"] = out["star_rating"].astype(int).map(rating_to_label)
    out["text"] = [
        combine_text(h, b) for h, b in zip(out["review_headline"], out["review_body"], strict=True)
    ]
    out = out[out["text"].str.len() > 0]
    return out.reset_index(drop=True)
