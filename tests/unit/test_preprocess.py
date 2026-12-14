import pandas as pd
import pytest

from amazon_review_sentiment.preprocess import (
    add_model_columns,
    clean_text,
    combine_text,
    rating_to_label,
)


@pytest.mark.parametrize(("rating", "label"), [(1, 0), (2, 0), (3, 1), (4, 2), (5, 2), (4.0, 2)])
def test_rating_to_label(rating, label):
    assert rating_to_label(rating) == label


@pytest.mark.parametrize("rating", [0, 6, -1, 3.5, float("nan")])
def test_rating_to_label_rejects_invalid(rating):
    with pytest.raises(ValueError):
        rating_to_label(rating)


def test_clean_text_keeps_negation_and_punctuation():
    assert clean_text("This product is NOT good!") == "this product is not good!"
    assert "n't" in clean_text("I didn't like it")


def test_clean_text_removes_html_urls_and_extra_spaces():
    raw = "Great&nbsp;item<br />see   https://example.com/x &amp; more"
    assert clean_text(raw) == "great item see & more"


@pytest.mark.parametrize("value", [None, float("nan")])
def test_clean_text_missing(value):
    assert clean_text(value) == ""


def test_combine_text_skips_empty_parts():
    assert combine_text("Nice", None) == "nice"
    assert combine_text("Nice", "works well") == "nice . works well"


def test_add_model_columns_drops_invalid_rows():
    df = pd.DataFrame(
        {
            "star_rating": [5, 3, 1, 9, 4],
            "review_headline": ["Good", "Ok", "Bad", "x", None],
            "review_body": ["works", "fine", "broke", "y", None],
        }
    )
    out = add_model_columns(df)
    assert out["label"].tolist() == [2, 1, 0]
    assert out["text"].iloc[0] == "good . works"
