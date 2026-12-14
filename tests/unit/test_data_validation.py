"""Data validation tests: schema, missing values and invalid ratings."""

import pandas as pd

from amazon_review_sentiment.ingest import COLUMNS, quality_check, read_tsv_chunks


def _row(**overrides):
    base = {c: "x" for c in COLUMNS}
    base.update(
        {
            "customer_id": "C1",
            "review_id": "R1",
            "star_rating": "5",
            "helpful_votes": "1",
            "total_votes": "2",
            "review_headline": "Good",
            "review_body": "works",
            "review_date": "2014-05-01",
            "product_category": "Toys",
        }
    )
    base.update(overrides)
    return base


def test_fixture_has_expected_schema(fixture_tsv):
    chunk = next(read_tsv_chunks(str(fixture_tsv), chunksize=50))
    assert list(chunk.columns) == COLUMNS


def test_quality_check_rules():
    df = pd.DataFrame(
        [
            _row(),
            _row(review_id=None),
            _row(review_id="R3", star_rating="7"),
            _row(review_id="R4", review_headline=None, review_body=None),
            _row(review_id="R5", review_date="2014-13-45"),
            _row(review_id="R6", helpful_votes="-1"),
            _row(),  # duplicate of R1
        ]
    )
    valid, rejected, counts = quality_check(df)
    assert valid["review_id"].tolist() == ["R1"]
    assert counts == {
        "missing_review_id": 1,
        "invalid_star_rating": 1,
        "empty_text": 1,
        "invalid_review_date": 1,
        "negative_votes": 1,
        "duplicate_review_id": 1,
    }
    assert str(valid["star_rating"].dtype) == "int8"
