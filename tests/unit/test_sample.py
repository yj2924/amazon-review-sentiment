import pandas as pd
import xxhash

from amazon_review_sentiment.athena_sql import sample_query
from amazon_review_sentiment.sample import (
    athena_hash,
    customer_split,
    in_sample,
    temporal_split,
)


def test_athena_hash_matches_signed_big_endian_xxhash64():
    # Athena: ABS(from_big_endian_64(xxhash64(to_utf8('R1'))))
    raw = xxhash.xxh64(b"R1").intdigest()
    signed = raw - 2**64 if raw >= 2**63 else raw
    assert athena_hash("R1") == abs(signed)
    assert athena_hash("R1") == athena_hash("R1")


def test_hash_sample_is_reproducible_and_close_to_fraction():
    ids = [f"R{i:08d}" for i in range(50_000)]
    first = [in_sample(r, 0.01) for r in ids]
    assert first == [in_sample(r, 0.01) for r in ids]
    assert 0.008 < sum(first) / len(ids) < 0.012
    assert all(in_sample(r, 1.0) for r in ids[:100])


def test_customer_split_proportions_and_stability():
    splits = pd.Series([customer_split(f"C{i}") for i in range(30_000)])
    share = splits.value_counts(normalize=True)
    assert abs(share["train"] - 0.8) < 0.02
    assert abs(share["validation"] - 0.1) < 0.02
    assert len({customer_split("C123") for _ in range(5)}) == 1


def test_temporal_split_boundaries():
    dates = pd.Series(pd.to_datetime(["2013-12-31", "2014-01-01", "2014-12-31", "2015-01-01"]))
    assert temporal_split(dates, "2014-01-01", "2015-01-01").tolist() == [
        "train",
        "validation",
        "validation",
        "test",
    ]


def test_sample_query_matches_python_sampling_rule():
    sql = sample_query("dsoaws.amazon_reviews_parquet", 0.5)
    assert "% 10000 < 5000" in sql
    assert "xxhash64(to_utf8(CAST(review_id AS VARCHAR)))" in sql
    assert "DATE '2014-01-01'" in sql and "DATE '2015-01-01'" in sql
    assert "WHEN star_rating <= 2 THEN 0 WHEN star_rating = 3 THEN 1 ELSE 2" in sql
    customer = sample_query("t", 0.01, "customer")
    assert "% 10000 < 100" in customer and "customer_id" in customer
