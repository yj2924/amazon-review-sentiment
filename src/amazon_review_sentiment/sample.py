"""Reproducible hash sampling, 3-level labels and train / validation / test split.

Python version of the Athena query of Lecture 22-23 (section 9):

    WHERE ABS(from_big_endian_64(xxhash64(to_utf8(CAST(review_id AS VARCHAR))))) % 10000 < k

keeps about k / 10000 of the reviews. The same xxhash64 is used here, so the local and the
Athena sample contain exactly the same reviews. Hashing gives a reproducible sample without
sorting or shuffling the whole dataset.

Split (configs/config.yaml, split.mode):
  temporal  train before split.train_end, validation before split.validation_end, test after
            (the model is evaluated on reviews written later than the ones it learned from)
  customer  hash of customer_id: 80% / 10% / 10% of customers, so one customer's reviews
            never appear in two partitions

    uv run python -m amazon_review_sentiment.sample                    # local Parquet
    uv run python -m amazon_review_sentiment.sample --backend athena   # Athena on S3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import xxhash

from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.preprocess import add_model_columns

KEEP = [
    "review_id",
    "customer_id",
    "product_id",
    "product_category",
    "star_rating",
    "verified_purchase",
    "review_headline",
    "review_body",
    "review_date",
]


def athena_hash(value: object) -> int:
    """ABS(from_big_endian_64(xxhash64(to_utf8(value)))) exactly as computed by Athena."""
    digest = xxhash.xxh64(str(value).encode("utf-8")).digest()
    return abs(int.from_bytes(digest, "big", signed=True))


def in_sample(review_id: object, fraction: float) -> bool:
    """True for about `fraction` of reviews, always the same reviews."""
    return athena_hash(review_id) % 10_000 < round(fraction * 10_000)


def customer_split(customer_id: object, train: float = 0.8, validation: float = 0.1) -> str:
    """Customer-level split from the hash of customer_id."""
    b = athena_hash(customer_id) % 100
    if b < round(train * 100):
        return "train"
    if b < round((train + validation) * 100):
        return "validation"
    return "test"


def temporal_split(dates: pd.Series, train_end: str, validation_end: str) -> pd.Series:
    """'train' before train_end, 'validation' before validation_end, 'test' after."""
    d = pd.to_datetime(dates)
    out = pd.Series("test", index=dates.index)
    out[d < pd.Timestamp(validation_end)] = "validation"
    out[d < pd.Timestamp(train_end)] = "train"
    return out


def assign_split(sample: pd.DataFrame, cfg_split: dict, mode: str | None = None) -> pd.Series:
    mode = mode or cfg_split["mode"]
    if mode == "temporal":
        return temporal_split(
            sample["review_date"], cfg_split["train_end"], cfg_split["validation_end"]
        )
    if mode == "customer":
        return sample["customer_id"].map(
            lambda c: customer_split(c, cfg_split["train"], cfg_split["validation"])
        )
    raise ValueError(f"unknown split mode: {mode}")


def canonical(sample: pd.DataFrame) -> pd.DataFrame:
    """Same columns and row order (by review_id) whether the sample comes from Athena or not,
    so that every model sees exactly the same training data on both backends."""
    cols = [c for c in KEEP if c in sample.columns] + ["label", "text", "split"]
    return sample[cols].sort_values("review_id", kind="stable").reset_index(drop=True)


def build_sample(
    processed_path: str,
    cfg: dict,
    fraction: float | None = None,
    split_mode: str | None = None,
    batch_size: int = 200_000,
) -> pd.DataFrame:
    """Scan the Parquet dataset in batches, keep the hash sample, add label, text and split."""
    fraction = cfg["data"]["sample_fraction"] if fraction is None else fraction
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    parts = []
    for batch in dataset.to_batches(columns=KEEP, batch_size=batch_size):
        df = batch.to_pandas()
        body = df["review_body"].fillna("").str.strip()
        keep = df["review_id"].map(lambda r: in_sample(r, fraction)) & (body.str.len() > 0)
        if keep.any():
            parts.append(df[keep])
    if not parts:
        raise ValueError("sample is empty: increase sample_fraction")
    sample = pd.concat(parts, ignore_index=True).drop_duplicates("review_id")
    sample["product_category"] = sample["product_category"].astype(str)
    sample = add_model_columns(sample)
    sample["split"] = assign_split(sample, cfg["split"], split_mode)
    return canonical(sample)


def build_sample_athena(cfg: dict, fraction: float | None = None, split_mode: str | None = None):
    """Same sample computed in Athena (Learner Lab) with the SQL of athena_sql.sample_query."""
    import amazon_review_sentiment.connect as conn
    from amazon_review_sentiment.athena_sql import sample_query

    s = cfg["split"]
    sql = sample_query(
        conn.TABLE,
        cfg["data"]["sample_fraction"] if fraction is None else fraction,
        split_mode or s["mode"],
        s["train_end"],
        s["validation_end"],
    )
    df = conn.query(sql)
    df["product_category"] = df["product_category"].astype(str)
    df = add_model_columns(df.drop(columns=["label"]))
    df["split"] = assign_split(df, s, split_mode)
    return canonical(df)


def summarize(sample: pd.DataFrame) -> dict:
    """Rows, label shares (class imbalance) and date range per split."""
    out = {}
    for split, g in sample.groupby("split"):
        shares = g["label"].value_counts(normalize=True).sort_index()
        out[split] = {
            "rows": int(len(g)),
            "label_share": {int(k): round(float(v), 4) for k, v in shares.items()},
            "date_min": str(pd.to_datetime(g["review_date"]).min().date()),
            "date_max": str(pd.to_datetime(g["review_date"]).max().date()),
            "categories": {k: int(v) for k, v in g["product_category"].value_counts().items()},
        }
    return out


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Hash sampling, labels and split")
    parser.add_argument("--backend", choices=["local", "athena"], default="local")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    parser.add_argument("--fraction", type=float, default=cfg["data"]["sample_fraction"])
    parser.add_argument("--split-mode", choices=["temporal", "customer"], default=None)
    parser.add_argument("--out", default=cfg["data"]["sample_path"])
    args = parser.parse_args(argv)
    if args.backend == "athena":
        sample = build_sample_athena(cfg, args.fraction, args.split_mode)
    else:
        sample = build_sample(args.processed_path, cfg, args.fraction, args.split_mode)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.out, index=False)
    summary = summarize(sample)
    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "sample_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
