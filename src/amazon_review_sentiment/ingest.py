"""Ingest raw Amazon Reviews TSV files and convert them to partitioned Parquet.

The TSV files are read in chunks, so a file never has to fit into memory. Each chunk is
checked by data quality rules; failing rows are counted and written to a quarantine file,
valid rows are appended to a Parquet dataset partitioned by product_category.

Input can be a local folder or an s3:// prefix (read with boto3).

    uv run python -m amazon_review_sentiment.ingest
    uv run python -m amazon_review_sentiment.ingest --raw-path s3://BUCKET/final-project/tsv/
    uv run python -m amazon_review_sentiment.ingest --athena     # register tables in Athena

With --athena the same conversion is done inside Athena (Lecture 11): the TSV files in S3 are
registered as dsoaws_final.amazon_reviews_tsv and copied with CTAS into the Parquet table
dsoaws_final.amazon_reviews_parquet, partitioned by product_category.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

from amazon_review_sentiment.config import load_config

COLUMNS = [
    "marketplace",
    "customer_id",
    "review_id",
    "product_id",
    "product_parent",
    "product_title",
    "product_category",
    "star_rating",
    "helpful_votes",
    "total_votes",
    "vine",
    "verified_purchase",
    "review_headline",
    "review_body",
    "review_date",
]

DTYPES = {c: "string" for c in COLUMNS}

SCHEMA = pa.schema(
    [
        ("marketplace", pa.string()),
        ("customer_id", pa.string()),
        ("review_id", pa.string()),
        ("product_id", pa.string()),
        ("product_parent", pa.string()),
        ("product_title", pa.string()),
        ("product_category", pa.string()),
        ("star_rating", pa.int8()),
        ("helpful_votes", pa.int32()),
        ("total_votes", pa.int32()),
        ("vine", pa.string()),
        ("verified_purchase", pa.string()),
        ("review_headline", pa.string()),
        ("review_body", pa.string()),
        ("review_date", pa.date32()),
    ]
)


# ---------------------------------------------------------------- input files (local or S3)
def list_input_files(raw_path: str) -> list[str]:
    """Return the *.tsv / *.tsv.gz files under a local folder or an s3:// prefix."""
    if raw_path.startswith("s3://"):
        import boto3

        bucket, _, prefix = raw_path[5:].partition("/")
        s3 = boto3.client("s3")
        keys: list[str] = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith((".tsv", ".tsv.gz")):
                    keys.append(f"s3://{bucket}/{obj['Key']}")
        return sorted(keys)
    root = Path(raw_path)
    return sorted(str(p) for p in root.glob("*.tsv*") if p.name.endswith((".tsv", ".tsv.gz")))


def _open(path: str):
    if path.startswith("s3://"):
        import boto3

        bucket, _, key = path[5:].partition("/")
        return boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"]
    return open(path, "rb")


def read_tsv_chunks(path: str, chunksize: int) -> Iterator[pd.DataFrame]:
    """Read one TSV file in chunks with every column as string (types are set after checks)."""
    with _open(path) as handle:
        reader = pd.read_csv(
            handle,
            sep="\t",
            dtype=DTYPES,
            chunksize=chunksize,
            quoting=csv.QUOTE_NONE,
            on_bad_lines="skip",
            compression="gzip" if path.endswith(".gz") else None,
            keep_default_na=False,
            na_values=[""],
        )
        yield from reader


# ---------------------------------------------------------------------- data quality checks
def _id_hashes(ids: pd.Series) -> pd.Series:
    """64-bit xxhash of each review_id (8 bytes per id instead of a Python string)."""
    h = xxhash.xxh64_intdigest
    return ids.fillna("").astype(str).map(lambda v: h(v.encode("utf-8")))


def quality_check(
    chunk: pd.DataFrame, seen_ids: set[int] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """Split a chunk into valid and rejected rows; return counts per rule.

    Rules (first failing rule wins): missing review_id, missing customer_id,
    invalid star_rating (not 1-5), empty review text (headline and body both empty),
    invalid review_date, negative vote counts, duplicate review_id.
    Duplicates are detected inside the chunk and, if `seen_ids` is given, against the
    review_ids of earlier chunks, kept as 64-bit hashes (the set is updated in place).
    """
    df = chunk.copy()
    id_hash = _id_hashes(df["review_id"]) if seen_ids is not None else None
    rating = pd.to_numeric(df["star_rating"], errors="coerce")
    date = pd.to_datetime(df["review_date"], errors="coerce", format="%Y-%m-%d")
    helpful = pd.to_numeric(df["helpful_votes"], errors="coerce").fillna(0)
    total = pd.to_numeric(df["total_votes"], errors="coerce").fillna(0)
    text_len = df["review_headline"].fillna("").str.len() + df["review_body"].fillna("").str.len()

    rules = [
        ("missing_review_id", df["review_id"].isna()),
        ("missing_customer_id", df["customer_id"].isna()),
        ("invalid_star_rating", ~rating.isin([1, 2, 3, 4, 5])),
        ("empty_text", text_len == 0),
        ("invalid_review_date", date.isna()),
        ("negative_votes", (helpful < 0) | (total < 0)),
        (
            "duplicate_review_id",
            df["review_id"].duplicated(keep="first")
            | (id_hash.isin(seen_ids) if seen_ids else False),
        ),
    ]
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for name, mask in rules:
        reason = reason.mask(reason.isna() & mask.fillna(False), name)
    rejected = df[reason.notna()].assign(reject_reason=reason[reason.notna()])
    valid = df[reason.isna()].copy()

    valid["star_rating"] = rating[reason.isna()].astype("int8")
    valid["helpful_votes"] = helpful[reason.isna()].astype("int32")
    valid["total_votes"] = total[reason.isna()].astype("int32")
    valid["review_date"] = date[reason.isna()].dt.date
    valid["product_category"] = valid["product_category"].fillna("Unknown")
    counts = Counter(rejected["reject_reason"].tolist())
    if seen_ids is not None:
        seen_ids.update(id_hash[reason.isna()].tolist())
    return valid, rejected, counts


# ------------------------------------------------------------------------- Parquet writing
def write_partitioned(valid: pd.DataFrame, out_dir: str) -> None:
    """Append valid rows to a Parquet dataset partitioned by product_category."""
    table = pa.Table.from_pandas(valid[COLUMNS], schema=SCHEMA, preserve_index=False)
    pq.write_to_dataset(table, root_path=out_dir, partition_cols=["product_category"])


def ingest(raw_path: str, out_dir: str, chunksize: int = 200_000) -> dict:
    """Run ingestion over all input files and return a data quality summary."""
    files = list_input_files(raw_path)
    if not files:
        raise FileNotFoundError(f"no *.tsv or *.tsv.gz files under {raw_path}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    quarantine = Path(out_dir).parent / "quarantine.tsv"
    if quarantine.exists():
        quarantine.unlink()

    summary = {"files": len(files), "rows_read": 0, "rows_valid": 0, "rejected": Counter()}
    seen_ids: set[int] = set()  # hashes of the review_ids already written
    for path in files:
        for chunk in read_tsv_chunks(path, chunksize):
            valid, rejected, counts = quality_check(chunk, seen_ids)
            summary["rows_read"] += len(chunk)
            summary["rows_valid"] += len(valid)
            summary["rejected"].update(counts)
            if len(valid):
                write_partitioned(valid, out_dir)
            if len(rejected):
                rejected.to_csv(
                    quarantine, sep="\t", index=False, mode="a", header=not quarantine.exists()
                )
    summary["rejected"] = dict(summary["rejected"])
    return summary


def register_athena(cfg: dict) -> list[str]:
    """Create the Athena database, TSV table and Parquet table (IF NOT EXISTS)."""
    import amazon_review_sentiment.connect as conn
    from amazon_review_sentiment.athena_sql import ddl

    a = cfg["aws"]
    statements = ddl(
        a["database"],
        a["tsv_table"],
        a["table"],
        f"s3://{a['bucket']}/{a['tsv_prefix']}",
        f"s3://{a['bucket']}/{a.get('parquet_prefix', 'parquet/')}",
    )
    for sql in statements:
        conn.execute_sql(sql)
    return statements


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--athena", action="store_true", help="register the tables in Athena")
    parser.add_argument("--raw-path", default=cfg["data"]["raw_path"])
    parser.add_argument("--out", default=cfg["data"]["processed_path"])
    parser.add_argument("--chunksize", type=int, default=cfg["data"]["chunksize"])
    args = parser.parse_args(argv)
    if args.athena:
        start = time.perf_counter()
        for sql in register_athena(cfg):
            print(sql.splitlines()[0], "... done")
        print(f"Athena tables ready in {time.perf_counter() - start:.0f} s")
        return
    summary = ingest(args.raw_path, args.out, args.chunksize)
    report = Path(cfg["paths"]["reports"]) / "data_quality.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
