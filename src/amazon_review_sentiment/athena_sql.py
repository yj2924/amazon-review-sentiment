"""SQL used on Amazon Athena (Lectures 10-11 and 22-24).

1. DDL: register the raw TSV files in S3 as dsoaws.amazon_reviews_tsv, then create the
   Parquet table dsoaws.amazon_reviews_parquet (partitioned by product_category) with CTAS.
2. EDA: the statistical questions of Lecture 22-23, section 7a, computed directly on S3.
3. Sampling: reproducible hash sample (xxhash64 of review_id), 3-level label and split.

The local implementation in eda.py / sample.py computes the same quantities from the
Parquet dataset; the hash used in sample.py is the same xxhash64, so both give the same
sample.
"""

from __future__ import annotations

TSV_COLUMNS = [
    ("marketplace", "string"),
    ("customer_id", "string"),
    ("review_id", "string"),
    ("product_id", "string"),
    ("product_parent", "string"),
    ("product_title", "string"),
    ("product_category", "string"),
    ("star_rating", "int"),
    ("helpful_votes", "int"),
    ("total_votes", "int"),
    ("vine", "string"),
    ("verified_purchase", "string"),
    ("review_headline", "string"),
    ("review_body", "string"),
    ("review_date", "string"),
]

HASH_REVIEW = "ABS(from_big_endian_64(xxhash64(to_utf8(CAST(review_id AS VARCHAR)))))"
HASH_CUSTOMER = "ABS(from_big_endian_64(xxhash64(to_utf8(CAST(customer_id AS VARCHAR)))))"


def ddl(database: str, tsv_table: str, table: str, tsv_location: str, parquet_location: str):
    """CREATE DATABASE, TSV external table and Parquet CTAS (as in Lecture 11)."""
    cols = ",\n    ".join(f"{c} {t}" for c, t in TSV_COLUMNS)
    return [
        f"CREATE DATABASE IF NOT EXISTS {database}",
        f"""CREATE EXTERNAL TABLE IF NOT EXISTS {database}.{tsv_table} (
    {cols}
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY '\\t'
LINES TERMINATED BY '\\n'
LOCATION '{tsv_location}'
TBLPROPERTIES ('compressionType'='gzip', 'skip.header.line.count'='1')""",
        f"""CREATE TABLE IF NOT EXISTS {database}.{table}
WITH (format = 'PARQUET',
      external_location = '{parquet_location}',
      partitioned_by = ARRAY['product_category']) AS
SELECT marketplace, customer_id, review_id, product_id, product_parent, product_title,
       star_rating, helpful_votes, total_votes, vine, verified_purchase,
       review_headline, review_body,
       CAST(YEAR(DATE(review_date)) AS INTEGER) AS year,
       DATE(review_date) AS review_date,
       product_category
FROM {database}.{tsv_table}""",
    ]


def eda_queries(table: str) -> dict[str, str]:
    """EDA questions of Lecture 22-23 (7a) as Athena SQL; name -> query."""
    return {
        "dataset_summary": f"""
SELECT COUNT(*) AS n_reviews,
       APPROX_DISTINCT(review_id) AS n_unique_reviews,
       APPROX_DISTINCT(customer_id) AS n_customers,
       APPROX_DISTINCT(product_id) AS n_products,
       APPROX_DISTINCT(product_parent) AS n_product_families,
       COUNT(DISTINCT product_category) AS n_categories,
       MIN(review_date) AS first_date,
       MAX(review_date) AS last_date
FROM {table}""",
        "cardinality_comparison": f"""
SELECT product_category,
       COUNT(DISTINCT customer_id) AS exact_customers,
       APPROX_DISTINCT(customer_id) AS approx_customers,
       COUNT(DISTINCT product_id) AS exact_products,
       APPROX_DISTINCT(product_id) AS approx_products
FROM {table}
GROUP BY product_category
ORDER BY product_category""",
        "rating_distribution": f"""
SELECT star_rating, COUNT(*) AS n
FROM {table}
WHERE star_rating BETWEEN 1 AND 5
GROUP BY star_rating
ORDER BY star_rating""",
        "category_ratings": f"""
SELECT product_category,
       COUNT(*) AS n_reviews,
       AVG(star_rating) AS mean_rating,
       STDDEV(star_rating) AS sd_rating,
       AVG(CASE WHEN star_rating <= 2 THEN 1.0 ELSE 0.0 END) AS negative_rate,
       AVG(CASE WHEN star_rating = 3 THEN 1.0 ELSE 0.0 END) AS neutral_rate
FROM {table}
WHERE star_rating BETWEEN 1 AND 5
GROUP BY product_category
ORDER BY n_reviews DESC""",
        "category_rating_counts": f"""
SELECT product_category, star_rating, COUNT(*) AS n
FROM {table}
WHERE star_rating BETWEEN 1 AND 5
GROUP BY product_category, star_rating
ORDER BY product_category, star_rating""",
        "length_words_hist": f"""
SELECT CASE WHEN wc < 10 THEN 0 WHEN wc < 25 THEN 1 WHEN wc < 50 THEN 2
            WHEN wc < 100 THEN 3 WHEN wc < 200 THEN 4 WHEN wc < 400 THEN 5
            WHEN wc < 800 THEN 6 WHEN wc < 1600 THEN 7 WHEN wc < 3200 THEN 8 ELSE 9 END AS bin,
       COUNT(*) AS n
FROM (SELECT CARDINALITY(FILTER(REGEXP_SPLIT(TRIM(COALESCE(review_body, '')), '\\s+'),
                                x -> x <> '')) AS wc
      FROM {table})
GROUP BY 1
ORDER BY 1""",
        "verified_purchase": f"""
SELECT verified_purchase,
       COUNT(*) AS n_reviews,
       AVG(star_rating) AS mean_rating,
       AVG(CASE WHEN star_rating >= 4 THEN 1.0 ELSE 0.0 END) AS positive_rate
FROM {table}
GROUP BY verified_purchase
ORDER BY verified_purchase""",
        "purchase_vine": f"""
SELECT verified_purchase,
       vine,
       COUNT(*) AS n_reviews,
       AVG(star_rating) AS mean_rating,
       AVG(CASE WHEN star_rating <= 2 THEN 1.0 ELSE 0.0 END) AS negative_rate
FROM {table}
WHERE star_rating BETWEEN 1 AND 5
GROUP BY verified_purchase, vine
ORDER BY n_reviews DESC""",
        "yearly_labels": f"""
SELECT YEAR(review_date) AS year,
       COUNT(*) AS n_reviews,
       AVG(CASE WHEN star_rating <= 2 THEN 1.0 ELSE 0.0 END) AS negative_share,
       AVG(CASE WHEN star_rating = 3 THEN 1.0 ELSE 0.0 END) AS neutral_share,
       AVG(CASE WHEN star_rating >= 4 THEN 1.0 ELSE 0.0 END) AS positive_share
FROM {table}
WHERE review_date IS NOT NULL AND star_rating BETWEEN 1 AND 5
GROUP BY 1
ORDER BY 1""",
        "missing_data": f"""
SELECT COUNT(*) AS n,
       AVG(CASE WHEN review_headline IS NULL OR review_headline = '' THEN 1.0 ELSE 0.0 END)
           AS missing_headline,
       AVG(CASE WHEN review_body IS NULL OR review_body = '' THEN 1.0 ELSE 0.0 END)
           AS missing_body,
       AVG(CASE WHEN review_date IS NULL THEN 1.0 ELSE 0.0 END) AS missing_date,
       AVG(CASE WHEN star_rating IS NULL THEN 1.0 ELSE 0.0 END) AS missing_rating
FROM {table}""",
        "duplicates": f"""
SELECT COUNT(*) - COUNT(DISTINCT review_id) AS duplicate_review_ids,
       COUNT(*) - COUNT(DISTINCT xxhash64(to_utf8(CONCAT(COALESCE(review_headline, ''),
                                                       chr(31),
                                                       COALESCE(review_body, '')))))
           AS duplicate_texts
FROM {table}""",
        "review_lengths": f"""
SELECT star_rating,
       AVG(LENGTH(review_body)) AS mean_length,
       APPROX_PERCENTILE(LENGTH(review_body), 0.25) AS q25,
       APPROX_PERCENTILE(LENGTH(review_body), 0.50) AS median_length,
       APPROX_PERCENTILE(LENGTH(review_body), 0.75) AS q75,
       APPROX_PERCENTILE(LENGTH(review_body), 0.95) AS q95
FROM {table}
WHERE review_body IS NOT NULL
GROUP BY star_rating
ORDER BY star_rating""",
        "monthly_trends": f"""
SELECT DATE_TRUNC('month', review_date) AS month,
       COUNT(*) AS n_reviews,
       AVG(star_rating) AS mean_rating,
       AVG(CASE WHEN star_rating <= 2 THEN 1.0 ELSE 0.0 END) AS negative_rate
FROM {table}
WHERE review_date IS NOT NULL AND star_rating BETWEEN 1 AND 5
GROUP BY 1
ORDER BY 1""",
        "customer_activity": f"""
SELECT reviews_per_customer, COUNT(*) AS customers
FROM (SELECT customer_id, COUNT(*) AS reviews_per_customer
      FROM {table} GROUP BY customer_id)
GROUP BY reviews_per_customer
ORDER BY reviews_per_customer""",
        "product_popularity": f"""
SELECT product_category, product_id, COUNT(*) AS n_reviews
FROM {table}
GROUP BY product_category, product_id
ORDER BY n_reviews DESC
LIMIT 20""",
        "helpfulness": f"""
SELECT AVG(CASE WHEN total_votes > 0 THEN 1.0 ELSE 0.0 END) AS share_with_votes,
       SUM(helpful_votes) * 1.0 / NULLIF(SUM(total_votes), 0) AS helpful_vote_ratio
FROM {table}""",
        "helpfulness_by_rating": f"""
SELECT star_rating,
       COUNT(*) AS n_reviews,
       AVG(helpful_votes * 1.0 / total_votes) AS mean_helpful_ratio,
       SUM(helpful_votes) * 1.0 / SUM(total_votes) AS pooled_ratio
FROM {table}
WHERE total_votes > 0 AND helpful_votes BETWEEN 0 AND total_votes
  AND star_rating BETWEEN 1 AND 5
GROUP BY star_rating
ORDER BY star_rating""",
    }


def sample_query(
    table: str,
    fraction: float,
    split_mode: str = "temporal",
    train_end: str = "2014-01-01",
    validation_end: str = "2015-01-01",
) -> str:
    """Hash sample of about `fraction` of reviews with label and split (Lecture 22-23, 9)."""
    keep = round(fraction * 10_000)
    if split_mode == "temporal":
        split = f"""CASE WHEN review_date < DATE '{train_end}' THEN 'train'
            WHEN review_date < DATE '{validation_end}' THEN 'validation'
            ELSE 'test' END"""
    elif split_mode == "customer":
        split = f"""CASE WHEN {HASH_CUSTOMER} % 100 < 80 THEN 'train'
            WHEN {HASH_CUSTOMER} % 100 < 90 THEN 'validation'
            ELSE 'test' END"""
    else:
        raise ValueError(f"unknown split mode: {split_mode}")
    return f"""
WITH sampled AS (
    SELECT review_id, customer_id, product_id, product_category, star_rating,
           verified_purchase, review_date,
           COALESCE(review_headline, '') AS review_headline,
           COALESCE(review_body, '') AS review_body,
           CASE WHEN star_rating <= 2 THEN 0 WHEN star_rating = 3 THEN 1 ELSE 2 END AS label
    FROM {table}
    WHERE star_rating BETWEEN 1 AND 5
      AND review_id IS NOT NULL
      AND review_date IS NOT NULL
      AND LENGTH(TRIM(COALESCE(review_body, ''))) > 0
      AND {HASH_REVIEW} % 10000 < {keep}
),
dedup AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY review_id ORDER BY review_date DESC) AS rn
    FROM sampled
)
SELECT review_id, customer_id, product_id, product_category, star_rating, verified_purchase,
       review_date, review_headline, review_body, label,
       {split} AS split
FROM dedup
WHERE rn = 1"""
