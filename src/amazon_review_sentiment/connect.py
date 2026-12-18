"""Connection to Amazon Athena (AWS Academy Learner Lab), as in the lecture notebook.

The TSV files of the four product categories are in S3 (prefix final-project/tsv/) and are
registered in Athena as dsoaws_final.amazon_reviews_tsv; a Parquet version partitioned by
product_category is created with CTAS (dsoaws_final.amazon_reviews_parquet, see
athena_sql.ddl). This module runs SQL on that table and returns pandas data frames through
awswrangler.

    export ARS_BUCKET=<your bucket>
    import amazon_review_sentiment.connect as conn
    df = conn.query("SELECT COUNT(*) AS n FROM dsoaws_final.amazon_reviews_parquet")
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from amazon_review_sentiment.config import load_config

CFG = load_config()
REGION = CFG["aws"]["region"]
BUCKET = CFG["aws"]["bucket"]
DATABASE = CFG["aws"]["database"]
TABLE = f"{CFG['aws']['database']}.{CFG['aws']['table']}"
TSV_TABLE = f"{CFG['aws']['database']}.{CFG['aws']['tsv_table']}"
S3_OUTPUT = CFG["aws"]["athena_output"]


@lru_cache(maxsize=1)
def session():
    """boto3 session in the lab region (credentials come from the LabRole of the instance)."""
    import boto3

    return boto3.Session(region_name=REGION)


def execute_sql(sql: str, database: str | None = None) -> dict:
    """Run a statement that returns no rows (DDL, CTAS, MSCK) and wait for it."""
    import awswrangler as wr

    config = {"QueryString": sql, "ResultConfiguration": {"OutputLocation": S3_OUTPUT}}
    if database is not None:
        config["QueryExecutionContext"] = {"Database": database}
    query_id = session().client("athena").start_query_execution(**config)["QueryExecutionId"]
    return wr.athena.wait_query(query_execution_id=query_id, boto3_session=session())


def query(sql: str, database: str = DATABASE) -> pd.DataFrame:
    """Run a SELECT in Athena and return the result as a pandas DataFrame."""
    import awswrangler as wr

    return wr.athena.read_sql_query(
        sql=sql,
        database=database,
        s3_output=S3_OUTPUT,
        boto3_session=session(),
        ctas_approach=False,
        athena_cache_settings={"max_cache_seconds": 0},
    )
