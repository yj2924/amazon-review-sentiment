"""Cloud integration test: read TSV files from S3 (mocked with moto, no AWS account needed)."""

import boto3
import pyarrow.dataset as ds
from moto import mock_aws

from amazon_review_sentiment.ingest import ingest, list_input_files


@mock_aws
def test_ingest_from_s3(fixture_tsv, tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket="reviews-test")
    s3.upload_file(str(fixture_tsv), "reviews-test", "amazon-reviews/tsv/reviews_small.tsv")
    s3.put_object(Bucket="reviews-test", Key="amazon-reviews/tsv/README.txt", Body=b"not data")

    files = list_input_files("s3://reviews-test/amazon-reviews/tsv/")
    assert files == ["s3://reviews-test/amazon-reviews/tsv/reviews_small.tsv"]

    out = tmp_path / "processed"
    summary = ingest("s3://reviews-test/amazon-reviews/tsv/", str(out), chunksize=100)
    assert summary["rows_valid"] == 300
    assert ds.dataset(str(out), format="parquet").count_rows() == 300
