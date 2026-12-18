#!/usr/bin/env bash
# Whole ML pipeline (Lecture 22-23, section 15).
#   BACKEND=athena bash scripts/run_pipeline.sh   # Learner Lab: ingestion, EDA, sampling in Athena
#   bash scripts/run_pipeline.sh                  # local: same steps on local Parquet files
set -euo pipefail
BACKEND="${BACKEND:-local}"
export MLFLOW_DISABLE_AGENT_HINT=1

if [[ "$BACKEND" == "athena" ]]; then
  # Learner Lab: the data stay in S3; Athena does ingestion, EDA and sampling, and only the
  # hash sample is copied to the notebook.
  echo "Step 1: Register the TSV files in Athena and convert them to Parquet (CTAS)"
  uv run python -m amazon_review_sentiment.ingest --athena

  echo "Step 2: Exploratory data analysis in Athena (results in reports/athena)"
  uv run python -m amazon_review_sentiment.eda --backend athena

  echo "Step 3: Generate sample in Athena (hash sampling, labels, temporal split)"
  uv run python -m amazon_review_sentiment.sample --backend athena
  uv run python -m amazon_review_sentiment.eda --benchmark-sample
else
  echo "Step 1: Ingest data (TSV -> partitioned Parquet with data quality checks)"
  uv run python -m amazon_review_sentiment.ingest

  echo "Step 2: Exploratory data analysis"
  uv run python -m amazon_review_sentiment.eda

  echo "Step 3: Generate sample (hash sampling, labels, temporal split)"
  uv run python -m amazon_review_sentiment.sample
  uv run python -m amazon_review_sentiment.eda --benchmark-sample
fi

# Out-of-core online learning streams every review of the Parquet dataset (5 passes over
# about 20 million rows). It runs by default with the local backend; with the Athena backend
# the Parquet files are in S3 and it runs only with ONLINE=1.
ONLINE="${ONLINE:-$([[ "$BACKEND" == "athena" ]] && echo 0 || echo 1)}"
PARQUET="data/processed/reviews"
if [[ "$BACKEND" == "athena" ]]; then
  PARQUET="s3://${ARS_BUCKET}/final-project/parquet/"
fi

echo "Step 4: Train classical models (MLflow)"
uv run python -m amazon_review_sentiment.train
if [[ "$ONLINE" == "1" ]]; then
  uv run python -m amazon_review_sentiment.train_online --processed-path "$PARQUET"
fi
uv run python -m amazon_review_sentiment.imbalance

echo "Step 5: Evaluate models on the test split"
uv run python -m amazon_review_sentiment.evaluate --model logistic_regression --learning-curve
MODELS="dummy naive_bayes hashing_sgd lightgbm"
if [[ "$ONLINE" == "1" ]]; then MODELS="$MODELS online_sgd"; fi
for m in $MODELS; do
  uv run python -m amazon_review_sentiment.evaluate --model "$m"
done

echo "Step 6: Run tests"
uv run pytest -v

echo "***** Pipeline completed *****"
