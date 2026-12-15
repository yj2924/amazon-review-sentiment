#!/usr/bin/env bash
# Whole ML pipeline (Lecture 22-23, section 15).
#   bash scripts/run_pipeline.sh              # local Parquet backend
#   BACKEND=athena bash scripts/run_pipeline.sh   # EDA and sampling in Athena (Learner Lab)
set -euo pipefail
BACKEND="${BACKEND:-local}"
export MLFLOW_DISABLE_AGENT_HINT=1

echo "Step 1: Ingest data (TSV -> partitioned Parquet with data quality checks)"
uv run python -m amazon_review_sentiment.ingest

echo "Step 2: Exploratory data analysis"
uv run python -m amazon_review_sentiment.eda --benchmark
if [[ "$BACKEND" == "athena" ]]; then
  uv run python -m amazon_review_sentiment.eda --backend athena
fi

echo "Step 3: Generate sample (hash sampling, labels, temporal split)"
uv run python -m amazon_review_sentiment.sample --backend "$BACKEND"

echo "Step 4: Train classical models (MLflow)"
uv run python -m amazon_review_sentiment.train
uv run python -m amazon_review_sentiment.train_online
uv run python -m amazon_review_sentiment.imbalance

echo "Step 5: Evaluate models on the test split"
uv run python -m amazon_review_sentiment.evaluate --model logistic_regression --learning-curve
for m in dummy naive_bayes hashing_sgd lightgbm online_sgd; do
  uv run python -m amazon_review_sentiment.evaluate --model "$m"
done

echo "Step 6: Run tests"
uv run pytest -v

echo "***** Pipeline completed *****"
