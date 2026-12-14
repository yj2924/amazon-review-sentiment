.PHONY: setup download ingest athena-tables eda athena-eda sample train online \
	transformer evaluate test lint format mlflow pipeline

MODEL ?= logistic_regression

setup:
	uv sync --locked

download:
	bash scripts/download_data.sh

ingest:
	uv run python -m amazon_review_sentiment.ingest

athena-tables:
	uv run python -m amazon_review_sentiment.ingest --athena

eda:
	uv run python -m amazon_review_sentiment.eda --benchmark

athena-eda:
	uv run python -m amazon_review_sentiment.eda --backend athena

sample:
	uv run python -m amazon_review_sentiment.sample

train:
	uv run python -m amazon_review_sentiment.train

online:
	uv run python -m amazon_review_sentiment.train_online

transformer:
	uv sync --extra deep-learning
	uv run python -m amazon_review_sentiment.train_transformer

evaluate:
	uv run python -m amazon_review_sentiment.evaluate --model $(MODEL)

test:
	uv run pytest -v --cov=amazon_review_sentiment

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 \
		--allowed-hosts "*" --cors-allowed-origins "*"

pipeline:
	bash scripts/run_pipeline.sh
