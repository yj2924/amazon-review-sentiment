"""Shared test fixtures: a small configuration that writes everything into a temp folder."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from amazon_review_sentiment.config import load_config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_tsv() -> Path:
    return FIXTURES / "reviews_small.tsv"


@pytest.fixture
def small_cfg(tmp_path: Path) -> dict:
    """Project config scaled down for a 300-row fixture (no MLflow server needed)."""
    cfg = copy.deepcopy(load_config())
    cfg["tfidf"].update({"min_df": 1, "max_df": 1.0, "max_features": 2000})
    cfg["lightgbm"].update({"svd_components": 20, "n_estimators": 40, "num_leaves": 15})
    cfg["online"].update({"n_features": 2**12, "batch_size": 100, "epochs": 2})
    cfg["data"].update(
        {
            "raw_path": str(FIXTURES),
            "processed_path": str(tmp_path / "processed" / "reviews"),
            "sample_path": str(tmp_path / "samples" / "reviews.parquet"),
            "sample_fraction": 1.0,
            "chunksize": 1000,
        }
    )
    cfg["paths"].update(
        {
            "models": str(tmp_path / "models"),
            "reports": str(tmp_path / "reports"),
            "figures": str(tmp_path / "reports" / "figures"),
        }
    )
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    return cfg
