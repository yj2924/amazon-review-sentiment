"""End-to-end test: the complete pipeline on the 300-row fixture.

Covers TSV ingestion, Parquet conversion, EDA, sampling, model training, evaluation and
prediction (shape and probability normalization), plus a simple regression check that the
text models beat the majority-class baseline.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from amazon_review_sentiment.eda import make_figures, run_eda
from amazon_review_sentiment.evaluate import evaluate
from amazon_review_sentiment.ingest import ingest
from amazon_review_sentiment.predict import load_model, predict_texts
from amazon_review_sentiment.sample import build_sample, summarize
from amazon_review_sentiment.train import MODEL_NAMES, train_models
from amazon_review_sentiment.train_online import train_online


@pytest.fixture
def pipeline(small_cfg):
    cfg = small_cfg
    summary = ingest(cfg["data"]["raw_path"], cfg["data"]["processed_path"], 1000)
    sample = build_sample(cfg["data"]["processed_path"], cfg, fraction=1.0)
    return cfg, summary, sample


def test_ingest_writes_partitioned_parquet(pipeline):
    cfg, summary, _ = pipeline
    assert summary["rows_read"] == 305
    assert summary["rows_valid"] == 300
    assert sum(summary["rejected"].values()) == 5
    parts = {p.name for p in Path(cfg["data"]["processed_path"]).iterdir()}
    assert parts == {
        "product_category=Digital_Software",
        "product_category=Digital_Video_Games",
        "product_category=Gift%20Card",  # pyarrow URI-encodes partition values
    }
    assert ds.dataset(cfg["data"]["processed_path"], format="parquet").count_rows() == 300


def test_eda_on_parquet(pipeline):
    cfg, _, _ = pipeline
    stats = run_eda(cfg["data"]["processed_path"], batch_size=64)
    assert stats["n_reviews"] == 300
    assert sum(stats["rating_distribution"].values()) == 300
    assert abs(stats["unique_customers_hll"] - stats["unique_customers_exact"]) <= 6
    assert stats["duplicate_review_ids"] == 0
    assert 0 <= stats["cramers_v_verified_rating"] <= 1
    assert set(stats["category_stats"]) == {"Digital_Software", "Digital_Video_Games", "Gift Card"}
    assert stats["customer_activity"]["max_reviews_one_customer"] >= 1
    assert sum(r["n_reviews"] for r in stats["purchase_vine"]) == 300
    assert sum(v["n"] for v in stats["yearly_label_share"].values()) == 300
    per_cat = stats["customers_by_category_exact_vs_hll"]
    assert all(v["relative_error"] < 0.1 for v in per_cat.values())
    for h in stats["helpfulness"]["by_star_rating"].values():
        assert 0 <= h["pooled_ratio"] <= 1
    assert len(make_figures(stats, cfg["paths"]["figures"])) == 4


def test_sample_temporal_split_and_labels(pipeline):
    cfg, _, sample = pipeline
    assert set(sample["split"]) == {"train", "validation", "test"}
    assert set(sample["label"]) == {0, 1, 2}
    dates = pd.to_datetime(sample["review_date"])
    assert dates[sample["split"] == "train"].max() < pd.Timestamp("2014-01-01")
    assert dates[sample["split"] == "test"].min() >= pd.Timestamp("2015-01-01")
    assert set(summarize(sample)) == {"train", "validation", "test"}


def test_customer_split_keeps_customers_together(small_cfg):
    cfg = small_cfg
    ingest(cfg["data"]["raw_path"], cfg["data"]["processed_path"], 1000)
    sample = build_sample(cfg["data"]["processed_path"], cfg, 1.0, split_mode="customer")
    assert (sample.groupby("customer_id")["split"].nunique() == 1).all()


def test_train_evaluate_predict(pipeline):
    cfg, _, sample = pipeline
    results = train_models(sample, cfg, MODEL_NAMES, use_mlflow=False)
    assert set(results) == set(MODEL_NAMES)
    assert results["logistic_regression"]["val_macro_f1"] > results["dummy"]["val_macro_f1"] + 0.2

    report = evaluate("logistic_regression", sample, cfg, with_learning_curve=True)
    assert 0 <= report["macro_f1"] <= 1
    lo, hi = report["macro_f1_ci95_cluster_bootstrap"]
    assert lo <= hi
    assert np.array(report["confusion_matrix"]).sum() == report["n_test"]
    assert -1 <= report["quadratic_kappa"] <= 1
    assert set(report["macro_f1_by_category"]) <= {
        "Digital_Software",
        "Digital_Video_Games",
        "Gift Card",
    }
    assert Path(cfg["paths"]["figures"], "logistic_regression_confusion.png").exists()
    saved = json.loads(
        Path(cfg["paths"]["reports"], "logistic_regression_test_metrics.json").read_text()
    )
    assert saved["model"] == "logistic_regression"
    assert (Path(cfg["paths"]["reports"]) / "logistic_regression_test_metrics.json").exists()

    model = load_model("logistic_regression", cfg["paths"]["models"])
    preds = predict_texts(
        model, ["Terrible, the code did not work, waste of money!", "Great game, love it"]
    )
    assert len(preds) == 2
    for p in preds:
        assert p["probability_sum"] == pytest.approx(1.0)
    assert preds[0]["sentiment"] == "negative"
    assert preds[1]["sentiment"] == "positive"


def test_mlflow_logging(pipeline):
    cfg, _, sample = pipeline
    train_models(sample, cfg, ["dummy"], use_mlflow=True)
    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment_name"]])
    assert isinstance(runs, pd.DataFrame) and len(runs) >= 1


def test_online_training_and_evaluation(pipeline):
    cfg, _, sample = pipeline
    out = train_online(cfg["data"]["processed_path"], cfg)
    assert out["train_rows_processed"] > 0
    assert out["val_macro_f1"] is not None
    report = evaluate("online_sgd", sample, cfg)
    assert report["n_test"] == int((sample["split"] == "test").sum())


def test_ingest_reads_gzip_tsv(tmp_path):
    """The Learner Lab files are amazon_reviews_us_*_v1_00.tsv.gz (Hw3)."""
    import gzip
    import shutil

    raw = tmp_path / "raw"
    raw.mkdir()
    src = Path(__file__).resolve().parents[1] / "fixtures" / "reviews_small.tsv"
    with (
        open(src, "rb") as f_in,
        gzip.open(raw / "amazon_reviews_us_Gift_Card_v1_00.tsv.gz", "wb") as f_out,
    ):
        shutil.copyfileobj(f_in, f_out)
    summary = ingest(str(raw), str(tmp_path / "processed"), 1000)
    assert summary["rows_read"] == 305 and summary["rows_valid"] == 300
