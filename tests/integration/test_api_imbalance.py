"""Integration tests: FastAPI prediction service, class-imbalance strategies, and a
regression test that guards against performance degradation (Lecture 22-23, 13a)."""

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.imbalance import STRATEGIES, compare_strategies, downsample_balanced

X = [
    "bad terrible product",
    "awful disappointing product",
    "average ordinary product",
    "acceptable standard product",
    "excellent great product",
    "wonderful amazing product",
]
Y = [0, 0, 1, 1, 2, 2]


def _toy_sample(n_copies: int = 12) -> pd.DataFrame:
    rows = []
    for i in range(n_copies):
        for text, label in zip(X, Y, strict=True):
            cat = ["Digital_Software", "Gift Card"][i % 2]
            split = "train" if i < 8 else ("validation" if i < 10 else "test")
            rows.append(
                {"text": f"{text} {i}", "label": label, "product_category": cat, "split": split}
            )
    # make the training split imbalanced: extra positive reviews
    extra = [
        {
            "text": f"great excellent {i}",
            "label": 2,
            "product_category": "Gift Card",
            "split": "train",
        }
        for i in range(30)
    ]
    return pd.DataFrame(rows + extra)


def test_api_health_and_predict(tmp_path, monkeypatch):
    from amazon_review_sentiment import api

    model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]).fit(X, Y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    monkeypatch.setenv("ARS_MODEL", str(path))
    api.get_model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "healthy"}
    r = client.post("/predict", json={"headline": "Terrible", "body": "awful bad product"})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] in {"negative", "neutral", "positive"}
    assert abs(body["probability_sum"] - 1) < 1e-9
    assert client.post("/predict", json={"headline": "", "body": "  "}).status_code == 422
    api.get_model.cache_clear()


def test_downsample_balanced_equalizes_groups():
    train = _toy_sample()
    train = train[train["split"] == "train"]
    balanced = downsample_balanced(train, seed=1)
    sizes = balanced.groupby(["product_category", "label"]).size()
    assert sizes.nunique() == 1
    assert sizes.iloc[0] == train.groupby(["product_category", "label"]).size().min()


def test_compare_strategies_and_no_performance_degradation():
    cfg = load_config()
    cfg["tfidf"].update(min_df=1, max_df=1.0)
    results = compare_strategies(_toy_sample(), cfg)
    assert set(results) == set(STRATEGIES)
    for r in results.values():
        assert set(r["test"]["recall"]) == {"negative", "neutral", "positive"}
        # regression test: a clearly separable problem must stay well above the dummy model
        assert r["test"]["macro_f1"] >= 0.8
    assert results["downsample"]["n_train"] < results["none"]["n_train"]
