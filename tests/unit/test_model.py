"""Model tests: prediction shape and probability normalization (Lecture 22-23, 13a)."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.train import MODEL_NAMES, build_model, compute_metrics

X = [
    "terrible bad product",
    "awful poor quality",
    "average ordinary product",
    "acceptable nothing special",
    "excellent great product",
    "amazing wonderful quality",
]
Y = [0, 0, 1, 1, 2, 2]


def test_model_probabilities():
    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression())])
    model.fit(X, Y)
    proba = model.predict_proba(["great quality", "terrible product"])
    assert proba.shape == (2, 3)
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(2))


def test_every_configured_model_builds():
    cfg = load_config()
    for name in MODEL_NAMES:
        assert hasattr(build_model(name, cfg), "fit")


def test_compute_metrics_perfect_prediction():
    proba = np.eye(3)[Y] * 0.98 + 0.01
    m = compute_metrics(np.array(Y), np.array(Y), proba)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["balanced_accuracy"] == 1.0
    assert m["log_loss"] < 0.05
