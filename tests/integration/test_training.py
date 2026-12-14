"""Integration test: a trained pipeline survives serialization with identical predictions."""

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def test_training_and_serialization(tmp_path):
    X = [
        "bad terrible product",
        "awful disappointing product",
        "average ordinary product",
        "acceptable standard product",
        "excellent great product",
        "wonderful amazing product",
    ]
    y = [0, 0, 1, 1, 2, 2]
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression())])
    pipeline.fit(X, y)
    examples = ["excellent product", "terrible product"]
    original = pipeline.predict_proba(examples)
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    np.testing.assert_allclose(original, joblib.load(path).predict_proba(examples))
