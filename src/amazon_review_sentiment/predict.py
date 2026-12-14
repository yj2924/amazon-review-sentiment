"""Command-line prediction interface.

    uv run python -m amazon_review_sentiment.predict --model logistic_regression \
        "This product is not good!" "Works great, I love it."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from amazon_review_sentiment import LABELS
from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.preprocess import combine_text


def load_model(name: str, models_dir: str | Path):
    return joblib.load(Path(models_dir) / f"{name}.joblib")


def predict_texts(model, texts: list[str]) -> list[dict]:
    """Predicted label and class probabilities (rows sum to 1) for each raw review text."""
    cleaned = [combine_text(None, t) for t in texts]
    labels = model.predict(cleaned)
    out = []
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(cleaned)
        classes = [int(c) for c in model.classes_]
    else:
        proba, classes = None, []
    for i, text in enumerate(texts):
        row = {"text": text, "label": int(labels[i]), "sentiment": LABELS[int(labels[i])]}
        if proba is not None:
            row["probabilities"] = {
                LABELS[c]: float(p) for c, p in zip(classes, proba[i], strict=True)
            }
            row["probability_sum"] = float(np.sum(proba[i]))
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Predict review sentiment")
    parser.add_argument("texts", nargs="+", help="review texts (headline and body joined)")
    parser.add_argument("--model", default="logistic_regression")
    args = parser.parse_args(argv)
    model = load_model(args.model, cfg["paths"]["models"])
    print(json.dumps(predict_texts(model, args.texts), indent=2))


if __name__ == "__main__":
    main()
