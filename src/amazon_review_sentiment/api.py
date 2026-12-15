"""FastAPI prediction service (Lecture 22-23, Part XI, 21b).

    uv run uvicorn amazon_review_sentiment.api:app --host 127.0.0.1 --port 8000
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
        -d '{"headline": "Disappointing", "body": "Stopped working after two days."}'

The model file is chosen with the environment variable ARS_MODEL (default
models/logistic_regression.joblib) and loaded on the first request.
"""

from __future__ import annotations

import os
from functools import lru_cache

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from amazon_review_sentiment.predict import predict_texts
from amazon_review_sentiment.preprocess import combine_text

app = FastAPI(title="Amazon Reviews Sentiment API")


class Review(BaseModel):
    headline: str = ""
    body: str


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(os.environ.get("ARS_MODEL", "models/logistic_regression.joblib"))


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.post("/predict")
def predict(review: Review) -> dict:
    if not combine_text(review.headline, review.body):
        raise HTTPException(status_code=422, detail="review headline and body are empty")
    result = predict_texts(get_model(), [f"{review.headline} {review.body}".strip()])[0]
    result.pop("text")
    return {"headline": review.headline, "body": review.body, **result}
