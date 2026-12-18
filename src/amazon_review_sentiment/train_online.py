"""Online (incremental) learning for data that does not fit into memory. OPTIONAL (M3).

Hashing trick: each token t is mapped to column j = h(t) mod D of a fixed D-dimensional
feature space (D = 2^20), so no vocabulary is stored and every batch can be vectorised on its
own. An SGD classifier with log loss is updated batch by batch with partial_fit while ALL
reviews of the Parquet dataset are streamed (not only the modelling sample). Class weights
n / (3 * n_k) are passed as sample weights, as in the lecture code.

The dataset is partitioned by product_category, so its files are visited in random order and
rows are shuffled in a buffer before each update; otherwise SGD would see one category at a
time and drift towards the last one.

    uv run python -m amazon_review_sentiment.train_online
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score

from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.preprocess import add_model_columns, rating_to_label
from amazon_review_sentiment.sample import assign_split

CLASSES = np.array([0, 1, 2])
COLUMNS = [
    "review_id",
    "customer_id",
    "star_rating",
    "review_headline",
    "review_body",
    "review_date",
]


def stream_batches(
    processed_path: str, cfg: dict, batch_size: int, seed: int = 0, keep=None, text=True
):
    """Yield shuffled, labelled batches with the configured split column.

    The split is assigned first, so text cleaning is done only for the rows of the splits
    in `keep` (all splits if None); with text=False only the label is added.
    """
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    fragments = list(dataset.get_fragments())
    rng = np.random.default_rng(seed)
    buffer, n = [], 0

    def finish(parts):
        df = pd.concat(parts, ignore_index=True)
        df["split"] = assign_split(df, cfg["split"])
        if keep is not None:
            df = df[df["split"].isin(keep)]
        if df.empty:
            return None
        if text:
            df = add_model_columns(df)
        else:
            ratings = pd.to_numeric(df["star_rating"], errors="coerce")
            df = df[ratings.isin([1, 2, 3, 4, 5])].copy()
            df["label"] = df["star_rating"].astype(int).map(rating_to_label)
        return df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    for i in rng.permutation(len(fragments)):
        for batch in fragments[i].to_batches(columns=COLUMNS, batch_size=batch_size):
            buffer.append(batch.to_pandas())
            n += batch.num_rows
            if n >= batch_size:
                out = finish(buffer)
                buffer, n = [], 0
                if out is not None and len(out):
                    yield out
    if buffer:
        out = finish(buffer)
        if out is not None and len(out):
            yield out


def class_weights(processed_path: str, cfg: dict, batch_size: int) -> dict[int, float]:
    """Balanced weights n / (K * n_k) from the star ratings of the training split."""
    counts = pd.Series(0, index=CLASSES)
    for df in stream_batches(processed_path, cfg, batch_size, keep=["train"], text=False):
        counts = counts.add(df["label"].value_counts(), fill_value=0)
    n = counts.sum()
    return {int(k): float(n / (len(CLASSES) * v)) for k, v in counts.items() if v > 0}


def train_online(processed_path: str, cfg: dict) -> dict:
    o = cfg["online"]
    seed = cfg["project"]["random_seed"]
    vec = HashingVectorizer(
        n_features=o["n_features"],
        ngram_range=(1, 2),
        alternate_sign=True,
        norm="l2",
        dtype=np.float32,
    )
    clf = SGDClassifier(loss="log_loss", alpha=o["alpha"], random_state=seed, average=True)
    weights = class_weights(processed_path, cfg, o["batch_size"])
    seen = 0
    for epoch in range(o["epochs"]):
        for df in stream_batches(processed_path, cfg, o["batch_size"], seed=epoch, keep=["train"]):
            tr = df
            if len(tr):
                w = tr["label"].map(weights).to_numpy()
                clf.partial_fit(
                    vec.transform(tr["text"]), tr["label"], classes=CLASSES, sample_weight=w
                )
                seen += len(tr)
    y_true, y_pred = [], []
    for df in stream_batches(processed_path, cfg, o["batch_size"], keep=["validation"]):
        va = df
        if len(va):
            y_true.extend(va["label"])
            y_pred.extend(clf.predict(vec.transform(va["text"])))
    out_dir = Path(cfg["paths"]["models"])
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": clf}, out_dir / "online_sgd.joblib")
    return {
        "train_rows_processed": seen,
        "epochs": o["epochs"],
        "class_weights": weights,
        "validation_rows": len(y_true),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro")) if y_true else None,
    }


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Hashing + SGD online training")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    args = parser.parse_args(argv)
    result = train_online(args.processed_path, cfg)
    out = Path(cfg["paths"]["reports"]) / "online_training.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
