"""Handling class imbalance (Lecture 22-23, section 10; Lecture 15).

Three ways of fitting the same TF-IDF + logistic regression model are compared:

1. none            no correction: every training review has weight 1
2. class_weight    weight n / (K * n_k) for a review of class k (used by the main models)
3. downsample      Lecture 15: every (product_category, label) group of the training split is
                   randomly reduced to the size of the smallest group, then the model is fitted
                   without weights

All three are scored on the validation and test splits with macro-F1, balanced accuracy and
per-class recall, and the label distribution before and after downsampling is plotted.

    uv run python -m amazon_review_sentiment.imbalance
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from amazon_review_sentiment.config import load_config
from amazon_review_sentiment.train import build_model, compute_metrics

STRATEGIES = ["none", "class_weight", "downsample"]
LABELS = ["negative", "neutral", "positive"]


def downsample_balanced(
    df: pd.DataFrame, by: list[str] | None = None, seed: int = 42
) -> pd.DataFrame:
    """Reduce every group defined by `by` to the size of the smallest group (Lecture 15)."""
    by = by or ["product_category", "label"]
    size = int(df.groupby(by, observed=True).size().min())
    parts = [
        g.sample(n=size, random_state=seed) for _, g in df.groupby(by, observed=True, sort=True)
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _model(strategy: str, cfg: dict):
    model = build_model("logistic_regression", cfg)
    model.set_params(clf__class_weight="balanced" if strategy == "class_weight" else None)
    return model


def _scores(model, part: pd.DataFrame) -> dict:
    pred = model.predict(part["text"])
    scores = compute_metrics(part["label"], pred, model.predict_proba(part["text"]))
    recall = recall_score(part["label"], pred, labels=[0, 1, 2], average=None, zero_division=0)
    scores["recall"] = dict(zip(LABELS, map(float, recall), strict=True))
    return scores


def compare_strategies(sample: pd.DataFrame, cfg: dict) -> dict:
    """Fit logistic regression with each strategy on the train split; score validation/test."""
    seed = cfg["project"]["random_seed"]
    train = sample[sample["split"] == "train"]
    parts = {s: sample[sample["split"] == s] for s in ["validation", "test"]}
    results = {}
    for strategy in STRATEGIES:
        fit_data = downsample_balanced(train, seed=seed) if strategy == "downsample" else train
        model = _model(strategy, cfg).fit(fit_data["text"], fit_data["label"])
        results[strategy] = {
            "n_train": len(fit_data),
            "train_label_share": {
                LABELS[k]: float(v)
                for k, v in fit_data["label"].value_counts(normalize=True).sort_index().items()
            },
            **{name: _scores(model, part) for name, part in parts.items() if not part.empty},
        }
        val = results[strategy].get("validation", {})
        print(f"{strategy:13s} n_train={len(fit_data):7d}  val macro-F1={val.get('macro_f1')}")
    return results


def plot_balance(train: pd.DataFrame, balanced: pd.DataFrame, path: str) -> str:
    """Counts by product category and label, before and after downsampling (as in Lecture 15)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
    for ax, df, title in [
        (axes[0], train, "Training split"),
        (axes[1], balanced, "After downsampling"),
    ]:
        counts = (
            df.groupby(["label", "product_category"], observed=True).size().unstack(fill_value=0)
        )
        cats = list(counts.columns)
        width = 0.8 / max(len(cats), 1)
        for i, c in enumerate(cats):
            xs = np.arange(3) + (i - (len(cats) - 1) / 2) * width
            ax.bar(
                xs,
                counts[c].reindex([0, 1, 2], fill_value=0),
                width=width,
                label=c,
                color=colors[i % len(colors)],
                edgecolor="white",
            )
        ax.set_xticks(range(3), LABELS)
        ax.set_title(title)
        ax.set_ylabel("reviews")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Compare class-imbalance strategies")
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    args = parser.parse_args(argv)
    sample = pd.read_parquet(args.sample)
    results = compare_strategies(sample, cfg)
    train = sample[sample["split"] == "train"]
    plot_balance(
        train,
        downsample_balanced(train, seed=cfg["project"]["random_seed"]),
        str(Path(cfg["paths"]["figures"]) / "class_balance.png"),
    )
    out = Path(cfg["paths"]["reports"]) / "class_imbalance.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
