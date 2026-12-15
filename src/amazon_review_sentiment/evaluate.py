"""Evaluate a trained model on the held-out test split.

Primary metric is macro-F1 (the average of the per-class F1 scores, so the small neutral
class counts as much as the large positive class):

    F1_k = 2 * Precision_k * Recall_k / (Precision_k + Recall_k),   F1_macro = (1/K) * sum_k F1_k

The report contains the metrics of train.compute_metrics (accuracy, balanced accuracy,
macro / weighted F1, log loss), quadratic weighted kappa (the labels are ordered), macro
ROC AUC, per-class precision / recall / F1, the confusion matrix, macro-F1 per product
category (generalization across categories), a 95% cluster bootstrap interval for macro-F1
(resampling customers, because reviews of one customer are not independent), prediction
time (computational cost), and optionally a learning curve.

    uv run python -m amazon_review_sentiment.evaluate --model logistic_regression
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from amazon_review_sentiment import LABELS  # noqa: E402
from amazon_review_sentiment.config import load_config  # noqa: E402
from amazon_review_sentiment.train import MODEL_NAMES, compute_metrics  # noqa: E402

CLASSES = [0, 1, 2]


def cluster_bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """95% percentile interval for macro-F1, resampling whole clusters (customers)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(clusters)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    index_by_cluster = [order[bounds[k] : bounds[k + 1]] for k in range(len(uniq))]
    scores = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([index_by_cluster[k] for k in pick])
        scores.append(
            f1_score(y_true[idx], y_pred[idx], average="macro", labels=CLASSES, zero_division=0)
        )
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def learning_curve(
    model,
    train: pd.DataFrame,
    val: pd.DataFrame,
    fractions=(0.05, 0.1, 0.25, 0.5, 1.0),
    seed: int = 42,
) -> list[dict]:
    """Validation macro-F1 when the model is refitted on growing fractions of the train split."""
    rows = []
    for frac in fractions:
        sub = train.sample(frac=frac, random_state=seed) if frac < 1 else train
        if sub["label"].nunique() < 2:
            continue
        m = clone(model)
        try:
            m.fit(sub["text"], sub["label"])
        except ValueError:  # e.g. vocabulary too small for min_df on tiny subsets
            continue
        rows.append(
            {
                "fraction": frac,
                "n_train": len(sub),
                "val_macro_f1": float(
                    f1_score(val["label"], m.predict(val["text"]), average="macro", zero_division=0)
                ),
            }
        )
    return rows


def load_predictor(model_name: str, cfg: dict):
    """Return a function text -> (predictions, probabilities) for a saved model."""
    models = Path(cfg["paths"]["models"])
    if model_name == "online_sgd":
        art = joblib.load(models / "online_sgd.joblib")

        def run(texts):
            x = art["vectorizer"].transform(texts)
            return art["model"].predict(x), art["model"].predict_proba(x)

        return run
    if model_name == "distilbert":
        from amazon_review_sentiment.train_transformer import predict_proba

        def run(texts):
            proba = predict_proba(
                list(texts),
                str(models / "distilbert"),
                max_length=cfg["transformer"]["max_length"],
            )
            return proba.argmax(axis=1), proba

        return run
    model = joblib.load(models / f"{model_name}.joblib")
    return lambda texts: (model.predict(texts), model.predict_proba(texts))


def evaluate(
    model_name: str,
    sample: pd.DataFrame,
    cfg: dict,
    with_learning_curve: bool = False,
    max_test: int | None = None,
) -> dict:
    """Score a saved model on the test split and write the report and figures.

    With max_test, a random subset of the test split of that size is scored (same seed for
    every model, so models can be compared on identical reviews) and the outputs are named
    <model>_subset<max_test>.
    """
    run = load_predictor(model_name, cfg)
    test = sample[sample["split"] == "test"]
    if test.empty:
        raise ValueError("sample has no 'test' rows")
    tag = model_name
    if max_test and max_test < len(test):
        test = test.sample(n=max_test, random_state=cfg["project"]["random_seed"])
        tag = f"{model_name}_subset{max_test}"
    t0 = time.perf_counter()
    pred, proba = run(test["text"])
    predict_seconds = time.perf_counter() - t0
    y = test["label"].to_numpy()

    names = [LABELS[c] for c in CLASSES]
    per_class = classification_report(
        y, pred, labels=CLASSES, target_names=names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, pred, labels=CLASSES)
    lo, hi = cluster_bootstrap_macro_f1(
        y,
        pred,
        test["customer_id"].to_numpy(),
        n_boot=cfg.get("evaluation", {}).get("bootstrap_replicates", 300),
        seed=cfg["project"]["random_seed"],
    )
    by_category = {}
    for cat, idx in test.groupby("product_category").indices.items():
        by_category[str(cat)] = {
            "n": int(len(idx)),
            "macro_f1": float(
                f1_score(y[idx], pred[idx], average="macro", labels=CLASSES, zero_division=0)
            ),
        }
    report = {
        "model": model_name,
        "n_test": int(len(test)),
        "test_subset": bool(tag != model_name),
        **compute_metrics(y, pred, proba),
        "macro_f1_ci95_cluster_bootstrap": [lo, hi],
        "quadratic_kappa": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_roc_auc": float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
        if set(y) == set(CLASSES)
        else None,
        "per_class": {k: per_class[k] for k in names},
        "macro_f1_by_category": by_category,
        "confusion_matrix": cm.tolist(),
        "predict_seconds": predict_seconds,
        "predict_ms_per_review": 1000 * predict_seconds / len(test),
    }

    figures = Path(cfg["paths"]["figures"])
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ConfusionMatrixDisplay(cm_norm, display_labels=names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=".2f"
    )
    ax.set_title(f"{model_name} (test, row-normalised)")
    fig.tight_layout()
    fig.savefig(figures / f"{tag}_confusion.png", dpi=150)
    plt.close(fig)

    if with_learning_curve:
        train = sample[sample["split"] == "train"]
        val = sample[sample["split"] == "validation"]
        curve = learning_curve(
            joblib.load(Path(cfg["paths"]["models"]) / f"{model_name}.joblib"), train, val
        )
        report["learning_curve"] = curve
        if curve:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.plot([r["n_train"] for r in curve], [r["val_macro_f1"] for r in curve], marker="o")
            ax.set_xscale("log")
            ax.set_xlabel("training reviews (log scale)")
            ax.set_ylabel("validation macro-F1")
            ax.set_title(f"Learning curve: {model_name}")
            fig.tight_layout()
            fig.savefig(figures / f"learning_curve_{model_name}.png", dpi=150)
            plt.close(fig)

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{tag}_test_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test split")
    parser.add_argument(
        "--model",
        default="logistic_regression",
        choices=MODEL_NAMES + ["online_sgd", "distilbert"],
    )
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--max-test", type=int, default=None, help="score a random test subset")
    args = parser.parse_args(argv)
    sample = pd.read_parquet(args.sample)
    report = evaluate(
        args.model, sample, cfg, with_learning_curve=args.learning_curve, max_test=args.max_test
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "model",
                    "n_test",
                    "macro_f1",
                    "macro_f1_ci95_cluster_bootstrap",
                    "accuracy",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
