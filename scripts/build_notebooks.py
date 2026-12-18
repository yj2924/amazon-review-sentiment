"""Generate (and optionally execute) the four analysis notebooks in notebooks/.

    uv run --with nbformat --with nbclient python scripts/build_notebooks.py --execute

The notebooks read the pipeline outputs (reports/, data/samples/); the logic lives in
src/amazon_review_sentiment and is covered by the tests. Athena cells run only when the
environment variable ARS_BUCKET is set (AWS Learner Lab).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """import json
import os
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
ON_AWS = bool(os.environ.get("ARS_BUCKET"))


def load(name):
    return json.loads((REPORTS / name).read_text())"""

ATHENA = """if ON_AWS:
    import amazon_review_sentiment.connect as conn
    from amazon_review_sentiment.athena_sql import eda_queries

    q = eda_queries(conn.TABLE)
    display(conn.query(q["{name}"]))
else:
    print("Athena cell: set ARS_BUCKET on AWS Learner Lab to run it. SQL:")
    from amazon_review_sentiment.athena_sql import eda_queries

    print(eda_queries("dsoaws_final.amazon_reviews_parquet")["{name}"])"""

NOTEBOOKS = {
    "01_data_quality": [
        (
            "md",
            """# 01 Data quality

Data: Amazon Customer Reviews (US marketplace), the four product categories assigned to me
by Prof. Slavov: **Automotive, Books, Toys, Wireless** (Books is the file Books_v1_02). The
raw TSV files are in S3 (Learner Lab, prefix `final-project/tsv/`) and registered in Athena
as `dsoaws_final.amazon_reviews_tsv`; the Parquet table `dsoaws_final.amazon_reviews_parquet`
is partitioned by `product_category`.

`ingest.py` converts the TSV files to a local Parquet dataset in chunks and applies the
data quality rules (first failing rule wins): missing review_id, missing customer_id,
invalid star_rating (not 1-5), empty review text, invalid review_date, negative vote
counts, duplicate review_id (within and across files).""",
        ),
        ("code", SETUP),
        ("code", 'load("data_quality.json")'),
        (
            "code",
            """eda = load("eda_summary.json")
pd.Series(eda["missing_proportion"]).to_frame("missing share")""",
        ),
        (
            "code",
            """# The rules on the test fixture (synthetic rows plus 5 broken rows)
from amazon_review_sentiment.ingest import quality_check, read_tsv_chunks

chunk = next(read_tsv_chunks(str(ROOT / "tests/fixtures/reviews_small.tsv"), 1000))
valid, rejected, counts = quality_check(chunk, set())
print(len(chunk), "rows ->", len(valid), "valid;", dict(counts))""",
        ),
        ("code", ATHENA.replace("{name}", "missing_data")),
        ("code", ATHENA.replace("{name}", "duplicates")),
    ],
    "02_eda": [
        (
            "md",
            """# 02 Large-scale exploratory data analysis

All statistics are computed by scanning the Parquet dataset in record batches (`eda.py`),
so memory does not grow with the number of reviews; the same questions are answered in
Athena directly on S3 (`athena_sql.eda_queries`, run with `eda --backend athena`).
Distinct customers and products are estimated with HyperLogLog (own implementation, 2^14
registers) and compared with exact counts on all reviews; the timing and memory benchmark
against an exact Python set and `datasketch` uses the 1% hash sample.""",
        ),
        ("code", SETUP),
        (
            "code",
            """eda = load("eda_summary.json")
{k: eda[k] for k in ["n_reviews", "first_date", "last_date", "unique_customers_exact",
                     "unique_customers_hll", "unique_products_exact", "unique_products_hll",
                     "duplicate_review_ids", "duplicate_review_texts"]}""",
        ),
        ("code", 'pd.DataFrame(load("cardinality_benchmark_sample.json")).T'),
        ("code", ATHENA.replace("{name}", "cardinality_comparison")),
        (
            "code",
            """display(Image(FIGURES / "rating_distribution.png"))
display(Image(FIGURES / "rating_by_category.png"))""",
        ),
        (
            "code",
            """rows = []
for c, s in eda["category_stats"].items():
    rows.append({"category": c, "n": s["n_reviews"], "mean_rating": s["mean_rating"],
                 "negative": s["negative_rate_ci95"][0], "neutral": s["neutral_rate_ci95"][0],
                 "positive": s["positive_rate_ci95"][0]})
pd.DataFrame(rows).set_index("category").round(3)""",
        ),
        (
            "code",
            """print("Cramer's V category x rating:", round(eda["cramers_v_category_rating"], 3))
print("Cramer's V verified x rating:", round(eda["cramers_v_verified_rating"], 3))
pd.DataFrame(
    eda["positive_share_by_verified_ci95"], index=["share 4-5 stars", "ci_low", "ci_high"]
)""",
        ),
        ("code", """pd.DataFrame(eda["review_length_chars_by_rating"]).T.round(0)"""),
        (
            "code",
            """display(Image(FIGURES / "review_length.png"))
display(Image(FIGURES / "monthly_trend.png"))""",
        ),
        (
            "code",
            """print(eda["customer_activity"])
print(eda["product_popularity"]["share_reviews_top10_products"])
pd.DataFrame(eda["helpfulness"]["by_star_rating"]).T.round(3)""",
        ),
        (
            "code",
            """display(pd.DataFrame(eda["purchase_vine"]).round(3))
display(pd.DataFrame(eda["yearly_label_share"]).T.round(3))
pd.DataFrame(eda["customers_by_category_exact_vs_hll"]).T""",
        ),
        ("code", ATHENA.replace("{name}", "monthly_trends")),
    ],
    "03_statistical_models": [
        (
            "md",
            """# 03 Statistical models

Label: $Y_i = 0$ if $R_i \\in \\{1,2\\}$, $Y_i = 1$ if $R_i = 3$, $Y_i = 2$ if
$R_i \\in \\{4,5\\}$. Predictors: review_headline and review_body. Hash sample of 1% of the
reviews (xxhash64 of review_id, identical to the Athena query), temporal split: train
before 2014-01-01, validation 2014, test 2015. Books has reviews up to 2005 only, so all
Books reviews are in the training split; a customer-level split is run as a robustness check
(`configs/config_customer_split.yaml`). Models M0-M4 are tracked in MLflow; the primary
metric is macro-F1.""",
        ),
        ("code", SETUP),
        (
            "code",
            """s = load("sample_summary.json")
pd.DataFrame({k: {"rows": v["rows"], **{f"share_{c}": x for c, x in v["label_share"].items()},
                  "from": v["date_min"], "to": v["date_max"]} for k, v in s.items()}).T""",
        ),
        ("code", """pd.read_csv(REPORTS / "model_comparison.csv").round(4)"""),
        (
            "code",
            """rows = []
for p in sorted(REPORTS.glob("*_test_metrics.json")):
    r = json.loads(p.read_text())
    rows.append({"model": r["model"], "macro_f1": r["macro_f1"],
                 "ci_low": r["macro_f1_ci95_cluster_bootstrap"][0],
                 "ci_high": r["macro_f1_ci95_cluster_bootstrap"][1],
                 "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"],
                 "kappa_quadratic": r["quadratic_kappa"], "macro_roc_auc": r["macro_roc_auc"],
                 "ms_per_review": r["predict_ms_per_review"]})
pd.DataFrame(rows).set_index("model").sort_values("macro_f1", ascending=False).round(4)""",
        ),
        (
            "code",
            """r = load("logistic_regression_test_metrics.json")
display(pd.DataFrame(r["per_class"]).T.round(3))
pd.DataFrame(r["macro_f1_by_category"]).T.round(3)""",
        ),
        (
            "code",
            """# Robustness check: customer-level split (Books also in the test split)
cs = REPORTS / "customer_split"
if cs.exists():
    rows = {}
    for p in sorted(cs.glob("*_test_metrics.json")):
        r = json.loads(p.read_text())
        rows[r["model"]] = {"macro_f1": r["macro_f1"], **{
            f"f1_{c}": v["macro_f1"] for c, v in r["macro_f1_by_category"].items()}}
    display(pd.DataFrame(rows).T.sort_values("macro_f1", ascending=False).round(3))""",
        ),
        (
            "code",
            """display(Image(FIGURES / "logistic_regression_confusion.png"))
display(Image(FIGURES / "learning_curve_logistic_regression.png"))""",
        ),
        ("code", 'load("online_training.json")'),
        (
            "code",
            """imb = load("class_imbalance.json")
display(pd.DataFrame({k: {"n_train": v["n_train"], "test_macro_f1": v["test"]["macro_f1"],
                          "test_balanced_accuracy": v["test"]["balanced_accuracy"],
                          **{f"recall_{c}": x for c, x in v["test"]["recall"].items()}}
                      for k, v in imb.items()}).T.round(3))
display(Image(FIGURES / "class_balance.png"))""",
        ),
        (
            "code",
            """import sqlite3

con = sqlite3.connect(ROOT / "mlflow.db")
pd.read_sql_query(
    "SELECT r.name AS run, m.key, ROUND(m.value, 4) AS value FROM runs r "
    "JOIN latest_metrics m ON r.run_uuid = m.run_uuid "
    "WHERE m.key IN ('val_macro_f1', 'fit_seconds') ORDER BY m.key, value DESC",
    con,
)""",
        ),
    ],
    "04_transformer_models": [
        (
            "md",
            """# 04 Transformer model (optional M5)

DistilBERT (`distilbert-base-uncased`) fine-tuned on the same temporal split
(`train_transformer.py`). It needs the deep-learning extra and preferably a GPU. This
snapshot was run on CPU with `configs/config_cpu_transformer.yaml` (inputs of at most 128
tokens, 2 epochs) on 6,000 random training reviews, and scored on a random subset of 5,000
test reviews; logistic regression is scored on the same subset for comparison:

```bash
uv sync --extra deep-learning
export ARS_CONFIG=configs/config_cpu_transformer.yaml
uv run python -m amazon_review_sentiment.train_transformer --max-train 6000 --max-eval 2000
uv run python -m amazon_review_sentiment.evaluate --model distilbert --max-test 5000
uv run python -m amazon_review_sentiment.evaluate --model logistic_regression --max-test 5000
```""",
        ),
        ("code", SETUP),
        (
            "code",
            """rows = {}
for name in ["distilbert_subset5000", "logistic_regression_subset5000"]:
    p = REPORTS / f"{name}_test_metrics.json"
    if p.exists():
        r = load(f"{name}_test_metrics.json")
        rows[name] = {"n_test": r["n_test"], "macro_f1": r["macro_f1"],
                      "ci_low": r["macro_f1_ci95_cluster_bootstrap"][0],
                      "ci_high": r["macro_f1_ci95_cluster_bootstrap"][1],
                      "balanced_accuracy": r["balanced_accuracy"],
                      "ms_per_review": r["predict_ms_per_review"]}
pd.DataFrame(rows).T.round(4) if rows else print("M5 not run in this snapshot.")""",
        ),
        (
            "code",
            """p = FIGURES / "distilbert_subset5000_confusion.png"
if p.exists():
    display(Image(p))""",
        ),
    ],
}


def build(execute: bool) -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
        nb.cells = [
            nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            for kind, src in cells
        ]
        if execute:
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(nb, NB_DIR / f"{name}.ipynb")
        print("wrote", NB_DIR / f"{name}.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    build(parser.parse_args().execute)
