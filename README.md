# Amazon Reviews Sentiment Classification: End-to-End ML Pipeline on AWS

[![Python CI](https://github.com/yj2924/amazon-review-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/yj2924/amazon-review-sentiment/actions/workflows/ci.yml)

STAT 5293 (Columbia, Fall 2026, Prof. Slavov), final project v2. Author: Yuxuan Ji (yj2924).

An end-to-end data science and ML engineering project: the Amazon Customer Reviews data of
the three product categories used in Lectures 10-11 and Hw3 (Digital_Software,
Digital_Video_Games, Gift Card) are accessed in Amazon S3 and Athena (AWS Academy Learner
Lab), explored without loading the data into memory, and used to train sentiment
classifiers of increasing complexity; the software is tested and maintained on GitHub with
GitHub Actions. The structure follows Lectures 19, 22-23 and 24.

## 1. Problem

The star rating $R_i$ of review $i$ is recoded into three sentiment levels,
$Y_i = 0$ if $R_i \in \{1,2\}$, $Y_i = 1$ if $R_i = 3$, $Y_i = 2$ if $R_i \in \{4,5\}$.
The predictors are `review_headline` and `review_body`. `helpful_votes` and `total_votes`
are not used for prediction because they accumulate after a review is posted. Star ratings
are proxy labels for sentiment, not independently annotated ground truth.

## 2. Data

1. Source: Amazon Customer Reviews (US), files amazon_reviews_us_*_v1_00.tsv.gz of the three
   categories copied in Hw3 from the class bucket s3://demoawsbucket-1111/amazon_reviews_us/
   (also on Kaggle, Lecture 10), loaded into S3 and registered in Athena as
   `dsoaws.amazon_reviews_tsv`, then converted with CTAS into the Parquet table
   `dsoaws.amazon_reviews_parquet` partitioned by `product_category`
   (Lecture 11, SQL in `src/amazon_review_sentiment/athena_sql.py`).
2. 396,601 reviews, October 2004 to August 2015: Gift Card 149,086, Digital_Video_Games
   145,431, Digital_Software 102,084. All rows pass the data quality checks; 345,076
   customers and 12,724 products.
3. Fields: marketplace, customer_id, review_id, product_id, product_parent, product_title,
   product_category, star_rating, helpful_votes, total_votes, vine, verified_purchase,
   review_headline, review_body, review_date.
4. No review data is stored in this repository; the test fixture is synthetic.

## 3. Results

### 3.1 Exploratory data analysis (reports/eda_summary.json, reports/figures)

1. Rating distribution: 5 stars 64.7%, 4 stars 11.8%, 3 stars 5.8%, 2 stars 4.1%,
   1 star 13.5%. After recoding: positive 76.6%, neutral 5.8%, negative 17.6%; strong class
   imbalance, so macro-F1 is the primary metric and models use balanced class weights.
2. Distinct customers: exact 345,076; own HyperLogLog (16 KB of registers, expected
   relative error 0.81%) 347,628 (error 0.74%); datasketch HyperLogLog 343,803 (0.37%). The
   exact Python set needs about 34 MB. Distinct products: exact 12,724, HyperLogLog 12,728.
3. Ratings differ by category (Cramer's V = 0.27): share of 4-5 stars 93.6% for Gift Card,
   69.5% for Digital_Video_Games, 61.8% for Digital_Software.
4. Verified purchases are more positive: 78.6% [78.5%, 78.7%] vs 66.4% [66.1%, 66.8%]
   4-5 stars (Wilson 95% intervals; Cramer's V = 0.12).
5. Review length: negative reviews are longer (median 247 characters for 1 star vs 120 for
   5 stars).
6. Customer activity is heavy-tailed but most customers write one review (91.1%); the top 1%
   of customers write 5.8% of the reviews. Product popularity is concentrated: the 10 most
   reviewed products have 19.6% of the reviews.
7. Duplicates: no duplicated review_id; 33,688 reviews repeat an earlier headline + body
   (mostly short texts such as "Five Stars / Great").
8. Missing data: review_body empty in 3 reviews; no other field is missing.
9. Vine program: none of the 396,601 reviews is a Vine review; verified purchases have mean
   rating 4.18 and 15.7% negative reviews, non-verified 3.71 and 27.3%.
10. Helpfulness: 29.2% of reviews received votes; the pooled share of helpful votes is
    between 0.66 and 0.71 for every star rating.
11. Temporal patterns (label shift): the share of negative reviews is 19.4% in 2013 (end of
    the training period), 15.3% in 2014 (validation) and 18.0% in 2015 (test).
12. HyperLogLog by category: relative error of the distinct-customer estimate 0.59% to 0.86%.

### 3.2 Class imbalance (reports/class_imbalance.json)

Logistic regression on the same training split, three strategies (test macro-F1, balanced
accuracy, recall of the neutral class):

1. No correction: 0.743, 0.701, neutral recall 0.30.
2. Balanced class weights n / (3 n_k): **0.760**, 0.804, neutral recall 0.62 (used by the
   models).
3. Downsampling every (category, label) group to the smallest group, as in Lecture 15
   (6,678 training reviews): 0.683, 0.770, neutral recall 0.70.

### 3.3 Sentiment models (test split = 2015, 54,902 reviews)

Hash sample of 50% of the reviews (197,855), temporal split: train before 2014-01-01
(79,281), validation 2014 (63,672), test 2015 (54,902). Macro-F1 with a 95% cluster
bootstrap interval over customers:

1. M0 Dummy (majority class): 0.290 (accuracy 0.770).
2. M1 Multinomial Naive Bayes, TF-IDF: 0.616 [0.610, 0.623].
3. M2 Logistic regression, TF-IDF 1-2 grams, balanced: **0.760 [0.755, 0.766]**, balanced
   accuracy 0.805, quadratic kappa 0.858, macro ROC AUC 0.965.
4. M3 Hashing + SGD (in memory): **0.768 [0.762, 0.775]**, 0.04 ms per review.
   Out of core on all training reviews (3 epochs, `partial_fit`): 0.725 [0.720, 0.730].
5. M4 TF-IDF + truncated SVD (100) + LightGBM: 0.667 [0.662, 0.672].
6. M5 DistilBERT (optional), CPU budget (`configs/config_cpu_transformer.yaml`: 6,000
   training reviews, 128 tokens, 2 epochs), scored on a random subset of 5,000 test
   reviews: 0.677 [0.655, 0.700]; logistic regression on the same subset 0.750
   [0.728, 0.767]. DistilBERT finds few neutral reviews (F1 0.25 vs 0.43).

Logistic regression per-class F1: negative 0.854, neutral 0.472, positive 0.955. The neutral
class is the hard one (3-star reviews mix praise and complaints). The learning curve rises
from 0.663 (4k training reviews) to 0.741 (79k) without flattening, so more data helps.

## 4. How to run

### 4.1 AWS Academy Learner Lab (SageMaker notebook instance)

```bash
# setup_init.txt of Lecture 22-23
curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$HOME/SageMaker/uv" sh
source $HOME/SageMaker/uv/env
sudo dnf config-manager --add-repo https://cli.github.com/packages/rpm/gh-cli.repo
sudo dnf install gh -y
uv --version && git --version && aws --version && gh --version
git clone https://github.com/yj2924/amazon-review-sentiment.git ~/SageMaker/amazon-review-sentiment
cd ~/SageMaker/amazon-review-sentiment
uv sync --locked
export ARS_BUCKET=<your Lab bucket>          # the bucket with amazon-reviews-pds/tsv/
make athena-tables                           # Athena TSV + Parquet tables (if missing)
REVIEWS_S3_URI=s3://$ARS_BUCKET/amazon-reviews-pds/tsv/ make download
BACKEND=athena bash scripts/run_pipeline.sh
```

### 4.2 Laptop

```bash
uv sync --locked
SOURCE=kaggle make download      # the three categories from Kaggle
bash scripts/run_pipeline.sh
make mlflow                      # laptop: http://127.0.0.1:5000 ; SageMaker: <notebook URL>/proxy/5000/
```

Single steps: `make ingest`, `make eda`, `make athena-eda`, `make sample`, `make train`,
`make online`, `make imbalance`, `make evaluate MODEL=logistic_regression`, `make test`,
`make lint`.

Predict from the command line or with the FastAPI service:

```bash
uv run python -m amazon_review_sentiment.predict "The code did not work, waste of money!"
make api                         # http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"headline": "Disappointing", "body": "Stopped working after two days."}'
```

## 5. Project structure

```text
amazon-review-sentiment/
├── .github/workflows/ci.yml
├── configs/config.yaml
├── data/{raw,processed,samples}/        (not in Git)
├── notebooks/01_data_quality.ipynb  02_eda.ipynb  03_statistical_models.ipynb
│             04_transformer_models.ipynb
├── src/amazon_review_sentiment/
│   ├── __init__.py  config.py  connect.py  athena_sql.py
│   ├── ingest.py  preprocess.py  eda.py  sample.py
│   ├── train.py  train_online.py  train_transformer.py  imbalance.py
│   ├── evaluate.py  predict.py  api.py
├── tests/{unit,integration,fixtures}/
├── scripts/download_data.sh  run_pipeline.sh  build_notebooks.py
├── reports/  reports/figures/
├── models/                              (not in Git)
├── .gitignore  .python-version  Makefile  pyproject.toml  uv.lock
└── README.md
```

## 6. Tests and CI

1. Unit tests: rating recoding, text cleaning, data validation rules, HyperLogLog accuracy,
   Wilson interval, Cramer's V, xxhash sampling identical to Athena, splits, Athena SQL,
   model prediction shape and probability normalization, metrics.
2. Integration tests: TSV ingestion and Parquet conversion, EDA, sampling, training of all
   models with MLflow, evaluation, prediction, online learning, model serialization, S3
   access mocked with moto, FastAPI service, class-imbalance strategies, a regression test
   against performance degradation; the whole pipeline end to end on a small fixture.
3. GitHub Actions runs Ruff and pytest on Ubuntu and macOS with Python 3.12 and 3.13.

## 7. Limitations

1. Star ratings are proxy labels; 3-star reviews are ambiguous.
2. The data end in 2015 and cover three digital product categories only.
3. Reviews of one customer or product are not independent; intervals use a cluster
   bootstrap over customers.
