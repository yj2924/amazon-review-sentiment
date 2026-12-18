# Amazon Reviews Sentiment Classification: End-to-End ML Pipeline on AWS

[![Python CI](https://github.com/yj2924/amazon-review-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/yj2924/amazon-review-sentiment/actions/workflows/ci.yml)

STAT 5293 (Columbia, Fall 2026, Prof. Slavov), final project v2. Author: Yuxuan Ji (yj2924).
Final report: [STAT5293_FinalReport_Yuxuan_Ji.pdf](STAT5293_FinalReport_Yuxuan_Ji.pdf).

An end-to-end data science and ML engineering project: the Amazon Customer Reviews data of
the four product categories assigned to me by Prof. Slavov (Automotive, Books, Toys,
Wireless; about 20.5 million reviews, 10 GB of TSV) are stored in Amazon S3, converted to a
partitioned Parquet table and explored with Athena (AWS Academy Learner Lab) without
loading the data into memory, and used to train sentiment classifiers of increasing
complexity; the software is tested and maintained on GitHub with GitHub Actions. The
structure follows Lectures 19, 22-23 and 24.

## 1. Problem

The star rating $R_i$ of review $i$ is recoded into three sentiment levels,
$Y_i = 0$ if $R_i \in \{1,2\}$, $Y_i = 1$ if $R_i = 3$, $Y_i = 2$ if $R_i \in \{4,5\}$.
The predictors are `review_headline` and `review_body`. `helpful_votes` and `total_votes`
are not used for prediction because they accumulate after a review is posted. Star ratings
are proxy labels for sentiment, not independently annotated ground truth.

## 2. Data

1. Source: Amazon Customer Reviews (US), files `amazon_reviews_us_Automotive_v1_00.tsv`,
   `amazon_reviews_us_Books_v1_02.tsv`, `amazon_reviews_us_Toys_v1_00.tsv` and
   `amazon_reviews_us_Wireless_v1_00.tsv` (Books is the single file Books_v1_02 of the
   Kaggle dataset `cynthiarempel/amazon-us-customer-reviews-dataset`, Lecture 10). The class
   bucket holds only the Hw3 files, so `scripts/kaggle_to_s3.py` streams the four files
   from Kaggle straight into the Learner Lab bucket (prefix `final-project/tsv/`) without
   using local disk.
2. In Athena the files are registered as `dsoaws_final.amazon_reviews_tsv` and converted
   with CTAS into the Parquet table `dsoaws_final.amazon_reviews_parquet` partitioned by
   `product_category` (Lecture 11; SQL in `src/amazon_review_sentiment/athena_sql.py`). A
   separate database and S3 prefix keep the project apart from the Hw3 tables.
3. 20,486,732 reviews, June 1995 to August 2015: Wireless 9,002,021, Toys 4,864,249,
   Automotive 3,514,942, Books 3,105,520. All rows pass the data quality checks; 9,614,415
   customers and 3,113,261 products. Books_v1_02 contains reviews from 1995 to 2005 only.
4. Fields: marketplace, customer_id, review_id, product_id, product_parent, product_title,
   product_category, star_rating, helpful_votes, total_votes, vine, verified_purchase,
   review_headline, review_body, review_date.
5. No review data is stored in this repository; the test fixture is synthetic.

## 3. Results

### 3.1 Exploratory data analysis (reports/eda_summary.json, reports/athena, reports/figures)

1. Rating distribution: 5 stars 58.9%, 4 stars 16.5%, 3 stars 8.3%, 2 stars 5.6%,
   1 star 10.7%. After recoding: positive 75.4%, neutral 8.3%, negative 16.3%; strong class
   imbalance, so macro-F1 is the primary metric.
2. Distinct customers: exact 9,614,415 (count of distinct 64-bit hashes, one pass);
   own HyperLogLog with 2^14 registers (16 KB, expected relative error 0.81%) 9,537,950,
   error 0.80%. Distinct products: exact 3,113,261, HyperLogLog 3,090,350 (0.74%). By
   category the error of the distinct-customer estimate is 0.01% to 1.28%. On the 1% sample
   an exact Python set of customer_id needs 18 MB for 196,506 values, so about 0.9 GB for all
   customers; datasketch HyperLogLog gives a similar error (1.0%).
3. Ratings differ by category, but the effect is small (Cramer's V = 0.07): share of 4-5
   stars 80.4% for Automotive, 79.1% for Toys, 78.9% for Books and 70.3% for Wireless
   (Wireless has 20.7% negative reviews, the others about 13%).
4. Verified and non-verified purchases have the same share of 4-5 stars (75.4% each;
   Cramer's V = 0.02). Vine reviews (65,243) are rarely negative (6.5% vs 16.3%).
5. Review length: median review_body length 185 characters for 1 star, 234 for 2 stars,
   220 for 3 stars, 214 for 4 stars and 147 for 5 stars; half of all reviews have at most
   50 words.
6. Customer activity: 64.9% of customers write one review; the top 1% of customers write
   13.6% of the reviews (the most active customer wrote 21,926). The 10 most reviewed
   products have 0.5% of the reviews.
7. Duplicates: no duplicated review_id; 1,607,481 reviews repeat an earlier headline + body
   (mostly short texts such as "Five Stars / Great").
8. Missing data: review_body empty in 1,413 reviews and review_headline in 43; no other
   field is missing.
9. Helpfulness: 40.7% of reviews received votes; the pooled share of helpful votes rises
   from 0.55 for 1-star to 0.85 for 5-star reviews.
10. Temporal patterns: volume grows from 1.3 million reviews in 2012 to 5.8 million in 2015.
    The share of negative reviews is 17.5% in 2013 (end of the training period), 16.3% in
    2014 (validation) and 15.7% in 2015 (test), a label shift between the periods of the
    temporal split.

### 3.2 Hash sample and split

Hash sample of 1% of the reviews (xxhash64 of review_id, identical to the Athena query):
204,894 reviews. Temporal split: train before 2014-01-01 (92,219), validation 2014
(54,816), test 2015 (57,859). Because Books ends in 2005, all Books reviews are in the
training split; a customer-level split (`configs/config_customer_split.yaml`) checks the
models on Books as well (section 3.5).

### 3.3 Class imbalance (reports/class_imbalance.json)

Logistic regression on the same training split, three strategies (test macro-F1, balanced
accuracy, recall of the neutral class):

1. No correction: 0.775, 0.738, neutral recall 0.43.
2. Balanced class weights n / (3 n_k): 0.770, **0.813**, neutral recall **0.68** (used by
   the models).
3. Downsampling every (category, label) group to the smallest group, as in Lecture 15
   (9,708 training reviews): 0.721, 0.787, neutral recall 0.71.

Class weights cost 0.005 of macro-F1 but find 25 percentage points more neutral reviews.

### 3.4 Sentiment models (test split = 2015, 57,859 reviews)

Macro-F1 with a 95% cluster bootstrap interval over customers:

1. M0 Dummy (majority class): 0.290 (accuracy 0.769).
2. M1 Multinomial Naive Bayes, TF-IDF: 0.627 [0.621, 0.632].
3. M2 Logistic regression, TF-IDF 1-2 grams, balanced: **0.770 [0.765, 0.776]**, balanced
   accuracy 0.813, quadratic kappa 0.849, macro ROC AUC 0.961.
4. M3 Hashing + SGD (in memory): **0.773 [0.768, 0.779]**, the fastest model (18 s to fit). Out of core
   on all 9.2 million training reviews of the full data (3 epochs of `partial_fit`,
   constant memory, 41 minutes on 2 CPU cores with the local backend): 0.759 [0.754, 0.763].
5. M4 TF-IDF + truncated SVD (100) + LightGBM: 0.666 [0.661, 0.670].
6. M5 DistilBERT (optional), CPU budget (`configs/config_cpu_transformer.yaml`: 6,000
   training reviews, 128 tokens, 2 epochs), scored on a random subset of 5,000 test
   reviews: 0.704 [0.684, 0.724]; logistic regression on the same subset 0.775
   [0.760, 0.792]. DistilBERT finds fewer neutral reviews (F1 0.38 vs 0.54) and needs
   38 ms per review on CPU.

Logistic regression per-class F1: negative 0.838, neutral 0.525, positive 0.948. The
neutral class is the hard one (3-star reviews mix praise and complaints). Macro-F1 by
category: Automotive 0.765, Toys 0.765, Wireless 0.772. The learning curve rises from 0.688
(4.6k training reviews) to 0.760 (92k) and is flattening; training the linear model on 100
times more reviews (M3 out of core) does not improve it further.

### 3.5 Generalizability: customer-level split

With a hash of customer_id (80 / 10 / 10; no customer in two splits) Books is also in the
test split (20,558 test reviews): logistic regression 0.742 [0.734, 0.750], hashing + SGD
0.751 [0.743, 0.760]. Books is the hardest category (logistic regression 0.668 vs 0.739 to
0.760 for the others). Book reviews often describe the story and characters, so their
sentiment words may be about the book's content rather than the customer's opinion (a likely reason, not
tested here).

### 3.6 Run on AWS Academy Learner Lab (Athena backend)

`BACKEND=athena bash scripts/run_pipeline.sh` on a SageMaker notebook instance (ml.t3.large):

1. Athena CTAS from the TSV table to the Parquet table: 39 s. `COUNT(*)` by category in
   Athena gives exactly the counts of the local ingestion (20,486,732 reviews).
2. The 17 EDA queries (`reports/athena/`) take 72 s in total on the 20 million reviews in
   S3. The rating distribution is identical to the local scan. `APPROX_DISTINCT` (Athena's
   HyperLogLog, standard error 2.3%) gives 9,525,933 customers against 9,614,415 exact.
3. The Athena hash sample is identical to the local one (same rows by split and category,
   same distinct customers and products), so the models are trained on the same data.
4. All model results match the local run to the third decimal; all 48 tests pass.

## 4. How to run

### 4.1 AWS Academy Learner Lab (SageMaker notebook instance, Athena backend)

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
export ARS_BUCKET=<your Lab bucket>
bash scripts/download_data.sh                # Kaggle -> s3://$ARS_BUCKET/final-project/tsv/
BACKEND=athena bash scripts/run_pipeline.sh  # Athena CTAS, Athena EDA, Athena sample, models
```

With the Athena backend the 20 million reviews stay in S3: ingestion (CTAS), EDA and the hash
sample run in Athena, and only the 1% sample (about 205,000 reviews) is copied to the
notebook instance. The out-of-core model M3 streams the whole Parquet table five times; it
runs with `ONLINE=1` (from S3) or with the local backend.

### 4.2 Local backend (Linux or laptop with about 25 GB of free disk)

```bash
uv sync --locked
SOURCE=kaggle make download      # the four files from Kaggle into data/raw
bash scripts/run_pipeline.sh     # ingest, EDA, sample, models, tests
make mlflow                      # laptop: http://127.0.0.1:5000 ; SageMaker: <notebook URL>/proxy/5000/
```

Single steps: `make ingest`, `make eda`, `make benchmark`, `make athena-eda`, `make sample`,
`make train`, `make online`, `make imbalance`, `make evaluate MODEL=logistic_regression`,
`make test`, `make lint`. Customer-level split:
`ARS_CONFIG=configs/config_customer_split.yaml` before `sample`, `train` and `evaluate`.

Predict from the command line or with the FastAPI service:

```bash
uv run python -m amazon_review_sentiment.predict "The charger stopped working, waste of money!"
make api                         # http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"headline": "Disappointing", "body": "Stopped working after two days."}'
```

## 5. Project structure

```text
amazon-review-sentiment/
├── .github/workflows/ci.yml
├── configs/config.yaml  config_cpu_transformer.yaml  config_customer_split.yaml
├── data/{raw,processed,samples}/        (not in Git)
├── notebooks/01_data_quality.ipynb  02_eda.ipynb  03_statistical_models.ipynb
│             04_transformer_models.ipynb
├── src/amazon_review_sentiment/
│   ├── __init__.py  config.py  connect.py  athena_sql.py
│   ├── ingest.py  preprocess.py  eda.py  sample.py
│   ├── train.py  train_online.py  train_transformer.py  imbalance.py
│   ├── evaluate.py  predict.py  api.py
├── tests/{unit,integration,fixtures}/
├── scripts/download_data.sh  kaggle_to_s3.py  run_pipeline.sh  build_notebooks.py
├── reports/  reports/figures/  reports/athena/  reports/customer_split/
├── models/                              (not in Git)
├── .gitignore  .python-version  Makefile  pyproject.toml  uv.lock
├── STAT5293_FinalReport_Yuxuan_Ji.pdf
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
2. The data end in 2015; Books covers 1995-2005 only, so the temporal test split has no
   Books reviews (checked with the customer-level split).
3. Reviews of one customer or product are not independent; intervals use a cluster
   bootstrap over customers.
