#!/usr/bin/env bash
# Get the raw Amazon Reviews TSV files of the assigned product categories into data/raw/.
#
# (a) From the S3 bucket used in Lectures 10-11 / Hw3 (Learner Lab):
#       REVIEWS_S3_URI=s3://<bucket>/amazon-reviews-pds/tsv/ bash scripts/download_data.sh
# (b) From Kaggle, as in Lecture 10 (laptop), and optionally copy them to S3:
#       SOURCE=kaggle bash scripts/download_data.sh
#       SOURCE=kaggle UPLOAD_S3_URI=s3://<bucket>/amazon-reviews-pds/tsv/ bash scripts/download_data.sh
set -euo pipefail

DEST="${DEST:-data/raw}"
CATEGORIES="${CATEGORIES:-Digital_Software Digital_Video_Games Gift_Card}"
KAGGLE="https://www.kaggle.com/api/v1/datasets/download/cynthiarempel/amazon-us-customer-reviews-dataset"
mkdir -p "$DEST"

if [[ "${SOURCE:-s3}" == "kaggle" ]]; then
  for c in $CATEGORIES; do
    f="amazon_reviews_us_${c}_v1_00.tsv"
    if [[ ! -s "$DEST/$f" ]]; then
      echo "downloading $f"
      curl -fL --retry 3 -o "$DEST/$f.zip" "$KAGGLE/$f"
      unzip -o -q "$DEST/$f.zip" -d "$DEST" && rm "$DEST/$f.zip"
    fi
  done
  if [[ -n "${UPLOAD_S3_URI:-}" ]]; then
    aws s3 cp "$DEST" "$UPLOAD_S3_URI" --recursive --exclude "*" --include "*.tsv*"
  fi
else
  : "${REVIEWS_S3_URI:?Set REVIEWS_S3_URI, e.g. s3://<bucket>/amazon-reviews-pds/tsv/}"
  aws s3 ls "$REVIEWS_S3_URI" --recursive --human-readable --summarize
  aws s3 sync "$REVIEWS_S3_URI" "$DEST" --exclude "*" --include "*.tsv*" --only-show-errors
fi
ls -lh "$DEST"
