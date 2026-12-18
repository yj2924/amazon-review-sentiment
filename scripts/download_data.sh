#!/usr/bin/env bash
# Get the Amazon Reviews TSV files of the four assigned product categories
# (Automotive, Books, Toys, Wireless; Books is the single file Books_v1_02 of the course data).
#
# (a) Learner Lab (default): the class bucket (Lectures 10-11, Hw3) only holds the Hw3 files, so
#     the four files are streamed from Kaggle (the source named in the project template)
#     straight into your bucket with scripts/kaggle_to_s3.py. Nothing is written to local disk.
#       export ARS_BUCKET=<your bucket>
#       bash scripts/download_data.sh
#     SOURCE=class copies from the class bucket instead, if the files are put there.
# (b) From Kaggle, as in Lecture 10 (laptop or a large disk), and optionally copy them to S3:
#       SOURCE=kaggle bash scripts/download_data.sh
#       SOURCE=kaggle UPLOAD_S3_URI=s3://<bucket>/amazon-reviews-pds/tsv/ bash scripts/download_data.sh
# (c) Copy files that are already in S3 to the local data/raw folder:
#       SOURCE=s3 REVIEWS_S3_URI=s3://<bucket>/amazon-reviews-pds/tsv/ bash scripts/download_data.sh
set -euo pipefail

FILES="${FILES:-Automotive_v1_00 Books_v1_02 Toys_v1_00 Wireless_v1_00}"
CLASS_URI="${CLASS_URI:-s3://demoawsbucket-1111/amazon_reviews_us/}"
TSV_PREFIX="${TSV_PREFIX:-final-project/tsv/}"
DEST="${DEST:-data/raw}"
KAGGLE="https://www.kaggle.com/api/v1/datasets/download/cynthiarempel/amazon-us-customer-reviews-dataset"
SOURCE="${SOURCE:-kaggle_s3}"

if [[ "$SOURCE" == "kaggle_s3" ]]; then
  : "${ARS_BUCKET:?Set ARS_BUCKET to your S3 bucket name}"
  python3 -m pip install -q boto3 requests stream-unzip || python3 -m pip install --user -q boto3 requests stream-unzip
  python3 "$(dirname "$0")/kaggle_to_s3.py" --bucket "$ARS_BUCKET" --prefix "$TSV_PREFIX" --files $FILES
  aws s3 ls "s3://${ARS_BUCKET}/${TSV_PREFIX}" --human-readable --summarize
elif [[ "$SOURCE" == "class" ]]; then
  : "${ARS_BUCKET:?Set ARS_BUCKET to your S3 bucket name}"
  TARGET="s3://${ARS_BUCKET}/${TSV_PREFIX}"
  listing=$(aws s3 ls "$CLASS_URI")
  for f in $FILES; do
    # the class bucket may hold the file as .tsv or .tsv.gz
    name=$(echo "$listing" | awk '{print $4}' | grep -E "amazon_reviews_us_${f}\.tsv(\.gz)?$" | head -1 || true)
    if [[ -z "$name" ]]; then
      echo "NOT FOUND in $CLASS_URI: amazon_reviews_us_${f}.tsv(.gz)" >&2
      exit 1
    fi
    echo "copying $name -> $TARGET"
    aws s3 cp "${CLASS_URI}${name}" "${TARGET}${name}" --only-show-errors
  done
  aws s3 ls "$TARGET" --human-readable --summarize
elif [[ "$SOURCE" == "kaggle" ]]; then
  mkdir -p "$DEST"
  for f in $FILES; do
    t="amazon_reviews_us_${f}.tsv"
    if [[ ! -s "$DEST/$t" ]]; then
      echo "downloading $t"
      curl -fL --retry 3 -o "$DEST/$t.zip" "$KAGGLE/$t"
      unzip -o -q "$DEST/$t.zip" -d "$DEST" && rm "$DEST/$t.zip"
    fi
  done
  if [[ -n "${UPLOAD_S3_URI:-}" ]]; then
    aws s3 cp "$DEST" "$UPLOAD_S3_URI" --recursive --exclude "*" --include "*.tsv*"
  fi
  ls -lh "$DEST"
else
  : "${REVIEWS_S3_URI:?Set REVIEWS_S3_URI, e.g. s3://<bucket>/amazon-reviews-pds/tsv/}"
  mkdir -p "$DEST"
  aws s3 sync "$REVIEWS_S3_URI" "$DEST" --exclude "*" --include "*.tsv*" --only-show-errors
  ls -lh "$DEST"
fi
