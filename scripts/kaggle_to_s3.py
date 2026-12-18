"""Stream Amazon Reviews files from Kaggle into S3 without touching the local disk.

The assigned categories are not in the class bucket (s3://demoawsbucket-1111/amazon_reviews_us
holds only the Hw3 files), so the files are taken from the Kaggle dataset named in the project
template. Each zip file is downloaded, unzipped and uploaded to S3 as a stream, so it also
works in AWS CloudShell (1 GB home directory) or on a small notebook disk.

    pip install --user boto3 requests stream-unzip
    python3 scripts/kaggle_to_s3.py --bucket <your bucket> --prefix final-project/tsv/

    # test without S3: write the unzipped file to a local folder
    python3 scripts/kaggle_to_s3.py --local-out /tmp/check --files Automotive_v1_00
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import requests
from stream_unzip import stream_unzip

KAGGLE = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "cynthiarempel/amazon-us-customer-reviews-dataset/"
)
FILES = ["Automotive_v1_00", "Books_v1_02", "Toys_v1_00", "Wireless_v1_00"]


class GeneratorReader(io.RawIOBase):
    """File-like object over an iterator of bytes chunks (for boto3 upload_fileobj)."""

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.buffer = b""
        self.total = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self.buffer:
            try:
                self.buffer = next(self.chunks)
            except StopIteration:
                return 0
        n = min(len(b), len(self.buffer))
        b[:n] = self.buffer[:n]
        self.buffer = self.buffer[n:]
        self.total += n
        return n


def unzipped_chunks(name: str):
    """Yield the bytes of the single TSV file inside the Kaggle zip of `name`."""
    url = f"{KAGGLE}amazon_reviews_us_{name}.tsv"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        for _file_name, _size, chunks in stream_unzip(r.iter_content(chunk_size=1 << 20)):
            yield from chunks


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bucket", help="target S3 bucket")
    p.add_argument("--prefix", default="final-project/tsv/", help="target S3 prefix")
    p.add_argument("--files", nargs="+", default=FILES)
    p.add_argument("--local-out", help="write to this local folder instead of S3 (testing)")
    a = p.parse_args(argv)
    if not a.bucket and not a.local_out:
        p.error("give --bucket (S3) or --local-out (local test)")
    for name in a.files:
        key = f"amazon_reviews_us_{name}.tsv"
        t0 = time.time()
        reader = GeneratorReader(unzipped_chunks(name))
        if a.local_out:
            out = Path(a.local_out)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / key, "wb") as f:
                while chunk := reader.read(1 << 20):
                    f.write(chunk)
            target = str(out / key)
        else:
            import boto3
            from boto3.s3.transfer import TransferConfig

            cfg = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=4)
            boto3.client("s3").upload_fileobj(
                io.BufferedReader(reader, buffer_size=8 << 20), a.bucket, a.prefix + key, Config=cfg
            )
            target = f"s3://{a.bucket}/{a.prefix}{key}"
        mb = reader.total / 1e6
        print(f"{target}: {mb:,.0f} MB in {time.time() - t0:,.0f} s", flush=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
