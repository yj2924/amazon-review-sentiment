"""Large-scale exploratory data analysis without loading the whole dataset into memory.

The Parquet dataset is scanned in record batches (pyarrow.dataset), and every statistic
is updated batch by batch:

- exact review count, rating distribution, missingness proportions
- unique customers / products with HyperLogLog (approximate, fixed memory)
- duplicate reviews via hashing of the review text
- review length histogram and approximate quantiles
- rating by product category and by verified purchase (contingency table, Cramer's V)
- monthly review volume and mean rating
- helpfulness proportion

- customer activity (heavy tail) and product popularity
- exact vs approximate distinct counts (own HyperLogLog, datasketch HyperLogLog) benchmark

With hundreds of millions of rows p-values are almost always tiny, so the report focuses on
effect sizes (Cramer's V, differences in proportions with confidence intervals).
The same questions are answered directly on S3 with Athena (athena_sql.eda_queries):

    uv run python -m amazon_review_sentiment.eda                     # local Parquet scan
    uv run python -m amazon_review_sentiment.eda --backend athena    # Athena (Learner Lab)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import xxhash  # noqa: E402

from amazon_review_sentiment.config import load_config  # noqa: E402


# ------------------------------------------------------------------------------ HyperLogLog
def hash64(value: str) -> int:
    """Unsigned 64-bit xxhash of a string (the hash family Athena uses, stable everywhere)."""
    return xxhash.xxh64_intdigest(value.encode("utf-8"))


def _hash_array(values: pd.Series) -> np.ndarray:
    """xxhash64 of every string in a Series, as a uint64 array."""
    h = xxhash.xxh64_intdigest
    return np.fromiter((h(v.encode("utf-8")) for v in values), dtype=np.uint64, count=len(values))


def _add_pairs(target: dict, keys: pd.Series, values: pd.Series) -> None:
    """target[key][value] += count, from two aligned Series (vectorized)."""
    counts = pd.Series(1, index=pd.MultiIndex.from_arrays([keys.to_numpy(), values.to_numpy()]))
    for (k, v), c in counts.groupby(level=[0, 1]).sum().items():
        target[k if not isinstance(k, np.generic) else k.item()][int(v)] += int(c)


class HyperLogLog:
    """HyperLogLog cardinality estimator with 2**p registers.

    Relative standard error is about 1.04 / sqrt(2**p) (0.8% for p = 14), using
    2**p small registers instead of storing every distinct value.
    """

    def __init__(self, p: int = 14) -> None:
        if not 4 <= p <= 18:
            raise ValueError("p must be between 4 and 18")
        self.p = p
        self.m = 1 << p
        self.registers = np.zeros(self.m, dtype=np.uint8)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, value: str) -> None:
        h = hash64(value)
        idx = h >> (64 - self.p)
        rest = (h << self.p) & ((1 << 64) - 1)
        rank = (64 - self.p) + 1 if rest == 0 else (64 - rest.bit_length()) + 1
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def update(self, values) -> None:
        for v in values:
            if v is not None:
                self.add(str(v))

    def update_hashes(self, hashes: np.ndarray) -> None:
        """Add values given as precomputed unsigned 64-bit hashes (vectorized add())."""
        h = np.asarray(hashes, dtype=np.uint64)
        if h.size == 0:
            return
        idx = (h >> np.uint64(64 - self.p)).astype(np.int64)
        rest = h << np.uint64(self.p)
        # rank = position of the first 1-bit in the remaining 64 - p bits (1-based)
        bitlen = np.zeros(h.size, dtype=np.int64)
        nz = rest != 0
        bitlen[nz] = np.floor(np.log2(rest[nz].astype(np.float64))).astype(np.int64) + 1
        # float rounding can overstate the bit length by one just below a power of two
        fix = nz & ((rest >> np.maximum(bitlen - 1, 0).astype(np.uint64)) == 0)
        bitlen[fix] -= 1
        rank = np.where(nz, 64 - bitlen + 1, 64 - self.p + 1).astype(np.uint8)
        np.maximum.at(self.registers, idx, rank)

    def merge(self, other: HyperLogLog) -> None:
        if other.p != self.p:
            raise ValueError("cannot merge sketches with different precision")
        np.maximum(self.registers, other.registers, out=self.registers)

    def estimate(self) -> float:
        raw = self.alpha * self.m**2 / float(np.sum(2.0 ** (-self.registers.astype(float))))
        zeros = int(np.count_nonzero(self.registers == 0))
        if raw <= 2.5 * self.m and zeros > 0:  # small-range correction (linear counting)
            return self.m * math.log(self.m / zeros)
        return raw

    @property
    def standard_error(self) -> float:
        return 1.04 / math.sqrt(self.m)


def benchmark_cardinality(values: list[str], p: int = 14) -> dict:
    """Exact distinct count (a Python set) vs own HyperLogLog vs datasketch HyperLogLog."""
    import sys

    from datasketch import HyperLogLog as DSHyperLogLog

    t0 = time.perf_counter()
    exact_set = set(values)
    exact = len(exact_set)
    t_exact = time.perf_counter() - t0
    set_bytes = sys.getsizeof(exact_set) + sum(sys.getsizeof(v) for v in exact_set)
    t0 = time.perf_counter()
    hll = HyperLogLog(p)
    hll.update(values)
    est = hll.estimate()
    t_hll = time.perf_counter() - t0
    t0 = time.perf_counter()
    ds_hll = DSHyperLogLog(p=p)
    for v in values:
        ds_hll.update(str(v).encode("utf-8"))
    ds_est = ds_hll.count()
    t_ds = time.perf_counter() - t0
    return {
        "exact": exact,
        "hll_estimate": round(est),
        "relative_error": abs(est - exact) / exact if exact else 0.0,
        "datasketch_estimate": round(ds_est),
        "datasketch_relative_error": abs(ds_est - exact) / exact if exact else 0.0,
        "hll_expected_se": hll.standard_error,
        "seconds_exact": t_exact,
        "seconds_hll": t_hll,
        "seconds_datasketch": t_ds,
        "hll_memory_bytes": int(hll.registers.nbytes),
        "exact_set_memory_bytes": int(set_bytes),
    }


# --------------------------------------------------------------------------- effect sizes
def cramers_v(table: np.ndarray) -> float:
    """Cramer's V for an r x c contingency table (0 = no association, 1 = perfect)."""
    table = np.asarray(table, dtype=float)
    n = table.sum()
    if n == 0:
        return 0.0
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((table - expected) ** 2 / expected)
    k = min(table.shape) - 1
    return float(math.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def proportion_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson confidence interval for a proportion: (estimate, low, high)."""
    if n == 0:
        return (float("nan"),) * 3
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, centre - half, centre + half


# ------------------------------------------------------------------------------ main scan
LENGTH_BINS = np.array([0, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 10**9])
# character-length bins for approximate quantiles of LENGTH(review_body) by star rating
CHAR_BINS = np.unique(np.round(np.logspace(0, 5, 400)).astype(int))
COLUMNS = [
    "review_id",
    "customer_id",
    "product_id",
    "product_parent",
    "product_category",
    "star_rating",
    "helpful_votes",
    "total_votes",
    "vine",
    "verified_purchase",
    "review_headline",
    "review_body",
    "review_date",
]


def _quantile_from_hist(counts: np.ndarray, edges: np.ndarray, q: float) -> int:
    """Upper edge of the histogram bin that contains the q-quantile."""
    cum = np.cumsum(counts) / max(counts.sum(), 1)
    return int(edges[1:][min(np.searchsorted(cum, q), len(edges) - 2)])


def run_eda(processed_path: str, batch_size: int = 100_000) -> dict:
    """Scan the Parquet dataset batch by batch and return all EDA statistics."""
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    n = 0
    missing = Counter()
    ratings = Counter()
    by_category: dict[str, Counter] = defaultdict(Counter)
    by_verified: dict[str, Counter] = defaultdict(Counter)
    by_vine: dict[str, Counter] = defaultdict(Counter)
    purchase_vine: dict[tuple[str, str], Counter] = defaultdict(Counter)
    help_by_rating: dict[int, Counter] = defaultdict(Counter)
    yearly_label: dict[int, Counter] = defaultdict(Counter)
    cat_customer_hashes: dict[str, list] = defaultdict(list)
    cat_hll: dict[str, HyperLogLog] = defaultdict(HyperLogLog)
    monthly_n: Counter = Counter()
    monthly_sum: Counter = Counter()
    monthly_neg: Counter = Counter()
    yearly_cat: dict[str, Counter] = defaultdict(Counter)
    length_hist = np.zeros(len(LENGTH_BINS) - 1, dtype=np.int64)
    char_hist = {r: np.zeros(len(CHAR_BINS) - 1, dtype=np.int64) for r in range(1, 6)}
    char_sum = Counter()
    # 64-bit hashes kept in numpy arrays: exact distinct counts via np.unique use 8 bytes per
    # row instead of a Python string per row (the chance of a hash collision among 2e7
    # values is about 1e-5)
    text_hashes: list = []
    review_hashes: list = []
    customer_hashes: list = []
    per_product: Counter = Counter()
    product_cat: dict[str, str] = {}
    voted = helpful_pos = helpful_votes = total_votes = 0
    hll_customers, hll_products = HyperLogLog(), HyperLogLog()
    first_date = last_date = None

    for batch in dataset.to_batches(columns=COLUMNS, batch_size=batch_size):
        df = batch.to_pandas()
        n += len(df)
        df["product_category"] = df["product_category"].astype(str)
        for c in COLUMNS:
            col = df[c]
            miss = col.isna()
            if col.dtype == object or str(col.dtype).startswith("string"):
                miss = miss | (col.fillna("").astype(str).str.strip() == "")
            missing[c] += int(miss.sum())
        r = df["star_rating"].astype(int)
        ratings.update(r.value_counts().to_dict())
        vp = df["verified_purchase"].fillna("NA").astype(str)
        vi = df["vine"].fillna("NA").astype(str)
        _add_pairs(by_category, df["product_category"], r)
        _add_pairs(by_verified, vp, r)
        _add_pairs(by_vine, vi, r)
        _add_pairs(purchase_vine, pd.Series(list(zip(vp, vi, strict=True))), r)
        cust = df["customer_id"].astype(str)
        cust_h = _hash_array(cust)
        customer_hashes.append(cust_h)
        for cat in df["product_category"].unique():
            sel = (df["product_category"] == cat).to_numpy()
            cat_customer_hashes[str(cat)].append(cust_h[sel])
            cat_hll[str(cat)].update_hashes(cust_h[sel])
        voted_rows = (df["total_votes"] > 0) & df["helpful_votes"].between(0, df["total_votes"])
        hv = df.loc[voted_rows, ["helpful_votes", "total_votes"]].astype("int64")
        hv["x"] = r[voted_rows].to_numpy()
        hv["ratio"] = (1e6 * hv["helpful_votes"] / hv["total_votes"]).round().astype("int64")
        for x, g in hv.groupby("x"):
            h = help_by_rating[int(x)]
            h["n"] += len(g)
            h["helpful"] += int(g["helpful_votes"].sum())
            h["total"] += int(g["total_votes"].sum())
            h["ratio_sum_x1e6"] += int(g["ratio"].sum())
        dates = pd.to_datetime(df["review_date"])
        first_date = min(filter(None, [first_date, dates.min()]))
        last_date = max(filter(None, [last_date, dates.max()]))
        month = dates.dt.strftime("%Y-%m")
        monthly_n.update(month.value_counts().to_dict())
        monthly_sum.update(r.groupby(month.to_numpy()).sum().to_dict())
        monthly_neg.update((r <= 2).astype(int).groupby(month.to_numpy()).sum().to_dict())
        years = dates.dt.year.astype(int)
        _add_pairs(yearly_cat, df["product_category"], years)
        lab = np.where(r <= 2, 0, np.where(r == 3, 1, 2))
        _add_pairs(yearly_label, years, pd.Series(lab, index=df.index))
        body = df["review_body"].fillna("")
        length_hist += np.histogram(body.str.split().str.len().to_numpy(), bins=LENGTH_BINS)[0]
        chars = body.str.len().to_numpy()
        for x in range(1, 6):
            sel = chars[(r == x).to_numpy()]
            char_hist[x] += np.histogram(sel, bins=CHAR_BINS)[0]
            char_sum[x] += int(sel.sum())
        heads = df["review_headline"].fillna("")
        text_hashes.append(_hash_array(heads + "\x1f" + body))
        review_hashes.append(_hash_array(df["review_id"].astype(str)))
        per_product.update(df["product_id"].value_counts().to_dict())
        product_cat.update(zip(df["product_id"], df["product_category"], strict=True))
        has_votes = df["total_votes"] > 0
        voted += int(has_votes.sum())
        helpful_pos += int((df.loc[has_votes, "helpful_votes"] > 0).sum())
        helpful_votes += int(df["helpful_votes"].sum())
        total_votes += int(df["total_votes"].sum())
        hll_customers.update_hashes(cust_h)
        hll_products.update(df["product_id"].tolist())

    levels = [1, 2, 3, 4, 5]
    verified_table = np.array([[by_verified[v][x] for x in levels] for v in sorted(by_verified)])
    category_table = np.array([[by_category[c][x] for x in levels] for c in sorted(by_category)])

    def cat_stats(c: str) -> dict:
        cnt = by_category[c]
        tot = sum(cnt.values())
        mean = sum(k * v for k, v in cnt.items()) / tot
        sd = math.sqrt(sum(v * (k - mean) ** 2 for k, v in cnt.items()) / max(tot - 1, 1))
        return {
            "n_reviews": tot,
            "mean_rating": mean,
            "sd_rating": sd,
            "negative_rate_ci95": proportion_ci(cnt[1] + cnt[2], tot),
            "neutral_rate_ci95": proportion_ci(cnt[3], tot),
            "positive_rate_ci95": proportion_ci(cnt[4] + cnt[5], tot),
        }

    _, cust_counts = np.unique(np.concatenate(customer_hashes), return_counts=True)
    cust_counts = np.sort(cust_counts)[::-1]
    _, review_counts = np.unique(np.concatenate(review_hashes), return_counts=True)
    _, text_counts = np.unique(np.concatenate(text_hashes), return_counts=True)
    prod_counts = np.array(sorted(per_product.values(), reverse=True))
    top1 = max(1, len(cust_counts) // 100)
    activity = Counter(cust_counts.tolist())
    exact_customers, exact_products = len(cust_counts), len(per_product)
    cat_exact = {c: int(np.unique(np.concatenate(v)).size) for c, v in cat_customer_hashes.items()}
    est_c, est_p = hll_customers.estimate(), hll_products.estimate()
    return {
        "n_reviews": n,
        "first_date": str(first_date.date()) if first_date is not None else None,
        "last_date": str(last_date.date()) if last_date is not None else None,
        "unique_customers_exact": exact_customers,
        "unique_customers_hll": round(est_c),
        "unique_customers_hll_rel_error": abs(est_c - exact_customers) / max(exact_customers, 1),
        "unique_products_exact": exact_products,
        "unique_products_hll": round(est_p),
        "unique_products_hll_rel_error": abs(est_p - exact_products) / max(exact_products, 1),
        "hll_relative_standard_error": hll_customers.standard_error,
        "duplicate_review_ids": int((review_counts - 1).sum()),
        "duplicate_review_texts": int((text_counts - 1).sum()),
        "rating_distribution": {int(k): ratings[k] for k in sorted(ratings)},
        "missing_proportion": {c: missing[c] / n for c in COLUMNS} if n else {},
        "review_length_words": {
            "bins": LENGTH_BINS.tolist(),
            "counts": length_hist.tolist(),
            "approx_median_upper_bound": _quantile_from_hist(length_hist, LENGTH_BINS, 0.5),
            "approx_p90_upper_bound": _quantile_from_hist(length_hist, LENGTH_BINS, 0.9),
        },
        "review_length_chars_by_rating": {
            x: {
                "mean": char_sum[x] / max(char_hist[x].sum(), 1),
                "q25": _quantile_from_hist(char_hist[x], CHAR_BINS, 0.25),
                "median": _quantile_from_hist(char_hist[x], CHAR_BINS, 0.50),
                "q75": _quantile_from_hist(char_hist[x], CHAR_BINS, 0.75),
                "q95": _quantile_from_hist(char_hist[x], CHAR_BINS, 0.95),
            }
            for x in levels
        },
        "rating_by_category": {c: dict(by_category[c]) for c in sorted(by_category)},
        "category_stats": {c: cat_stats(c) for c in sorted(by_category)},
        "cramers_v_category_rating": cramers_v(category_table) if len(category_table) > 1 else None,
        "rating_by_verified_purchase": {v: dict(by_verified[v]) for v in sorted(by_verified)},
        "cramers_v_verified_rating": cramers_v(verified_table) if len(verified_table) > 1 else None,
        "positive_share_by_verified_ci95": {
            v: proportion_ci(by_verified[v][4] + by_verified[v][5], sum(by_verified[v].values()))
            for v in sorted(by_verified)
        },
        "monthly": {
            m: {
                "n": monthly_n[m],
                "mean_rating": monthly_sum[m] / monthly_n[m],
                "negative_rate": monthly_neg[m] / monthly_n[m],
            }
            for m in sorted(monthly_n)
        },
        "yearly_by_category": {c: dict(sorted(yearly_cat[c].items())) for c in sorted(yearly_cat)},
        "customer_activity": {
            "reviews_per_customer_distribution": {
                str(k): activity[k] for k in sorted(activity) if k <= 10
            },
            "customers_with_more_than_10": sum(v for k, v in activity.items() if k > 10),
            "max_reviews_one_customer": int(cust_counts[0]) if len(cust_counts) else 0,
            "share_customers_single_review": activity[1] / max(len(cust_counts), 1),
            "share_reviews_top1pct_customers": float(cust_counts[:top1].sum() / max(n, 1)),
        },
        "product_popularity": {
            "top10_products": [
                {"product_id": p, "category": product_cat.get(p), "n_reviews": c}
                for p, c in per_product.most_common(10)
            ],
            "share_reviews_top10_products": float(prod_counts[:10].sum() / max(n, 1)),
            "share_products_single_review": float((prod_counts == 1).mean())
            if len(prod_counts)
            else 0.0,
        },
        "helpfulness": {
            "share_reviews_with_votes": voted / max(n, 1),
            "helpful_share_among_voted_ci95": proportion_ci(helpful_pos, voted),
            "helpful_vote_ratio": helpful_votes / max(total_votes, 1),
            "by_star_rating": {
                x: {
                    "n_voted_reviews": h["n"],
                    "mean_helpful_ratio": h["ratio_sum_x1e6"] / 1e6 / max(h["n"], 1),
                    "pooled_ratio": h["helpful"] / max(h["total"], 1),
                }
                for x, h in sorted(help_by_rating.items())
            },
        },
        "rating_by_vine": {v: dict(by_vine[v]) for v in sorted(by_vine)},
        "purchase_vine": [
            {
                "verified_purchase": vp,
                "vine": vi,
                "n_reviews": sum(c.values()),
                "mean_rating": sum(k * v for k, v in c.items()) / sum(c.values()),
                "negative_rate": (c[1] + c[2]) / sum(c.values()),
            }
            for (vp, vi), c in sorted(purchase_vine.items(), key=lambda kv: -sum(kv[1].values()))
        ],
        "yearly_label_share": {
            y: {
                "n": sum(c.values()),
                "negative": c[0] / sum(c.values()),
                "neutral": c[1] / sum(c.values()),
                "positive": c[2] / sum(c.values()),
            }
            for y, c in sorted(yearly_label.items())
        },
        "customers_by_category_exact_vs_hll": {
            c: {
                "exact": cat_exact[c],
                "hll": round(cat_hll[c].estimate()),
                "relative_error": abs(cat_hll[c].estimate() - cat_exact[c]) / max(cat_exact[c], 1),
            }
            for c in sorted(cat_exact)
        },
    }


def benchmark(processed_path: str) -> dict:
    """Benchmark exact vs approximate distinct counts on customer_id and product_id."""
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["customer_id", "product_id"])
    return {
        col: benchmark_cardinality([str(v) for v in table.column(col).to_pylist()])
        for col in ["customer_id", "product_id"]
    }


def make_figures(stats: dict, figures_dir: str) -> list[str]:
    """Rating distribution, ratings by category, review length and monthly trends."""
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    blue, orange = "#2a6f97", "#f47230"

    fig, ax = plt.subplots(figsize=(5, 3.5))
    dist = stats["rating_distribution"]
    total = sum(dist.values())
    ax.bar([str(k) for k in dist], [v / total for v in dist.values()], color=blue)
    ax.set_xlabel("star rating")
    ax.set_ylabel("proportion of reviews")
    ax.set_title("Distribution of Amazon review ratings")
    fig.tight_layout()
    paths.append(str(out / "rating_distribution.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    cats = list(stats["rating_by_category"])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    width = 0.8 / max(len(cats), 1)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
    for i, c in enumerate(cats):
        cnt = stats["rating_by_category"][c]
        tot = sum(cnt.values())
        xs = np.arange(5) + (i - (len(cats) - 1) / 2) * width
        ax.bar(
            xs,
            [cnt.get(k, 0) / tot for k in range(1, 6)],
            width=width,
            label=c,
            color=colors[i % len(colors)],
            edgecolor="white",
        )
    ax.set_xticks(range(5), [str(k) for k in range(1, 6)])
    ax.set_xlabel("star rating")
    ax.set_ylabel("proportion within category")
    ax.set_title("Rating distribution by product category")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(str(out / "rating_by_category.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    lens = stats["review_length_words"]
    labels = [f"<={b}" for b in lens["bins"][1:-1]] + [f">{lens['bins'][-2]}"]
    ax.bar(labels, lens["counts"], color=blue)
    ax.set_xlabel("review body length (words)")
    ax.set_ylabel("reviews")
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Review length")
    fig.tight_layout()
    paths.append(str(out / "review_length.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    if stats["monthly"]:
        months = pd.to_datetime(list(stats["monthly"]))
        vals = list(stats["monthly"].values())
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
        ax1.plot(months, [v["n"] for v in vals], color=blue)
        ax1.set_ylabel("reviews per month")
        ax1.set_title("Monthly review volume and share of negative reviews")
        ax2.plot(months, [v["negative_rate"] for v in vals], color=orange)
        ax2.set_ylabel("share 1-2 stars")
        for a in (ax1, ax2):
            a.grid(axis="y", color="#e5e5e5")
        fig.tight_layout()
        paths.append(str(out / "monthly_trend.png"))
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)
    return paths


def plot_label_levels(stats: dict, figures_dir: str) -> str:
    """Bar chart of the 3-level recoding used as the label: 1-2 / 3 / 4-5 stars."""
    by_star = {int(k): v for k, v in stats["rating_distribution"].items()}
    total = sum(by_star.values())
    levels = {
        "negative\n(1-2 stars)": by_star.get(1, 0) + by_star.get(2, 0),
        "neutral\n(3 stars)": by_star.get(3, 0),
        "positive\n(4-5 stars)": by_star.get(4, 0) + by_star.get(5, 0),
    }
    shares = [v / total for v in levels.values()]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(list(levels), shares, color=["#c0392b", "#7f8c8d", "#2a6f97"])
    for b, sh in zip(bars, shares, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, sh + 0.01, f"{100 * sh:.1f}%", ha="center")
    ax.set_ylim(0, max(shares) * 1.15)
    ax.set_ylabel("proportion of reviews")
    ax.set_title("3-level sentiment label (recoded star rating)")
    fig.tight_layout()
    path = Path(figures_dir) / "rating_3level.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def run_athena_eda(out_dir: str) -> dict:
    """Run the EDA queries in Athena (Learner Lab) and save each result as CSV."""
    import amazon_review_sentiment.connect as conn
    from amazon_review_sentiment.athena_sql import eda_queries

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    for name, sql in eda_queries(conn.TABLE).items():
        t0 = time.perf_counter()
        df = conn.query(sql)
        timings[name] = round(time.perf_counter() - t0, 2)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name} ({timings[name]} s)\n", df.head(10))
    return timings


def athena_stats(csv_dir: str) -> dict:
    """Turn the Athena EDA result files into the statistics used by make_figures."""
    d = Path(csv_dir)
    rating = pd.read_csv(d / "rating_distribution.csv")
    cat = pd.read_csv(d / "category_rating_counts.csv")
    words = pd.read_csv(d / "length_words_hist.csv").set_index("bin")["n"]
    monthly = pd.read_csv(d / "monthly_trends.csv").dropna(subset=["month"])
    months = pd.to_datetime(monthly["month"]).dt.strftime("%Y-%m")
    return {
        "rating_distribution": {
            int(k): int(v) for k, v in zip(rating.star_rating, rating.n, strict=True)
        },
        "rating_by_category": {
            str(c): {int(k): int(v) for k, v in zip(g.star_rating, g.n, strict=True)}
            for c, g in cat.groupby("product_category")
        },
        "review_length_words": {
            "bins": LENGTH_BINS.tolist(),
            "counts": [int(words.get(i, 0)) for i in range(len(LENGTH_BINS) - 1)],
        },
        "monthly": {
            m: {"n": int(n), "mean_rating": float(mr), "negative_rate": float(nr)}
            for m, n, mr, nr in zip(
                months, monthly.n_reviews, monthly.mean_rating, monthly.negative_rate, strict=True
            )
        },
    }


def benchmark_sample(sample_path: str) -> dict:
    """Exact vs HyperLogLog distinct counts on the hash sample (fits in memory everywhere)."""
    df = pd.read_parquet(sample_path, columns=["customer_id", "product_id"])
    return {c: benchmark_cardinality(df[c].astype(str).tolist()) for c in df.columns}


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Out-of-core EDA")
    parser.add_argument("--backend", choices=["local", "athena"], default="local")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    parser.add_argument("--benchmark", action="store_true", help="exact vs HyperLogLog timing")
    parser.add_argument(
        "--benchmark-sample",
        action="store_true",
        help="exact vs HyperLogLog on the hash sample (Learner Lab, after sample.py)",
    )
    args = parser.parse_args(argv)
    reports = Path(cfg["paths"]["reports"])
    if args.backend == "athena":
        csv_dir = reports / "athena"
        timings = run_athena_eda(str(csv_dir))
        (csv_dir / "query_seconds.json").write_text(json.dumps(timings, indent=2))
        stats = athena_stats(str(csv_dir))
        (csv_dir / "eda_athena_summary.json").write_text(json.dumps(stats, indent=2))
        make_figures(stats, cfg["paths"]["figures"])
        plot_label_levels(stats, cfg["paths"]["figures"])
        return
    if args.benchmark_sample:
        result = benchmark_sample(cfg["data"]["sample_path"])
        (reports / "cardinality_benchmark_sample.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return
    stats = run_eda(args.processed_path)
    if args.benchmark:
        stats["cardinality_benchmark"] = benchmark(args.processed_path)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "eda_summary.json").write_text(json.dumps(stats, indent=2, default=str))
    make_figures(stats, cfg["paths"]["figures"])
    plot_label_levels(stats, cfg["paths"]["figures"])
    keys = ["n_reviews", "unique_customers_exact", "unique_customers_hll", "rating_distribution"]
    print(json.dumps({k: stats[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
