#!/usr/bin/env python3
"""
Build the CIS 5300 review-helpfulness dataset from Amazon Reviews 2023 (raw review files).

Label:  helpful_vote >= 3 -> True,  helpful_vote == 0 -> False,  1-2 votes are dropped.
Sampling: 50/50 True/False inside every (cohort, year, split).
Splits:   main data is split by PRODUCT (parent_asin hash): 80% train / 10% dev / 10% test.
          Shifted test sets only use products that were never in train/dev.
Dedup:    identical (title + text) is kept only once across ALL splits and cohorts.

Usage (full run, needs internet; each category file is one streaming pass):
    python3 build_dataset.py --out data
Use a local copy if you downloaded the files yourself (recommended for the huge Electronics file):
    python3 build_dataset.py --out data --src Electronics=/path/Electronics.jsonl.gz \
        --src Books=/path/Books.jsonl.gz --src Home_and_Kitchen=... --src Beauty_and_Personal_Care=...
Quick smoke test:
    python3 build_dataset.py --out data_smoke --scale 0.02 --max-lines 300000
Pack:
    python3 build_dataset.py --out data --pack     (also writes data.tar.gz)
"""
import argparse, gzip, hashlib, io, json, math, os, random, re, sys, tarfile, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# Streamed straight from HuggingFace (plain .jsonl, nothing is stored on disk). One full pass per category,
# because the files are not sorted by year. Resumes automatically if the connection drops.
BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/{}.jsonl"
META_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{}.jsonl"
VOTE_RE = re.compile(r'"helpful_votes?":\s*(\d+)')
TS_RE = re.compile(r'"(?:sort_)?timestamp":\s*(\d+)')
SEED = 530
OVERSAMPLE = 1.2  # collect extra so that deduplication does not leave a bucket short
POS_MIN_VOTES = 3

# name, category, years, quota per split (total reviews, split evenly over years and labels),
# fixed_split: shifted test sets always go to "test"
COHORTS = [
    dict(name="electronics_2015_2018", cat="Electronics", years=[2015, 2016, 2017, 2018],
         quota={"train": 24000, "dev": 3000, "test": 3000}),
    dict(name="electronics_2012_2014", cat="Electronics", years=[2012, 2013, 2014],
         quota={"train": 24000, "dev": 3000}),
    dict(name="electronics_2019_2020", cat="Electronics", years=[2019, 2020],
         quota={"train": 24000, "dev": 3000}),
    dict(name="shift_electronics_2021", cat="Electronics", years=[2021],
         quota={"test": 5000}, fixed_split="test"),
    dict(name="shift_books_2015_2018", cat="Books", years=[2015, 2016, 2017, 2018],
         quota={"test": 5000}, fixed_split="test"),
    dict(name="shift_home_kitchen_2015_2018", cat="Home_and_Kitchen", years=[2015, 2016, 2017, 2018],
         quota={"test": 5000}, fixed_split="test"),
    dict(name="shift_beauty_2015_2018", cat="Beauty_and_Personal_Care", years=[2015, 2016, 2017, 2018],
         quota={"test": 5000}, fixed_split="test"),
]


def product_split(asin):
    """Deterministic 80/10/10 split by product id."""
    h = int(hashlib.md5(asin.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else ("dev" if h < 90 else "test")


def text_key(title, text):
    norm = " ".join((title + " " + text).lower().split())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def year_of(rec):
    ts = rec.get("timestamp", rec.get("sort_timestamp"))
    if ts is None:
        return None
    ts = float(ts)
    if ts > 1e11:  # milliseconds
        ts /= 1000.0
    return datetime.fromtimestamp(ts, tz=timezone.utc).year


class ResumableHTTP(io.RawIOBase):
    """Read an HTTP file as a stream; if the connection drops, reconnect with a Range header and continue."""

    def __init__(self, url, retries=30):
        self.url, self.retries, self.pos, self.resp, self.total = url, retries, 0, None, None

    def readable(self):
        return True

    def _open(self):
        headers = {"User-Agent": "cis5300-data-builder"}
        if self.pos:
            headers["Range"] = f"bytes={self.pos}-"
        resp = urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60)
        if self.pos and resp.status != 206:
            raise IOError(f"server ignored Range (status {resp.status}); cannot resume")
        # total file size, so that a connection closed early is not mistaken for end-of-file
        cr = resp.headers.get("Content-Range")
        cl = resp.headers.get("Content-Length")
