"""Load the Milestone 3 review data and audit the existing splits."""

import argparse
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


SOURCE_SPLIT = "electronics_2015_2018"
AUXILIARY_SPLIT = "electronics_2019_2020"
SOURCE_DOMAIN = 0
AUXILIARY_DOMAIN = 1
RATING_FIELDS = tuple(f"rating_{star}" for star in range(1, 6))
METADATA_FIELDS = ("rating", "verified_purchase", "log_word_count")
EXPANDED_METADATA_FIELDS = RATING_FIELDS + (
    "verified_purchase", "log_word_count", "digits_per_word",
    "title_word_count", "has_paragraphs",
)
IMAGE_FIELD = "images"
SNAPSHOT_FIELDS = ("log_rating_number", "rating_deviation")
DANN_DOMAINS = (
    "shift_electronics_2021", "shift_books_2015_2018",
    "shift_home_kitchen_2015_2018", "shift_beauty_2015_2018",
)
DANN_DIR = "dann_auxiliary"
PARAGRAPH_BREAK = re.compile(r"<br\s*/?>|[\r\n]", re.IGNORECASE)
TEST_SPLITS = (
    SOURCE_SPLIT,
    "shift_electronics_2021",
    "shift_books_2015_2018",
    "shift_home_kitchen_2015_2018",
    "shift_beauty_2015_2018",
)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass
class ReviewSplit:
    texts: list[str]
    metadata: np.ndarray
    review_ids: list[str]
    labels: np.ndarray | None
    domain_labels: np.ndarray | None

    user_ids: list[str] | None = None
    timestamps: np.ndarray | None = None
    groups: list[dict] | None = None

    def __len__(self) -> int:
        return len(self.review_ids)


def _read_reviews(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                review = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON") from error
            if not isinstance(review, dict):
                raise ValueError(f"{location}: expected a review object")
            yield review, location


def _valid_rating(value) -> bool:
    return type(value) in (int, float) and value in (1, 2, 3, 4, 5)


def _length_bucket(word_count: int) -> str:
    if word_count < 50:
        return "0–49"
    if word_count < 100:
        return "50–99"
    if word_count < 200:
        return "100–199"
    return "200+"


def _load_split(
    path: Path, *, use_labels: bool = False, domain: int | None = None,
    include_groups: bool = False, expanded: bool = False, include_images: bool = False,
    include_snapshot: bool = False,
) -> ReviewSplit:
    texts = []
    metadata = []
    review_ids = []
    labels, user_ids, timestamps, groups = [], [], [], []
    for review, location in _read_reviews(path):
