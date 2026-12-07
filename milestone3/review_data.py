"""Load the Milestone 3 review data (data_m3/) and audit the splits.

Feature sets (all standardized with statistics from source train only):
    none            no metadata (text-only control)
    base            rating, verified purchase, log(1 + word count)            [M3 prelim. run]
    exposure_clean  base + review has images                                  [no 2023 snapshot fields]
    exposure        exposure_clean + log(1 + product rating_number), product average rating,
                    rating - average rating, |rating - average rating|        [uses 2023 snapshot]

`helpful_vote` is the quantity the label is built from and is never read here.
"""

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


SOURCE_SPLIT = "electronics_2015_2018"
AUXILIARY_SPLIT = "electronics_2019_2020"
SOURCE_DOMAIN = 0
AUXILIARY_DOMAIN = 1
BASE_FIELDS = ("rating", "verified_purchase", "log_word_count")
FEATURE_SETS = {
    "none": (),
    "base": BASE_FIELDS,
    "exposure_clean": BASE_FIELDS + ("images",),
    "exposure": BASE_FIELDS + (
        "images", "log_rating_number", "average_rating", "rating_deviation", "abs_rating_deviation",
    ),
}
TEST_SPLITS = (
    SOURCE_SPLIT,
    "shift_electronics_2021",
    "shift_books_2015_2018",
    "shift_home_kitchen_2015_2018",
    "shift_beauty_2015_2018",
)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "data_m3"


@dataclass
class ReviewSplit:
    texts: list[str]
    metadata: np.ndarray
    review_ids: list[str]
    labels: np.ndarray | None
    domain_labels: np.ndarray | None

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
    return type(value) in (int, float) and 1 <= value <= 5


def _features(review: dict, location: str, title: str, body: str) -> dict:
    rating = review.get("rating")
    verified = review.get("verified_purchase")
    if not _valid_rating(rating) or not isinstance(verified, bool):
        raise ValueError(f"{location}: expected rating in [1, 5] and boolean verified_purchase")
    # Missing snapshot values (none in data_m3) fall back to "no image", 0 ratings, and no deviation.
    rating_number = review.get("rating_number") or 0
    average = review.get("average_rating")
    average = float(average) if _valid_rating(average) else float(rating)
    return {
        "rating": float(rating),
        "verified_purchase": float(verified),
        "log_word_count": math.log1p(len(title.split()) + len(body.split())),
        "images": float(bool(review.get("images"))),
        "log_rating_number": math.log1p(max(float(rating_number), 0.0)),
        "average_rating": average,
        "rating_deviation": float(rating) - average,
        "abs_rating_deviation": abs(float(rating) - average),
    }


def _load_split(path: Path, fields: tuple[str, ...], *, use_labels: bool = False,
                domain: int | None = None) -> ReviewSplit:
    texts, metadata, review_ids, labels = [], [], [], []
    for review, location in _read_reviews(path):
        review_id = review.get("id")
        if not isinstance(review_id, str) or not review_id:
            raise ValueError(f"{location}: expected a nonempty review id")
        title = review.get("title") or ""
        body = review.get("text") or ""
        if not isinstance(title, str) or not isinstance(body, str):
            raise ValueError(f"{location}: expected text in title and text fields")
        title, body = title.strip(), body.strip()
        if use_labels:
            label = review.get("label")
            if not isinstance(label, bool):
                raise ValueError(f"{location}: expected a boolean helpfulness label")
            labels.append(int(label))

        texts.append(f"{title} </s> {body}".strip() if title else body)
        values = _features(review, location, title, body)
        metadata.append([values[name] for name in fields])
        review_ids.append(review_id)

    if not review_ids:
        raise ValueError(f"{path}: expected at least one review")
    return ReviewSplit(
        texts=texts,
        metadata=np.asarray(metadata, dtype=np.float64).reshape(len(review_ids), len(fields)),
        review_ids=review_ids,
        labels=np.asarray(labels, dtype=np.int64) if use_labels else None,
        domain_labels=np.full(len(review_ids), domain, dtype=np.int64) if domain is not None else None,
    )


class _Identity:
    """Stand-in scaler for the text-only feature set (zero metadata columns)."""
    mean_ = np.zeros(0)
    scale_ = np.ones(0)

    def transform(self, values):
        return values


def _scale(split: ReviewSplit, scaler) -> ReviewSplit:
    return replace(split, metadata=scaler.transform(split.metadata).astype(np.float32))


def load_source_data(data_dir: str | Path, features: str = "base"):
    """Load labeled source train/dev and fit the metadata scaler on source train only."""
    fields = FEATURE_SETS[features]
    source_dir = Path(data_dir) / SOURCE_SPLIT
    train = _load_split(source_dir / "train.jsonl", fields, use_labels=True, domain=SOURCE_DOMAIN)
    dev = _load_split(source_dir / "dev.jsonl", fields, use_labels=True)
    scaler = StandardScaler().fit(train.metadata) if fields else _Identity()
    return _scale(train, scaler), _scale(dev, scaler), scaler


def load_auxiliary_train(data_dir: str | Path, scaler, features: str = "base") -> ReviewSplit:
    """Load the newer Electronics domain with domain labels only (DANN)."""
    path = Path(data_dir) / AUXILIARY_SPLIT / "train.jsonl"
    return _scale(_load_split(path, FEATURE_SETS[features], domain=AUXILIARY_DOMAIN), scaler)


def load_test_split(data_dir: str | Path, split: str, scaler, features: str = "base") -> ReviewSplit:
    """Load inference inputs in gold-file order without exposing test labels."""
    if split not in TEST_SPLITS:
        raise ValueError(f"Unknown test split {split!r}; expected one of {TEST_SPLITS}")
    test = _load_split(Path(data_dir) / split / "test.jsonl", FEATURE_SETS[features])
    return _scale(test, scaler)


def audit_data(data_dir: str | Path) -> dict:
    """Count metadata issues and compare input splits for review and product overlap."""
    source_train = f"{SOURCE_SPLIT}/train.jsonl"
    auxiliary_train = f"{AUXILIARY_SPLIT}/train.jsonl"
    evaluation_paths = (f"{SOURCE_SPLIT}/dev.jsonl", *(f"{split}/test.jsonl" for split in TEST_SPLITS))
    summaries, keys_by_path = {}, {}
    for relative_path in (source_train, auxiliary_train, *evaluation_paths):
        counts = dict(rows=0, invalid_rating_or_verified=0, empty_review_text=0,
                      images_missing=0, rating_number_missing=0, average_rating_missing=0)
        keys = {"product_ids": set(), "review_ids": set(), "normalized_reviews": set()}
        for review, location in _read_reviews(Path(data_dir) / relative_path):
            counts["rows"] += 1
            rating, verified = review.get("rating"), review.get("verified_purchase")
            counts["invalid_rating_or_verified"] += not (_valid_rating(rating) and isinstance(verified, bool))
            counts["images_missing"] += review.get("images") is None
            counts["rating_number_missing"] += review.get("rating_number") is None
            counts["average_rating_missing"] += review.get("average_rating") is None
            normalized = " ".join(f"{review.get('title') or ''} {review.get('text') or ''}".lower().split())
            if normalized:
                keys["normalized_reviews"].add(normalized)
            else:
                counts["empty_review_text"] += 1
            for key, field in (("product_ids", "product"), ("review_ids", "id")):
                value = review.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{location}: expected a nonempty {field}")
                keys[key].add(value)
        summaries[relative_path] = counts
        keys_by_path[relative_path] = keys

    overlap = {
        train: {
            evaluation: {key: len(values & keys_by_path[evaluation][key])
                         for key, values in keys_by_path[train].items()}
            for evaluation in evaluation_paths
        }
        for train in (source_train, auxiliary_train)
    }
    return {"splits": summaries, "overlap": overlap}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the Milestone 3 data splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(audit_data(args.data_dir), indent=2))


if __name__ == "__main__":
    main()
