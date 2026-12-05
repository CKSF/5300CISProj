"""Load the Milestone 3 review data and audit the existing splits."""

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
METADATA_FIELDS = ("rating", "verified_purchase", "log_word_count")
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


def _load_split(path: Path, *, use_labels: bool = False, domain: int | None = None) -> ReviewSplit:
    texts = []
    metadata = []
    review_ids = []
    labels = []
    for review, location in _read_reviews(path):
        review_id = review.get("id")
        if not isinstance(review_id, str) or not review_id:
            raise ValueError(f"{location}: expected a nonempty review id")
        title = review.get("title") or ""
        body = review.get("text") or ""
        if not isinstance(title, str) or not isinstance(body, str):
            raise ValueError(f"{location}: expected text in title and text fields")
        title, body = title.strip(), body.strip()
        rating = review.get("rating")
        verified = review.get("verified_purchase")
        if not _valid_rating(rating) or not isinstance(verified, bool):
            raise ValueError(f"{location}: expected rating in [1, 5] and boolean verified_purchase")
        if use_labels:
            label = review.get("label")
            if not isinstance(label, bool):
                raise ValueError(f"{location}: expected a boolean helpfulness label")
            labels.append(int(label))

        texts.append(f"{title} </s> {body}".strip() if title else body)
        word_count = len(title.split()) + len(body.split())
        metadata.append((float(rating), float(verified), math.log1p(word_count)))
        review_ids.append(review_id)

    if not review_ids:
        raise ValueError(f"{path}: expected at least one review")
    return ReviewSplit(
        texts=texts,
        metadata=np.asarray(metadata, dtype=np.float64),
        review_ids=review_ids,
        labels=np.asarray(labels, dtype=np.int64) if use_labels else None,
        domain_labels=np.full(len(review_ids), domain, dtype=np.int64) if domain is not None else None,
    )


def load_source_data(data_dir: str | Path) -> tuple[ReviewSplit, ReviewSplit, StandardScaler]:
    """Load labeled source train/dev and fit the metadata scaler on source train."""
    source_dir = Path(data_dir) / SOURCE_SPLIT
    train = _load_split(source_dir / "train.jsonl", use_labels=True, domain=SOURCE_DOMAIN)
    dev = _load_split(source_dir / "dev.jsonl", use_labels=True)
    scaler = StandardScaler()
    train = replace(train, metadata=scaler.fit_transform(train.metadata).astype(np.float32))
    dev = replace(dev, metadata=scaler.transform(dev.metadata).astype(np.float32))
    return train, dev, scaler


def load_auxiliary_train(data_dir: str | Path, scaler: StandardScaler) -> ReviewSplit:
    """Load the newer Electronics domain with domain labels only."""
    auxiliary = _load_split(Path(data_dir) / AUXILIARY_SPLIT / "train.jsonl", domain=AUXILIARY_DOMAIN)
    return replace(auxiliary, metadata=scaler.transform(auxiliary.metadata).astype(np.float32))


def load_test_split(data_dir: str | Path, split: str, scaler: StandardScaler) -> ReviewSplit:
    """Load inference inputs in gold-file order without exposing test labels."""
    if split not in TEST_SPLITS:
        raise ValueError(f"Unknown test split {split!r}; expected one of {TEST_SPLITS}")
    test = _load_split(Path(data_dir) / split / "test.jsonl")
    return replace(test, metadata=scaler.transform(test.metadata).astype(np.float32))


def audit_data(data_dir: str | Path) -> dict:
    """Count metadata issues and compare input splits for review and product overlap."""
    source_train = f"{SOURCE_SPLIT}/train.jsonl"
    source_dev = f"{SOURCE_SPLIT}/dev.jsonl"
    auxiliary_train = f"{AUXILIARY_SPLIT}/train.jsonl"
    evaluation_paths = (source_dev, *(f"{split}/test.jsonl" for split in TEST_SPLITS))
    summaries = {}
    keys_by_path = {}

    for relative_path in (source_train, auxiliary_train, *evaluation_paths):
        counts = dict(rows=0, ratings_missing=0, ratings_invalid=0,
                      verified_missing=0, verified_invalid=0, empty_review_text=0)
        keys = {"product_ids": set(), "review_ids": set(), "normalized_reviews": set()}
        for review, location in _read_reviews(Path(data_dir) / relative_path):
            counts["rows"] += 1
            rating = review.get("rating")
            verified = review.get("verified_purchase")
            counts["ratings_missing"] += rating is None
            counts["ratings_invalid"] += rating is not None and not _valid_rating(rating)
            counts["verified_missing"] += verified is None
            counts["verified_invalid"] += verified is not None and not isinstance(verified, bool)
            title, body = review.get("title") or "", review.get("text") or ""
            normalized = " ".join(f"{title} {body}".lower().split())
            if normalized:
                keys["normalized_reviews"].add(normalized)
            else:
                counts["empty_review_text"] += 1
            for key, field in (("product_ids", "product"), ("review_ids", "id")):
                value = review.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{location}: expected a nonempty {field}")
                keys[key].add(value)
        if counts["rows"] == 0:
            raise ValueError(f"{relative_path}: expected at least one review")
        summaries[relative_path] = counts
        keys_by_path[relative_path] = keys

    overlap = {}
    for train in (source_train, auxiliary_train):
        overlap[train] = {
            evaluation: {
                key: len(train_keys & keys_by_path[evaluation][key])
                for key, train_keys in keys_by_path[train].items()
            }
            for evaluation in evaluation_paths
        }
    return {"splits": summaries, "overlap": overlap}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the eight Milestone 3 data splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(audit_data(args.data_dir), indent=2))


if __name__ == "__main__":
    main()
