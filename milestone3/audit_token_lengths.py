"""Measure which labeled reviews exceed the training tokenizer's limit."""

import argparse
import json
from pathlib import Path

from milestone3.review_data import DEFAULT_DATA_DIR, SOURCE_SPLIT, TEST_SPLITS, _read_reviews


MODEL = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
MAX_TOKENS = 256


def audit_lengths(data_dir, tokenizer):
    paths = (f"{SOURCE_SPLIT}/train.jsonl", *(f"{name}/test.jsonl" for name in TEST_SPLITS))
    results = {}
    for path in paths:
        rows = [row for row, _ in _read_reviews(Path(data_dir) / path)]
        over_limit = positive_over_limit = 0
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            texts = []
            for row in batch:
                title, body = (row.get(field) or "" for field in ("title", "text"))
                title, body = title.strip(), body.strip()
                texts.append(f"{title} </s> {body}".strip() if title else body)
            lengths = tokenizer(texts, add_special_tokens=True, truncation=False,
                                padding=False, return_length=True, verbose=False)["length"]
            for length, row in zip(lengths, batch, strict=True):
                if length > MAX_TOKENS:
                    over_limit += 1
                    positive_over_limit += int(row["label"])
        results[path] = dict(
            rows=len(rows), over_256=over_limit, positive_over_256=positive_over_limit,
            fraction_over_256=over_limit / len(rows) if rows else None,
            positive_fraction_over_256=positive_over_limit / over_limit if over_limit else None,
        )
    return results


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    print(json.dumps(audit_lengths(args.data_dir, tokenizer), indent=2))


if __name__ == "__main__":
    main()
