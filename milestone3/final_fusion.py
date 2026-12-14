"""Extension 2: late fusion of fine-tuned RoBERTa with review and exposure metadata, plus the
metadata-only baselines it is compared against. CPU only, about two minutes.

Run from the project root after Extension 1 has produced its per-seed predictions:
    python milestone3/final_fusion.py

Inputs
    milestone3/CIS5300_M3_Extension1_Expanded/predictions/roberta_text.seed<s>.<split>.jsonl
        text-only RoBERTa (Extension 1 trainer), seeds 42/43/44, dev + 5 test splits
    data/data_m3/   metadata (labels are read only for source train and source dev)

Outputs, in milestone3/final_predictions/ (scored by milestone3/final_eval.py)
    late_text.seed<s>         LR on source dev over [RoBERTa logit; 8 exposure features]
    late_text_clean.seed<s>   the same with the 4 review-level features only (no 2023 snapshot fields)
    late_logit.seed<s>        control: the same LR on the RoBERTa logit alone (recalibration, no metadata)
    meta_lr / meta_lr_clean   LR on source train over the 8 / 4 features, no text
    tfidf_exposure            TF-IDF (1-2 grams) + the 8 features, LR on source train
    fusion_weights.json       combiner weights, so the report can quote them

The late-fusion combiner sees only source-dev labels: 5-fold cross-validation picks its L2 strength
and it has at most 9 weights. The RoBERTa checkpoint was also selected on source dev, which is a
caveat, not a leak of test labels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from review_data import DEFAULT_DATA_DIR, TEST_SPLITS, load_source_data, load_test_split

M3_DIR = Path(__file__).resolve().parent
TEXT_PREDICTIONS = M3_DIR / "CIS5300_M3_Extension1_Expanded" / "predictions"
OUTPUT = M3_DIR / "final_predictions"
SEEDS = (42, 43, 44)
FEATURE_NAMES = {
    "exposure": ("rating", "verified", "log_word_count", "images", "log_rating_number",
                 "average_rating", "rating_minus_average", "abs_rating_minus_average"),
    "exposure_clean": ("rating", "verified", "log_word_count", "images"),
}


def read_logits(arm, seed, split, review_ids):
    """RoBERTa logit (positive minus negative) for each review, aligned to review_ids by id."""
    path = TEXT_PREDICTIONS / f"{arm}.seed{seed}.{split}.jsonl"
    by_id = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        by_id[row["id"]] = row["logit"]
    if len(by_id) != len(review_ids):
        raise ValueError(f"{path}: {len(by_id)} rows, expected {len(review_ids)}")
    return np.array([by_id[review_id] for review_id in review_ids])


def write(name, split, scores, review_ids):
    with (OUTPUT / f"{name}.{split}.jsonl").open("w", encoding="utf-8") as handle:
        for row_id, (score, review_id) in enumerate(zip(scores, review_ids, strict=True)):
            handle.write(json.dumps({"row_id": row_id, "id": review_id, "prediction": int(score >= 0.5),
                                     "score": round(float(score), 6)}) + "\n")


def load(data_dir, features):
    train, dev, scaler = load_source_data(data_dir, features)
    tests = {name: load_test_split(data_dir, name, scaler, features) for name in TEST_SPLITS}
    return train, dev, tests


def late_fusion(name, arm, dev, tests, features, weights, use_metadata=True):
    for seed in SEEDS:
        stack = lambda split, split_name: np.column_stack(
            [read_logits(arm, seed, split_name, split.review_ids)] + ([split.metadata] if use_metadata else []))
        combiner = LogisticRegressionCV(Cs=10, cv=5, max_iter=1000).fit(stack(dev, "dev"), dev.labels)
        weights[f"{name}.seed{seed}"] = {
            "C": float(combiner.C_[0]), "intercept": float(combiner.intercept_[0]),
            "weights": dict(zip(("roberta_logit",) + (FEATURE_NAMES[features] if use_metadata else ()),
                                np.round(combiner.coef_[0], 4).tolist()))}
        for split_name, split in tests.items():
            write(f"{name}.seed{seed}", split_name, combiner.predict_proba(stack(split, split_name))[:, 1],
                  split.review_ids)
        print(f"{name}.seed{seed}: C={combiner.C_[0]:.3g}, RoBERTa-logit weight={combiner.coef_[0][0]:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    weights = {}

    for features, suffix in (("exposure", ""), ("exposure_clean", "_clean")):
        train, dev, tests = load(args.data_dir, features)
        meta = LogisticRegression(max_iter=1000).fit(train.metadata, train.labels)
        weights[f"meta_lr{suffix}"] = {"intercept": float(meta.intercept_[0]),
                                       "weights": dict(zip(FEATURE_NAMES[features], np.round(meta.coef_[0], 4).tolist()))}
        for split_name, split in tests.items():
            write(f"meta_lr{suffix}", split_name, meta.predict_proba(split.metadata)[:, 1], split.review_ids)
        late_fusion(f"late_text{suffix}", "roberta_text", dev, tests, features, weights)
        if features == "exposure":
            late_fusion("late_logit", "roberta_text", dev, tests, features, weights, use_metadata=False)

        if features == "exposure":
            vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                         strip_accents="unicode")
            combined = lambda split, text: hstack([text, csr_matrix(split.metadata)], format="csr")
            tfidf = LogisticRegression(C=0.5, max_iter=1000).fit(
                combined(train, vectorizer.fit_transform(train.texts)), train.labels)
            for split_name, split in tests.items():
                write("tfidf_exposure", split_name,
                      tfidf.predict_proba(combined(split, vectorizer.transform(split.texts)))[:, 1], split.review_ids)

    (OUTPUT / "fusion_weights.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote predictions and fusion_weights.json to {OUTPUT}")


if __name__ == "__main__":
    main()
