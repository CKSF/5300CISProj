"""Metadata-only baselines and late fusion of fine-tuned RoBERTa with metadata (no GPU needed).

Run from the project root after the RoBERTa prediction files are in milestone3/m3_predictions/:
    python milestone3/fusion_m3.py

Writes prediction files to milestone3/m3_predictions/ that eval_m3.py scores:
    meta_lr          logistic regression on the 8 exposure features only (fit on source train)
    tfidf_exposure   TF-IDF (1-2 grams) + the 8 exposure features, logistic regression (source train)
    late_<model>     logistic regression on source dev over [logit of the RoBERTa score; 8 features],
                     for <model> = roberta_none (text-only RoBERTa) and roberta_exposure
    meta_lr_clean, late_roberta_none_clean
                     the same without the 2023 product-snapshot fields (rating, verified, length,
                     images only), to bound how much of the gain depends on them

The late-fusion combiner sees only source-dev labels (the RoBERTa checkpoint was selected on the
same dev set, so the combiner is fit with 5-fold cross-validated regularization and has only 9
weights). Test labels are never used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from review_data import DEFAULT_DATA_DIR, TEST_SPLITS, load_source_data, load_test_split

MILESTONE_DIR = Path(__file__).resolve().parent
PREDICTIONS = MILESTONE_DIR / "m3_predictions"
FEATURES = "exposure"
FUSED_MODELS = ("roberta_none", "roberta_exposure")
CLEAN_FEATURES = "exposure_clean"


def read_scores(prefix, split, n):
    path = PREDICTIONS / f"{prefix}.{split}.jsonl"
    rows = sorted((json.loads(line) for line in path.open(encoding="utf-8") if line.strip()),
                  key=lambda row: row["row_id"])
    if [row["row_id"] for row in rows] != list(range(n)):
        raise ValueError(f"{path}: row_id must cover 0..{n - 1}")
    return np.array([row["score"] for row in rows])


def logit(scores):
    scores = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores))


def write(name, split, scores, review_ids):
    path = PREDICTIONS / f"{name}.{split}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row_id, (score, review_id) in enumerate(zip(scores, review_ids, strict=True)):
            handle.write(json.dumps({"row_id": row_id, "prediction": int(score >= 0.5),
                                     "score": round(float(score), 6), "id": review_id}) + "\n")


def late_fusion(model, dev, splits, suffix=""):
    if not (PREDICTIONS / f"{model}.dev.jsonl").is_file():
        print(f"skip late_{model}{suffix}: {model}.dev.jsonl not found")
        return
    stack = lambda split, name: np.column_stack([logit(read_scores(model, name, len(split))), split.metadata])
    combiner = LogisticRegressionCV(Cs=10, cv=5, max_iter=1000).fit(stack(dev, "dev"), dev.labels)
    print(f"late_{model}{suffix}: C = {combiner.C_[0]:.3g}, RoBERTa-logit weight = {combiner.coef_[0][0]:.2f}")
    for name, split in splits.items():
        if name != "dev":
            write(f"late_{model}{suffix}", name, combiner.predict_proba(stack(split, name))[:, 1], split.review_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    PREDICTIONS.mkdir(parents=True, exist_ok=True)

    train, dev, scaler = load_source_data(args.data_dir, FEATURES)
    splits = {"dev": dev, **{name: load_test_split(args.data_dir, name, scaler, FEATURES) for name in TEST_SPLITS}}

    meta = LogisticRegression(max_iter=1000).fit(train.metadata, train.labels)
    print("meta_lr weights:", dict(zip(("rating", "verified", "log_wc", "images", "log_rating_number",
                                        "avg_rating", "rating-avg", "|rating-avg|"),
                                       np.round(meta.coef_[0], 2))))
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 strip_accents="unicode")
    combined = lambda split, text: hstack([text, csr_matrix(split.metadata)], format="csr")
    tfidf = LogisticRegression(C=0.5, max_iter=1000).fit(
        combined(train, vectorizer.fit_transform(train.texts)), train.labels)
    for name, split in splits.items():
        write("meta_lr", name, meta.predict_proba(split.metadata)[:, 1], split.review_ids)
        text = vectorizer.transform(split.texts)
        write("tfidf_exposure", name, tfidf.predict_proba(combined(split, text))[:, 1], split.review_ids)

    for model in FUSED_MODELS:
        late_fusion(model, dev, splits)

    clean_train, clean_dev, clean_scaler = load_source_data(args.data_dir, CLEAN_FEATURES)
    clean_splits = {"dev": clean_dev, **{name: load_test_split(args.data_dir, name, clean_scaler, CLEAN_FEATURES)
                                         for name in TEST_SPLITS}}
    clean_meta = LogisticRegression(max_iter=1000).fit(clean_train.metadata, clean_train.labels)
    for name, split in clean_splits.items():
        write("meta_lr_clean", name, clean_meta.predict_proba(split.metadata)[:, 1], split.review_ids)
    late_fusion("roberta_none", clean_dev, clean_splits, suffix="_clean")
    print(f"Wrote predictions to {PREDICTIONS}")


if __name__ == "__main__":
    main()
