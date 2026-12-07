"""Score every M2/M3 system on the five test splits and compare them with paired bootstrap CIs.

Run from the project root after copying the Colab predictions into milestone3/m3_predictions/:
    python milestone3/eval_m3.py
    python milestone3/eval_m3.py --resamples 10000 --output milestone3/eval_outputs/M3_RESULTS.md

Systems whose prediction files are missing are skipped. Accuracy (threshold 0.5), macro-F1 and
ROC-AUC follow milestone2/score.py; the CI is the 2.5/97.5 percentile of the paired bootstrap
distribution of the accuracy difference (same resampled rows for both systems).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

MILESTONE_DIR = Path(__file__).resolve().parent
ROOT = MILESTONE_DIR.parent
DATA_DIR = Path(__import__("os").environ.get("M3_DATA_DIR", ROOT / "data" / "data_m3"))
SPLITS = {
    "electronics_2015_2018": "Elec 15–18",
    "shift_electronics_2021": "Elec 2021",
    "shift_books_2015_2018": "Books",
    "shift_home_kitchen_2015_2018": "Home & K.",
    "shift_beauty_2015_2018": "Beauty",
}
NEW = MILESTONE_DIR / "m3_predictions"
SYSTEMS = {  # key: (label, file prefix)
    "tfidf": ("TF-IDF + metadata (M2)", ROOT / "milestone2/predictions/tf-idf"),
    "m2": ("RoBERTa text only (M2)", ROOT / "milestone2/predictions/roberta"),
    "text": ("RoBERTa text only (M3 script)", NEW / "roberta_none"),
    "base": ("RoBERTa + base metadata", MILESTONE_DIR / "extension1_predictions/roberta_metadata"),
    "base_dann": ("RoBERTa + base metadata + DANN", MILESTONE_DIR / "extension1_predictions/roberta_metadata_dann"),
    "clean": ("RoBERTa + base + images", NEW / "roberta_exposure_clean"),
    "exposure": ("RoBERTa + exposure metadata", NEW / "roberta_exposure"),
    "meta": ("Metadata only (LR, 8 features)", NEW / "meta_lr"),
    "tfidf_exp": ("TF-IDF + exposure metadata (LR)", NEW / "tfidf_exposure"),
    "wide": ("RoBERTa + exposure, wide & deep", NEW / "roberta_exposure_wide"),
    "late_text": ("RoBERTa text ⊕ metadata (late fusion)", NEW / "late_roberta_none"),
    "late_exp": ("RoBERTa + exposure ⊕ metadata (late fusion)", NEW / "late_roberta_exposure"),
    "meta_clean": ("Metadata only, no snapshot fields (LR, 4 features)", NEW / "meta_lr_clean"),
    "late_clean": ("RoBERTa text ⊕ metadata, no snapshot fields (late fusion)", NEW / "late_roberta_none_clean"),
}
COMPARISONS = [  # (a, b): accuracy of a minus b
    ("exposure", "m2"), ("exposure", "tfidf"), ("base", "m2"), ("exposure", "text"), ("exposure", "base"),
    ("clean", "m2"), ("clean", "text"), ("base", "text"), ("text", "m2"), ("base_dann", "base"),
    ("meta", "m2"), ("exposure", "meta"),
    ("wide", "m2"), ("wide", "text"), ("wide", "meta"), ("wide", "tfidf_exp"),
    ("late_text", "m2"), ("late_text", "tfidf"), ("late_text", "meta"), ("late_text", "tfidf_exp"),
    ("late_exp", "meta"), ("late_exp", "tfidf_exp"),
    ("late_clean", "m2"), ("late_clean", "tfidf"), ("late_clean", "text"), ("late_clean", "meta_clean"),
    ("late_text", "late_clean"),
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_predictions(prefix, split, n):
    path = Path(f"{prefix}.{split}.jsonl")
    if not path.is_file():
        return None
    rows = sorted(read_jsonl(path), key=lambda row: row["row_id"])
    if [row["row_id"] for row in rows] != list(range(n)):
        raise ValueError(f"{path}: row_id must cover 0..{n - 1}")
    return np.array([row["score"] for row in rows]), np.array([int(row["prediction"]) for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=MILESTONE_DIR / "eval_outputs" / "M3_RESULTS.md")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    metrics, deltas, present = {}, {}, set()
    for split in SPLITS:
        gold_rows = read_jsonl(DATA_DIR / split / "test.jsonl")
        gold = np.array([int(row["label"]) for row in gold_rows])
        n = len(gold)
        index = rng.integers(0, n, size=(args.resamples, n))
        correct = {}
        for key, (_, prefix) in SYSTEMS.items():
            loaded = load_predictions(prefix, split, n)
            if loaded is None:
                continue
            scores, predictions = loaded
            present.add(key)
            correct[key] = (predictions == gold).astype(np.float64)
            metrics[key, split] = (
                correct[key].mean(), f1_score(gold, predictions, average="macro"),
                roc_auc_score(gold, scores), predictions.mean(),
            )
        for a, b in COMPARISONS:
            if a in correct and b in correct:
                diff = correct[a] - correct[b]
                boot = diff[index].mean(axis=1)
                deltas[a, b, split] = (diff.mean(), *np.percentile(boot, [2.5, 97.5]))

    keys = [key for key in SYSTEMS if key in present]
    lines = ["# Milestone 3 results", "",
             f"Paired bootstrap: {args.resamples:,} resamples, seed {args.seed}. "
             "Accuracy in %; `*` = 95% CI excludes 0.", "",
             "## Accuracy / macro-F1 / ROC-AUC (positive-prediction rate)", "",
             "| System | " + " | ".join(SPLITS.values()) + " | Cat. avg acc |",
             "|---|" + "---|" * (len(SPLITS) + 1)]
    for key in keys:
        cells = []
        for split in SPLITS:
            acc, f1, auc, pos = metrics[key, split]
            cells.append(f"{acc * 100:.2f} / {f1 * 100:.2f} / {auc:.3f} ({pos * 100:.1f}%)")
        category = np.mean([metrics[key, s][0] for s in list(SPLITS)[2:]]) * 100
        lines.append(f"| {SYSTEMS[key][0]} | " + " | ".join(cells) + f" | {category:.2f} |")
    lines += ["", "## Accuracy differences (points) with 95% CI", "",
              "| Comparison | " + " | ".join(SPLITS.values()) + " |", "|---|" + "---|" * len(SPLITS)]
    for a, b in COMPARISONS:
        if a not in present or b not in present:
            continue
        cells = []
        for split in SPLITS:
            mean, low, high = deltas[a, b, split]
            cells.append(f"{mean * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]{'*' if low > 0 or high < 0 else ''}")
        lines.append(f"| {SYSTEMS[a][0]} − {SYSTEMS[b][0]} | " + " | ".join(cells) + " |")
    missing = [SYSTEMS[key][0] for key in SYSTEMS if key not in present]
    if missing:
        lines += ["", "Missing prediction files (skipped): " + ", ".join(missing)]

    text = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
