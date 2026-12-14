"""Score every system of the final report and compare them with paired bootstrap CIs.

Run from the project root (after milestone2/simple-baseline.py and milestone3/final_fusion.py):
    python milestone3/final_eval.py                 # 10,000 resamples, about one minute

Writes milestone3/final_outputs/FINAL_RESULTS.md, results.json and tables.tex. Every input and output
directory can be overridden (--data-dir, --m2-dir, --ext1-dir, --ext2-dir, --out-dir), e.g. to score the
submitted output/ folder.

Metrics are computed per seed and reported as mean ± sample SD over seeds (single-run systems
have no SD). Paired comparisons use the seed-averaged correctness of each review: for every
bootstrap resample of the test reviews, the accuracy difference is the mean over the resampled
reviews of (fraction of system A's seeds that are correct − the same for system B). A comparison
is significant when its 95% percentile interval excludes 0.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data_m3"
M2 = ROOT / "milestone2" / "predictions"
EXT1 = ROOT / "milestone3" / "CIS5300_M3_Extension1_Expanded" / "predictions"
EXT2 = ROOT / "milestone3" / "final_predictions"
OUT = ROOT / "milestone3" / "final_outputs"
OUT_DIR = [OUT]  # set from --out-dir
SEEDS = (42, 43, 44)
SPLITS = {
    "electronics_2015_2018": "Elec 15–18",
    "shift_electronics_2021": "Elec 2021",
    "shift_books_2015_2018": "Books",
    "shift_home_kitchen_2015_2018": "Home & K.",
    "shift_beauty_2015_2018": "Beauty",
}

# key: (label, group, directory, file prefix, multi-seed?)
SYSTEMS = {
    "majority":       ("Majority class (all 0)", "Simple baselines", "m2", "all_zero", False),
    "word_count":     ("Word count ≥ 43", "Simple baselines", "m2", "word_count", False),
    "tfidf_meta":     ("TF-IDF + base metadata LR (M2)", "Simple baselines", "m2", "tf-idf", False),
    "m2_roberta":     ("RoBERTa text only (M2)", "Published baseline", "m2", "roberta", False),
    "text":           ("RoBERTa text only", "Extension 1", "ext1", "roberta_text", True),
    "meta":           ("+ metadata (early fusion)", "Extension 1", "ext1", "roberta_metadata", True),
    "dann":           ("+ metadata + DANN", "Extension 1", "ext1", "roberta_metadata_dann", True),
    "text_512":       ("Text only, 512 tokens", "Extension 1 length ablations", "ext1", "roberta_text_512", True),
    "text_ht":        ("Text only, head + tail", "Extension 1 length ablations", "ext1", "roberta_text_head_tail", True),
    "meta_512":       ("+ metadata, 512 tokens", "Extension 1 length ablations", "ext1", "roberta_metadata_512", True),
    "meta_ht":        ("+ metadata, head + tail", "Extension 1 length ablations", "ext1", "roberta_metadata_head_tail", True),
    "meta_nolen":     ("+ metadata, length masked", "Extension 1 length ablations", "ext1", "roberta_metadata_no_length", True),
    "meta_lr_clean":  ("Metadata-only LR, review-level (4)", "Extension 2", "ext2", "meta_lr_clean", False),
    "meta_lr":        ("Metadata-only LR, exposure (8)", "Extension 2", "ext2", "meta_lr", False),
    "tfidf_exposure": ("TF-IDF + exposure LR", "Extension 2", "ext2", "tfidf_exposure", False),
    "late_clean":     ("Late fusion, review-level (4)", "Extension 2", "ext2", "late_text_clean", True),
    "late":           ("Late fusion, exposure (8)", "Extension 2", "ext2", "late_text", True),
}

COMPARISONS = [  # (A, B): A − B
    ("text", "m2_roberta"),
    ("meta", "text"), ("meta", "tfidf_meta"), ("dann", "meta"),
    ("text_512", "text"), ("text_ht", "text"), ("meta_512", "meta"), ("meta_ht", "meta"), ("meta_nolen", "meta"),
    ("late_clean", "text"), ("late", "text"), ("late", "m2_roberta"), ("late", "meta"), ("late", "tfidf_meta"),
    ("late", "late_clean"), ("late_clean", "meta_lr_clean"), ("late", "meta_lr"), ("late", "tfidf_exposure"),
    ("meta_lr", "text"),
]


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_run(path, ids):
    by_id = {row["id"]: row for row in read_jsonl(path)}
    if set(by_id) != set(ids):
        raise ValueError(f"{path}: review ids do not match the gold file")
    rows = [by_id[review_id] for review_id in ids]
    return np.array([int(row["prediction"]) for row in rows]), np.array([float(row["score"]) for row in rows])


def runs_for(key, split, ids, dirs):
    _, _, dir_key, prefix, multi = SYSTEMS[key]
    directory = dirs[dir_key]
    names = [f"{prefix}.seed{seed}.{split}.jsonl" for seed in SEEDS] if multi else [f"{prefix}.{split}.jsonl"]
    paths = [directory / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{key}: missing {missing[0]} — run the step that produces it first")
    return [load_run(path, ids) for path in paths]


def metrics(gold, prediction, score):
    auc = roc_auc_score(gold, score) if len(np.unique(score)) > 1 else 0.5
    return {"accuracy": float((prediction == gold).mean()), "macro_f1": float(f1_score(gold, prediction, average="macro")),
            "roc_auc": float(auc), "positive_rate": float(prediction.mean())}


def summarize(values):
    values = np.array(values)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "per_run": values.tolist()}


def bootstrap(a, b, index):
    diff = a - b
    samples = np.concatenate([diff[chunk].mean(axis=1) for chunk in np.array_split(index, 20)])
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high), "significant": bool(low > 0 or high < 0)}


def pct(summary, digits=2):
    text = f"{100 * summary['mean']:.{digits}f}"
    return text + (f" ± {100 * summary['sd']:.{digits}f}" if summary["sd"] is not None else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="gold files: <split>/test.jsonl")
    parser.add_argument("--m2-dir", type=Path, default=M2)
    parser.add_argument("--ext1-dir", type=Path, default=EXT1)
    parser.add_argument("--ext2-dir", type=Path, default=EXT2)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT_DIR[0] = args.out_dir
    dirs = {"m2": args.m2_dir, "ext1": args.ext1_dir, "ext2": args.ext2_dir}
    rng = np.random.default_rng(args.seed)
    OUT_DIR[0].mkdir(parents=True, exist_ok=True)

    results = {"systems": {}, "comparisons": {}, "settings": {"resamples": args.resamples, "seeds": SEEDS}}
    for split in SPLITS:
        gold_rows = read_jsonl(args.data_dir / split / "test.jsonl")
        ids = [row["id"] for row in gold_rows]
        gold = np.array([int(row["label"]) for row in gold_rows])
        index = rng.integers(0, len(gold), size=(args.resamples, len(gold)))
        correct = {}
        for key in SYSTEMS:
            runs = runs_for(key, split, ids, dirs)
            per_run = [metrics(gold, prediction, score) for prediction, score in runs]
            results["systems"].setdefault(key, {})[split] = {
                name: summarize([run[name] for run in per_run]) for name in per_run[0]}
            correct[key] = np.mean([(prediction == gold) for prediction, _ in runs], axis=0)
        for a, b in COMPARISONS:
            results["comparisons"].setdefault(f"{a} - {b}", {})[split] = bootstrap(correct[a], correct[b], index)

    (OUT_DIR[0] / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    write_markdown(results, args)
    write_latex(results)
    print((OUT_DIR[0] / "FINAL_RESULTS.md").read_text(encoding="utf-8"))


def write_markdown(results, args):
    lines = ["# Final results", "",
             f"Test accuracy (%), mean ± SD over seeds {', '.join(map(str, SEEDS))} where a system has three runs. "
             "Generated by `milestone3/final_eval.py`.", "",
             "| Group | System | " + " | ".join(SPLITS.values()) + " |", "|---|---|" + "---|" * len(SPLITS)]
    for key, (label, group, *_rest) in SYSTEMS.items():
        cells = [pct(results["systems"][key][split]["accuracy"]) for split in SPLITS]
        lines.append(f"| {group} | {label} | " + " | ".join(cells) + " |")
    for metric, title in (("roc_auc", "ROC-AUC"), ("macro_f1", "Macro-F1"), ("positive_rate", "Predicted positive rate (%)")):
        lines += ["", f"## {title}", "", "| System | " + " | ".join(SPLITS.values()) + " |", "|---|" + "---|" * len(SPLITS)]
        for key, (label, *_rest) in SYSTEMS.items():
            values = results["systems"][key]
            if metric == "positive_rate":
                cells = [pct(values[split][metric], 1) for split in SPLITS]
            else:
                cells = [f"{values[split][metric]['mean']:.4f}" for split in SPLITS]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"## Paired differences (accuracy points, 95% CI, {args.resamples:,} resamples; * = CI excludes 0)", "",
              "| A − B | " + " | ".join(SPLITS.values()) + " |", "|---|" + "---|" * len(SPLITS)]
    for name, by_split in results["comparisons"].items():
        a, b = name.split(" - ")
        cells = []
        for split in SPLITS:
            c = by_split[split]
            cells.append(f"{100 * c['diff']:+.2f}{'*' if c['significant'] else ''} [{100 * c['low']:+.2f}, {100 * c['high']:+.2f}]")
        lines.append(f"| {SYSTEMS[a][0]} − {SYSTEMS[b][0]} | " + " | ".join(cells) + " |")
    (OUT_DIR[0] / "FINAL_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(results):
    def cell(key, split):
        s = results["systems"][key][split]["accuracy"]
        text = f"{100 * s['mean']:.2f}"
        return text + (f"\\textsubscript{{$\\pm${100 * s['sd']:.1f}}}" if s["sd"] is not None else "")

    lines = ["% Generated by milestone3/final_eval.py — do not edit by hand.", "% Main accuracy table"]
    for key, (label, group, *_rest) in SYSTEMS.items():
        tex_label = label.replace("&", r"\&").replace("≥", r"$\geq$")
        lines.append(tex_label + " & " + " & ".join(cell(key, s) for s in SPLITS) + r" \\")
    lines.append("% Paired differences")
    for name, by_split in results["comparisons"].items():
        a, b = name.split(" - ")
        cells = [f"{100 * c['diff']:+.2f}{'$^*$' if c['significant'] else ''}" for c in (by_split[s] for s in SPLITS)]
        lines.append(f"{SYSTEMS[a][0]} $-$ {SYSTEMS[b][0]} & " + " & ".join(cells) + " \\\\")
    (OUT_DIR[0] / "tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
