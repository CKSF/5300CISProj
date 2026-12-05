"""Evaluate M2 RoBERTa vs. M3 Extension 1 variants using milestone2/score.py."""

import re
import subprocess
from pathlib import Path

SCORE_SCRIPT = Path("../milestone2/score.py")
DATA_DIR = Path("../data")
M2_PRED_DIR = Path("../milestone2/predictions")
M3_PRED_DIR = Path("extension1_predictions")

MODELS = [
    ("m2_roberta", M2_PRED_DIR, "roberta"),
    ("ext1_no_dann", M3_PRED_DIR, "roberta_metadata"),
    ("ext1_dann", M3_PRED_DIR, "roberta_metadata_dann"),
]

SPLITS = [
    ("electronics_2015_2018", "Electronics 2015--2018 (In-Dist)"),
    ("shift_electronics_2021", "Electronics 2021 (Time Shift)"),
    ("shift_books_2015_2018", "Books 2015--2018 (Cat. Shift)"),
    ("shift_home_kitchen_2015_2018", "Home \\& Kitchen 2015--2018 (Cat. Shift)"),
    ("shift_beauty_2015_2018", "Beauty 2015--2018 (Cat. Shift)"),
]


def run_scorer(pred_path: Path, gold_path: Path) -> dict:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    cmd = ["python", str(SCORE_SCRIPT), "--predictions", str(pred_path), "--gold", str(gold_path)]
    out = subprocess.check_output(cmd, text=True)
    metrics = {}
    for line in out.strip().splitlines():
        m = re.match(r"^(accuracy|macro_f1|roc_auc):\s+([0-9.]+)", line.strip())
        if m:
            metrics[m.group(1)] = float(m.group(2))
    return metrics


def fmt_delta(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.4f}"


def main():
    results = {split: {} for split, _ in SPLITS}

    for split_key, _ in SPLITS:
        gold_path = DATA_DIR / split_key / "test.jsonl"
        for model_key, pred_dir, prefix in MODELS:
            pred_path = pred_dir / f"{prefix}.{split_key}.jsonl"
            results[split_key][model_key] = run_scorer(pred_path, gold_path)

    print("\n================ 1. MARKDOWN TABLE (FULL COMPARISON) ================\n")
    header = (
        "| Test Split | M2 RoBERTa (Acc / F1 / AUC) | +Meta No-DANN (Acc / F1 / AUC) | "
        "Ext1 +Meta+DANN (Acc / F1 / AUC) | Δ Acc (Ext1 - M2) | Δ Acc (DANN - NoDANN) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: |"
    print(header)
    print(sep)

    for split_key, _ in SPLITS:
        m2 = results[split_key]["m2_roberta"]
        nd = results[split_key]["ext1_no_dann"]
        da = results[split_key]["ext1_dann"]

        d_m2 = da["accuracy"] - m2["accuracy"]
        d_ablation = da["accuracy"] - nd["accuracy"]

        print(
            f"| `{split_key}` | "
            f"{m2['accuracy']:.4f} / {m2['macro_f1']:.4f} / {m2['roc_auc']:.4f} | "
            f"{nd['accuracy']:.4f} / {nd['macro_f1']:.4f} / {nd['roc_auc']:.4f} | "
            f"**{da['accuracy']:.4f}** / {da['macro_f1']:.4f} / {da['roc_auc']:.4f} | "
            f"**{fmt_delta(d_m2)}** | {fmt_delta(d_ablation)} |"
        )

    print("\n================ 2. LATEX TABLE (FOR D'S 1-PAGE REPORT) ================\n")
    print(r"\begin{table}[t]")
    print(r"\centering\small")
    print(r"\resizebox{\textwidth}{!}{%")
    print(r"\begin{tabular}{lccccccc}")
    print(r"\toprule")
    print(
        r"\textbf{Test Split} & \textbf{M2 Acc} & \textbf{+Meta Acc} & "
        r"\textbf{Ext1 (DANN) Acc} & \textbf{$\Delta$ Acc} & "
        r"\textbf{Ext1 F1} & \textbf{Ext1 AUC} & \textbf{$\Delta$ AUC} \\"
    )
    print(r"\midrule")
    for split_key, split_label in SPLITS:
        m2 = results[split_key]["m2_roberta"]
        nd = results[split_key]["ext1_no_dann"]
        da = results[split_key]["ext1_dann"]

        d_acc = da["accuracy"] - m2["accuracy"]
        d_auc = da["roc_auc"] - m2["roc_auc"]
        print(
            f"{split_label} & {m2['accuracy']:.4f} & {nd['accuracy']:.4f} & "
            f"\\textbf{{{da['accuracy']:.4f}}} & {fmt_delta(d_acc)} & "
            f"{da['macro_f1']:.4f} & {da['roc_auc']:.4f} & {fmt_delta(d_auc)} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}}")
    print(
        r"\caption{Comparison of M2 RoBERTa baseline, RoBERTa+Metadata without DANN, and M3 Extension 1 "
        r"(RoBERTa+Metadata with 2019--2020 Domain-Adversarial Training). $\Delta$ denotes Ext1 minus M2 RoBERTa.}"
    )
    print(r"\label{tab:m3_ext1}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
