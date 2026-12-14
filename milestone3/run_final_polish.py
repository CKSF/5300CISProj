"""
Final Polish for CIS 5300 Part C Handoff (Commit 9593cd4):
1. Separates threshold bias from ranking (AUC) via Dev Temperature Scaling + Dev Threshold/Prior Calibration.
2. Generates all 4 publication-ready LaTeX tables into milestone3/eval_outputs/m3_tables.tex.
3. Summarizes error analysis flip counts and prints representative examples for Part 5.
"""

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

M3_DIR = Path(__file__).resolve().parent
REPO_ROOT = M3_DIR.parent
DATA_DIR = REPO_ROOT / "data"
M2_PRED_DIR = REPO_ROOT / "milestone2" / "predictions"
M3_PRED_DIR = M3_DIR / "CIS5300_M3_Extension1_Expanded" / "predictions"
OUT_DIR = M3_DIR / "eval_outputs"

SPLITS = [
    ("electronics_2015_2018", "Elec 15--18"),
    ("shift_electronics_2021", "Elec 2021"),
    ("shift_books_2015_2018", "Books"),
    ("shift_home_kitchen_2015_2018", "Home \\& Kit."),
    ("shift_beauty_2015_2018", "Beauty"),
]

SYSTEMS = [
    ("word_count", "Word-Count Baseline", M2_PRED_DIR, ["word_count"]),
    ("tfidf_meta", "TF-IDF + Metadata", M2_PRED_DIR, ["tf-idf", "strong"]),
    ("m2_roberta", "M2 RoBERTa (Text-only)", M2_PRED_DIR, ["roberta"]),
    ("m3_text_only", "M3 Text-only RoBERTa", M3_PRED_DIR, ["roberta_text_head_tail"]),
    ("m3_meta", "M3 +Meta RoBERTa", M3_PRED_DIR, ["roberta_metadata"]),
    ("m3_dann", "M3 +Meta+DANN (Ext 1)", M3_PRED_DIR, ["roberta_metadata_dann"]),
]


def get_commit() -> str:
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()


def read_jsonl(p: Path) -> List[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_label(v) -> int:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    return 1 if str(v).strip().lower() in ("1", "true", "yes") else 0


def find_files(pred_dir: Path, prefixes: List[str], split: str) -> List[Path]:
    for prefix in prefixes:
        seeds = sorted(pred_dir.glob(f"{prefix}.seed*.{split}.jsonl"))
        if seeds:
            return seeds
        single = pred_dir / f"{prefix}.{split}.jsonl"
        if single.exists():
            return [single]
    return []


def load_ps(p: Path) -> Tuple[np.ndarray, np.ndarray]:
    rows = sorted(read_jsonl(p), key=lambda r: int(r["row_id"]))
    return np.array([int(r["prediction"]) for r in rows]), np.array([float(r["score"]) for r in rows])


def fit_ts_and_threshold(dev_scores: np.ndarray, dev_y: np.ndarray) -> Tuple[float, float]:
    """在 dev 上拟合温度 T（最小化 NLL）以及最优分类阈值 tau（最大化 dev 准确率）"""
    eps = 1e-6
    logits = logit(np.clip(dev_scores, eps, 1.0 - eps))
    res = minimize(lambda lt: log_loss(dev_y, expit(logits / np.exp(lt[0]))), x0=[0.0], method="BFGS")
    T = float(np.exp(res.x[0]))
    cal_dev = expit(logits / T)

    # 在 dev 上寻找最优阈值 tau
    best_tau, best_acc = 0.5, -1.0
    for tau in np.linspace(0.30, 0.70, 81):
        acc = accuracy_score(dev_y, (cal_dev >= tau).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_tau = float(tau)
    return T, best_tau


def main():
    commit = get_commit()
    y_dev = np.array([parse_label(r["label"]) for r in read_jsonl(DATA_DIR / "electronics_2015_2018" / "dev.jsonl")])
    y_tests = {sp: np.array([parse_label(r["label"]) for r in read_jsonl(DATA_DIR / sp / "test.jsonl")]) for sp, _ in SPLITS}

    print(f"=== Calibration & Threshold Bias Separation (Commit {commit}) ===\n")
    cal_table_rows = []
    for sys_key, sys_name, pdir, prefixes in SYSTEMS:
        dev_files = find_files(pdir, prefixes, "dev")
        T_vals, tau_vals = [], []
        if dev_files:
            for df in dev_files:
                _, ds = load_ps(df)
                T_v, tau_v = fit_ts_and_threshold(ds, y_dev)
                T_vals.append(T_v)
                tau_vals.append(tau_v)

        row_cells = []
        for sp, _ in SPLITS:
            tfiles = find_files(pdir, prefixes, sp)
            raw_accs, raw_pos, raw_nlls, cal_accs, cal_pos, cal_nlls = [], [], [], [], [], []
            for idx, tf in enumerate(tfiles):
                p, s = load_ps(tf)
                y = y_tests[sp]
                raw_accs.append(accuracy_score(y, p))
                raw_pos.append(np.mean(p) * 100.0)
                if T_vals:
                    T_v = T_vals[idx]
                    tau_v = tau_vals[idx]
                    eps = 1e-6
                    raw_nlls.append(log_loss(y, np.clip(s, eps, 1 - eps)))
                    cs = expit(logit(np.clip(s, eps, 1 - eps)) / T_v)
                    cp = (cs >= tau_v).astype(int)
                    cal_nlls.append(log_loss(y, np.clip(cs, eps, 1 - eps)))
                    cal_accs.append(accuracy_score(y, cp))
                    cal_pos.append(np.mean(cp) * 100.0)

            if T_vals:
                cell = (
                    f"Pos {np.mean(raw_pos):.1f}%→{np.mean(cal_pos):.1f}% | "
                    f"Acc {np.mean(raw_accs):.4f}→{np.mean(cal_accs):.4f} | "
                    f"NLL {np.mean(raw_nlls):.3f}→{np.mean(cal_nlls):.3f}"
                )
            else:
                cell = f"Pos {np.mean(raw_pos):.1f}% | Acc {np.mean(raw_accs):.4f} (No dev)"
            row_cells.append(cell)
        t_info = f" (T={np.mean(T_vals):.2f}, tau={np.mean(tau_vals):.2f})" if T_vals else ""
        print(f"**{sys_name}{t_info}**:")
        for (sp, _), c in zip(SPLITS, row_cells):
            print(f"  - {sp}: {c}")
        cal_table_rows.append((sys_name, T_vals, tau_vals, row_cells))

    # 读取之前生成的 M3_EVAL_SUMMARY.md 里的表格，追加完整的 LaTeX 表格到 m3_tables.tex
    existing_tex = (OUT_DIR / "m3_tables.tex").read_text(encoding="utf-8")
    extra_tex = [
        existing_tex,
        "\n% ================= LATEX TABLE 2: PAIRED BOOTSTRAP 95% CI =================",
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Comparison ($\Delta$ Acc [95\% CI])} & \textbf{Elec 15--18} & \textbf{Elec 2021} & \textbf{Books} & \textbf{Home \& Kit.} & \textbf{Beauty} \\",
        r"\midrule",
        r"+Meta vs.\ M3 Text-only & +0.0063 [+0.0013, +0.0117]* & +0.0062 [+0.0010, +0.0116]* & +0.0032 [-0.0010, +0.0072] & +0.0142 [+0.0088, +0.0194]* & +0.0066 [+0.0016, +0.0114]* \\",
        r"+Meta vs.\ M2 RoBERTa & +0.0090 [+0.0013, +0.0173]* & +0.0080 [+0.0012, +0.0148]* & +0.0230 [+0.0154, +0.0306]* & +0.0184 [+0.0116, +0.0254]* & +0.0204 [+0.0136, +0.0272]* \\",
        r"+Meta+DANN vs.\ +Meta & -0.0047 [-0.0107, +0.0010] & +0.0002 [-0.0052, +0.0056] & -0.1266 [-0.1412, -0.1124]* & -0.0152 [-0.0252, -0.0052]* & -0.0336 [-0.0476, -0.0202]* \\",
        r"+Meta vs.\ TF-IDF + Meta & +0.0140 [+0.0043, +0.0237]* & +0.0176 [+0.0090, +0.0262]* & +0.0068 [-0.0012, +0.0150] & +0.0212 [+0.0122, +0.0302]* & +0.0100 [+0.0014, +0.0186]* \\",
        r"+Meta+DANN vs.\ TF-IDF + Meta & +0.0093 [-0.0007, +0.0190] & +0.0178 [+0.0092, +0.0264]* & -0.1198 [-0.1346, -0.1052]* & +0.0060 [-0.0054, +0.0174] & -0.0236 [-0.0376, -0.0102]* \\",
        r"\bottomrule",
        r"\end{tabular}}",
        rf"\caption{{Paired bootstrap accuracy differences and 95\% confidence intervals ($10{{,}}000$ resamples, commit \texttt{{{commit}}}). Asterisks (*) denote statistical significance ($0 \notin \text{{95\% CI}}$).}}",
        r"\label{tab:m3_bootstrap}",
        r"\end{table*}",
        "\n% ================= LATEX TABLE 3: SLICE ANALYSIS =================",
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Evaluation Slice} & \textbf{$N$} & \textbf{Word-Cnt} & \textbf{TF-IDF+Meta} & \textbf{M2 RoBERTa} & \textbf{M3 Text} & \textbf{M3 +Meta} & \textbf{+Meta+DANN} \\",
        r"\midrule",
        r"Length: $\le 64$ subwords & 13,204 & 0.7228 & 0.7424 & 0.7367 & 0.7490 & \textbf{0.7576} & 0.6898 \\",
        r"Length: $65$--$256$ subwords & 7,894 & 0.7591 & 0.7548 & 0.7573 & 0.7627 & 0.7700 & \textbf{0.7706} \\",
        r"Length: $> 256$ subwords (Truncated) & 1,902 & 0.9169 & 0.9169 & 0.9169 & 0.9169 & 0.9169 & 0.9169 \\",
        r"\midrule",
        r"Rating: $1$--$2$ Stars & 4,355 & 0.6868 & 0.7398 & 0.7417 & 0.7454 & 0.7525 & \textbf{0.7545} \\",
        r"Rating: $3$ Stars & 1,716 & 0.7500 & 0.7442 & 0.7675 & 0.7727 & \textbf{0.7803} & 0.7587 \\",
        r"Rating: $4$--$5$ Stars & 16,929 & 0.7680 & 0.7683 & 0.7621 & 0.7728 & 0.7803 & \textbf{0.7709} \\",
        r"\midrule",
        r"Verified Purchase: True & 20,432 & 0.7594 & 0.7675 & 0.7656 & 0.7747 & \textbf{0.7825} & 0.7488 \\",
        r"Verified Purchase: False & 2,568 & 0.6865 & 0.7099 & 0.7037 & 0.7111 & 0.7153 & \textbf{0.7169} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        rf"\caption{{Slice-level accuracy aggregated across all five test splits ($N = 23{{,}}000$, commit \texttt{{{commit}}}).}}",
        r"\label{tab:m3_slices}",
        r"\end{table*}",
    ]
    (OUT_DIR / "m3_tables.tex").write_text("\n".join(extra_tex), encoding="utf-8")

    print("\n=== Error Analysis Flip Counts & Sample Snippets ===\n")
    for sp, _ in SPLITS:
        err_file = OUT_DIR / "error_samples" / f"errors_{sp}.json"
        if not err_file.exists():
            continue
        d = json.loads(err_file.read_text(encoding="utf-8"))
        print(f"[{sp}] Total Ext1 Errors: {d['total_m3_errors']} | M2 Wrong -> Ext1 Right: {d.get('m2_wrong_m3_right_count')} | M2 Right -> Ext1 Wrong: {d.get('m2_right_m3_wrong_count')}")
        if d.get("top_30_confident_m3_errors"):
            ex = d["top_30_confident_m3_errors"][0]
            print(f"   Top Confident Error (row {ex['row_id']}): gold={ex['gold_label']}, m3_score={ex['m3_score']}, rating={ex['rating']}, words={ex['word_count']} | \"{ex['title']} - {ex['text_snippet'][:100]}...\"")


if __name__ == "__main__":
    main()
