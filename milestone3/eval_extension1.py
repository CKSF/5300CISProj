"""
CIS 5300 Milestone 3 & Final Evaluation Suite (Part C)
Covers:
1. Main results across all systems (Word-Count, TF-IDF+Meta, M2 RoBERTa, Text-only, +Meta, +Meta+DANN)
   with multi-seed Mean ± SD aggregation when multiple seeds are present.
2. Paired Bootstrap 95% confidence intervals and statistical significance markers.
3. Positive prediction rates and dev-fitted Temperature Scaling calibration analysis.
4. Slice-level accuracy analysis (word/subword length buckets including >256 tokens, rating, verified_purchase).
5. Error analysis export (top confident errors & M2->M3 flip cases).
6. Auto-generated Markdown & LaTeX tables + git commit hash stamp.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

# 路径全部通过 __file__ 相对定位，彻底消除工作目录依赖
M3_DIR = Path(__file__).resolve().parent
REPO_ROOT = M3_DIR.parent
M2_DIR = REPO_ROOT / "milestone2"
DATA_DIR = REPO_ROOT / "data"
M2_PRED_DIR = M2_DIR / "predictions"
M3_PRED_DIR = M3_DIR / "CIS5300_M3_Extension1_Expanded" / "predictions"
SCORE_SCRIPT = M2_DIR / "score.py"
REPORT_OUT_DIR = M3_DIR / "eval_outputs"

SPLITS = [
    ("electronics_2015_2018", "Electronics 2015--2018 (In-Dist)"),
    ("shift_electronics_2021", "Electronics 2021 (Time Shift)"),
    ("shift_books_2015_2018", "Books 2015--2018 (Cat. Shift)"),
    ("shift_home_kitchen_2015_2018", "Home \\& Kitchen 2015--2018 (Cat. Shift)"),
    ("shift_beauty_2015_2018", "Beauty 2015--2018 (Cat. Shift)"),
]

# 系统定义：(内部key, 显示名称, 预测目录, 文件名前缀候选列表)
SYSTEMS = [
    ("word_count", "Word-Count Baseline", M2_PRED_DIR, ["word_count"]),
    ("tfidf_meta", "TF-IDF + Metadata", M2_PRED_DIR, ["tf-idf", "strong"]),
    ("m2_roberta", "M2 RoBERTa (Text-only)", M2_PRED_DIR, ["roberta"]),
    ("m3_text_only", "M3 Text-only RoBERTa", M3_PRED_DIR, ["roberta_text_head_tail", "roberta_text", "roberta_only"]),
    ("m3_meta", "M3 +Meta RoBERTa", M3_PRED_DIR, ["roberta_metadata"]),
    ("m3_dann", "M3 +Meta+DANN (Ext 1)", M3_PRED_DIR, ["roberta_metadata_dann"]),
]


def get_git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_label(val) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().lower()
    return 1 if s in ("1", "true", "yes") else 0


def find_prediction_files(pred_dir: Path, prefixes: List[str], split: str) -> List[Path]:
    """查找单文件 (<prefix>.<split>.jsonl) 或多 seed 文件 (<prefix>.seed*.<split>.jsonl)"""
    if not pred_dir.exists():
        return []
    found = []
    for prefix in prefixes:
        seed_files = sorted(pred_dir.glob(f"{prefix}.seed*.{split}.jsonl"))
        if seed_files:
            found.extend(seed_files)
            break
        single = pred_dir / f"{prefix}.{split}.jsonl"
        if single.exists():
            found.append(single)
            break
    return found


def call_official_scorer(pred_path: Path, gold_path: Path) -> Dict[str, float]:
    """使用 sys.executable 调用官方 score.py"""
    cmd = [sys.executable, str(SCORE_SCRIPT), "--predictions", str(pred_path), "--gold", str(gold_path)]
    out = subprocess.check_output(cmd, text=True)
    metrics = {}
    for line in out.strip().splitlines():
        m = re.match(r"^(accuracy|macro_f1|roc_auc):\s+([0-9.]+)", line.strip())
        if m:
            metrics[m.group(1)] = float(m.group(2))
    return metrics


def load_preds_and_scores(pred_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    rows = read_jsonl(pred_path)
    rows.sort(key=lambda r: int(r["row_id"]))
    preds = np.array([int(r["prediction"]) for r in rows], dtype=np.int64)
    scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
    return preds, scores


def paired_bootstrap_ci(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """
    计算系统 A 相对于系统 B 的准确率差值 (Acc_A - Acc_B) 的配对 Bootstrap 95% 置信区间。
    返回: (mean_diff, ci_low, ci_high, is_significant)
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    correct_a = (preds_a == y_true).astype(np.float64)
    correct_b = (preds_b == y_true).astype(np.float64)
    obs_diff = float(np.mean(correct_a) - np.mean(correct_b))

    diffs = np.empty(n_boot, dtype=np.float64)
    batch_size = 1000
    diff_vec = correct_a - correct_b
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        diffs[start:end] = diff_vec[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    is_sig = (ci_low > 0.0) or (ci_high < 0.0)
    return obs_diff, float(ci_low), float(ci_high), bool(is_sig)


def fit_temperature(dev_scores: np.ndarray, dev_labels: np.ndarray) -> float:
    """在 dev 集上通过最小化 NLL 拟合温度参数 T"""
    eps = 1e-6
    clipped = np.clip(dev_scores, eps, 1.0 - eps)
    logits = logit(clipped)

    def nll(log_t):
        T = np.exp(log_t[0])
        probs = expit(logits / T)
        return log_loss(dev_labels, probs)

    res = minimize(nll, x0=[0.0], method="BFGS")
    return float(np.exp(res.x[0]))


def apply_temperature(scores: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray]:
    eps = 1e-6
    clipped = np.clip(scores, eps, 1.0 - eps)
    cal_scores = expit(logit(clipped) / T)
    cal_preds = (cal_scores >= 0.5).astype(np.int64)
    return cal_preds, cal_scores


def approximate_subword_len(review: dict) -> int:
    """估算 RoBERTa subword token 长度（英文平均 1 word ≈ 1.3 subword tokens）"""
    title = (review.get("title") or "").strip()
    body = (review.get("text") or "").strip()
    words = len(title.split()) + len(body.split())
    return int(round(words * 1.3))


def run_slice_analysis(gold_records: List[dict], y_true: np.ndarray, sys_preds: Dict[str, np.ndarray]) -> str:
    """按长度区间（含 >256 tokens）、评分、是否验证购买做切片准确率分析"""
    lines = ["## 4. Slice-Level Accuracy Analysis\n"]
    subword_lens = np.array([approximate_subword_len(r) for r in gold_records])
    ratings = np.array([int(round(float(r.get("rating", 0)))) for r in gold_records])
    verified = np.array([1 if r.get("verified_purchase") in (True, 1, "True", "true") else 0 for r in gold_records])

    slices = [
        ("Length: <= 64 subwords (~<=50w)", subword_lens <= 64),
        ("Length: 65 - 256 subwords", (subword_lens > 64) & (subword_lens <= 256)),
        ("Length: > 256 subwords (Truncated in RoBERTa)", subword_lens > 256),
        ("Rating: 1 - 2 Stars (Negative)", ratings <= 2),
        ("Rating: 3 Stars (Neutral)", ratings == 3),
        ("Rating: 4 - 5 Stars (Positive)", ratings >= 4),
        ("Verified Purchase: True", verified == 1),
        ("Verified Purchase: False", verified == 0),
    ]

    active_sys = [s for s in SYSTEMS if s[0] in sys_preds]
    header = "| Slice | N | " + " | ".join(s[1] for s in active_sys) + " |"
    sep = "| :--- | :---: | " + " | ".join(":---:" for _ in active_sys) + " |"
    lines.extend([header, sep])

    for slice_name, mask in slices:
        n_slice = int(mask.sum())
        if n_slice == 0:
            continue
        row_vals = []
        for sys_key, _, _, _ in active_sys:
            acc = accuracy_score(y_true[mask], sys_preds[sys_key][mask])
            row_vals.append(f"{acc:.4f}")
        lines.append(f"| {slice_name} | {n_slice} | " + " | ".join(row_vals) + " |")

    return "\n".join(lines) + "\n"


def export_error_samples(
    split_key: str,
    gold_records: List[dict],
    y_true: np.ndarray,
    m2_preds: Optional[np.ndarray],
    m2_scores: Optional[np.ndarray],
    m3_preds: Optional[np.ndarray],
    m3_scores: Optional[np.ndarray],
    out_dir: Path,
):
    """导出每个测试集最自信的错误样本，以及 M2<->M3 翻转样本供人工归类"""
    if m3_preds is None or m3_scores is None:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    wrong_mask = m3_preds != y_true
    wrong_indices = np.where(wrong_mask)[0]
    conf = np.abs(m3_scores[wrong_indices] - 0.5)
    top_wrong = wrong_indices[np.argsort(-conf)[:30]]

    export_data = {
        "split": split_key,
        "total_m3_errors": int(wrong_mask.sum()),
        "top_30_confident_m3_errors": [],
        "m2_wrong_m3_right_examples": [],
        "m2_right_m3_wrong_examples": [],
    }

    def format_case(idx: int) -> dict:
        r = gold_records[idx]
        return {
            "row_id": int(idx),
            "gold_label": int(y_true[idx]),
            "m2_pred": int(m2_preds[idx]) if m2_preds is not None else None,
            "m2_score": round(float(m2_scores[idx]), 4) if m2_scores is not None else None,
            "m3_pred": int(m3_preds[idx]),
            "m3_score": round(float(m3_scores[idx]), 4),
            "rating": r.get("rating"),
            "verified_purchase": r.get("verified_purchase"),
            "word_count": len((r.get("title") or "").split()) + len((r.get("text") or "").split()),
            "title": (r.get("title") or "")[:120],
            "text_snippet": (r.get("text") or "")[:300],
        }

    for idx in top_wrong:
        export_data["top_30_confident_m3_errors"].append(format_case(int(idx)))

    if m2_preds is not None:
        fixed_idx = np.where((m2_preds != y_true) & (m3_preds == y_true))[0]
        regressed_idx = np.where((m2_preds == y_true) & (m3_preds != y_true))[0]
        fixed_sorted = fixed_idx[np.argsort(-np.abs(m3_scores[fixed_idx] - 0.5))[:20]]
        reg_sorted = regressed_idx[np.argsort(-np.abs(m3_scores[regressed_idx] - 0.5))[:20]]

        export_data["m2_wrong_m3_right_count"] = int(len(fixed_idx))
        export_data["m2_right_m3_wrong_count"] = int(len(regressed_idx))
        export_data["m2_wrong_m3_right_examples"] = [format_case(int(i)) for i in fixed_sorted]
        export_data["m2_right_m3_wrong_examples"] = [format_case(int(i)) for i in reg_sorted]

    out_file = out_dir / f"errors_{split_key}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)


def main():
    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit_hash = get_git_commit_hash()
    print(f"Running Milestone 3 Evaluation | Git Commit: {commit_hash}")
    print(f"M3 Prediction Dir: {M3_PRED_DIR}")

    metrics_store = {s[0]: {sp[0]: [] for sp in SPLITS} for s in SYSTEMS}
    all_seed_preds = {s[0]: {} for s in SYSTEMS}
    all_seed_scores = {s[0]: {} for s in SYSTEMS}
    rep_preds = {s[0]: {} for s in SYSTEMS}
    rep_scores = {s[0]: {} for s in SYSTEMS}
    gold_by_split = {}
    records_by_split = {}

    for split_key, _ in SPLITS:
        gold_path = DATA_DIR / split_key / "test.jsonl"
        records = read_jsonl(gold_path)
        records_by_split[split_key] = records
        gold_by_split[split_key] = np.array([parse_label(r["label"]) for r in records], dtype=np.int64)

        for sys_key, _, pred_dir, prefixes in SYSTEMS:
            files = find_prediction_files(pred_dir, prefixes, split_key)
            if not files:
                continue
            seed_preds_list = []
            seed_scores_list = []
            for fpath in files:
                m = call_official_scorer(fpath, gold_path)
                metrics_store[sys_key][split_key].append(m)
                p, sc = load_preds_and_scores(fpath)
                seed_preds_list.append(p)
                seed_scores_list.append(sc)

            all_seed_preds[sys_key][split_key] = seed_preds_list
            all_seed_scores[sys_key][split_key] = seed_scores_list

            avg_scores = np.mean(seed_scores_list, axis=0)
            avg_preds = (avg_scores >= 0.5).astype(np.int64) if len(files) > 1 else seed_preds_list[0]
            rep_scores[sys_key][split_key] = avg_scores
            rep_preds[sys_key][split_key] = avg_preds

    md_lines = [
        f"# Milestone 3 Evaluation Report (Commit `{commit_hash}`)\n",
        "## 1. Main Results Table (Accuracy / Macro-F1 / ROC-AUC)\n",
    ]

    header = "| System | " + " | ".join(sp[0] for sp in SPLITS) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in SPLITS) + " |"
    md_lines.extend([header, sep])

    for sys_key, sys_name, _, _ in SYSTEMS:
        row_cells = []
        has_any = False
        for split_key, _ in SPLITS:
            m_list = metrics_store[sys_key][split_key]
            if not m_list:
                row_cells.append("N/A (Pending)")
                continue
            has_any = True
            if len(m_list) == 1:
                m = m_list[0]
                row_cells.append(f"{m['accuracy']:.4f} / {m['macro_f1']:.4f} / {m['roc_auc']:.4f}")
            else:
                accs = [x["accuracy"] for x in m_list]
                f1s = [x["macro_f1"] for x in m_list]
                aucs = [x["roc_auc"] for x in m_list]
                row_cells.append(
                    f"{np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f} / "
                    f"{np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f} / "
                    f"{np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f}"
                )
        if has_any:
            md_lines.append(f"| **{sys_name}** | " + " | ".join(row_cells) + " |")

    # 2. 关键比较与配对 Bootstrap 95% CI
    md_lines.append("\n## 2. Key Pairwise Comparisons (Paired Bootstrap 95% CI, N=10,000)\n")
    comparisons = [
        ("m3_meta", "m3_text_only", "+Meta vs. M3 Text-only"),
        ("m3_meta", "m2_roberta", "+Meta vs. M2 RoBERTa (Text-only)"),
        ("m3_dann", "m3_meta", "+Meta+DANN vs. +Meta"),
        ("m3_dann", "tfidf_meta", "+Meta+DANN vs. TF-IDF + Metadata"),
        ("m3_meta", "tfidf_meta", "+Meta RoBERTa vs. TF-IDF + Metadata"),
    ]
    md_lines.append("| Comparison | " + " | ".join(sp[0] for sp in SPLITS) + " |")
    md_lines.append("| :--- | " + " | ".join(":---:" for _ in SPLITS) + " |")

    for sys_a, sys_b, comp_label in comparisons:
        cells = []
        has_pair = False
        for split_key, _ in SPLITS:
            if split_key not in rep_preds[sys_a] or split_key not in rep_preds[sys_b]:
                cells.append("N/A")
                continue
            has_pair = True
            diff, lo, hi, sig = paired_bootstrap_ci(
                gold_by_split[split_key], rep_preds[sys_a][split_key], rep_preds[sys_b][split_key]
            )
            sig_mark = " **" + ("*" if sig else "(ns)") + "**"
            cells.append(f"{diff:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig_mark}")
        if has_pair:
            md_lines.append(f"| {comp_label} | " + " | ".join(cells) + " |")

    # 3. 正类预测比例 & Temperature Scaling（支持多 seed 逐个拟合 T 后汇总）
    md_lines.append("\n## 3. Positive Prediction Rate (%) & Temperature Scaling Calibration\n")
    md_lines.append("| System | " + " | ".join(sp[0] for sp in SPLITS) + " |")
    md_lines.append("| :--- | " + " | ".join(":---:" for _ in SPLITS) + " |")

    dev_gold_path = DATA_DIR / "electronics_2015_2018" / "dev.jsonl"
    y_dev = np.array([parse_label(r["label"]) for r in read_jsonl(dev_gold_path)], dtype=np.int64) if dev_gold_path.exists() else None

    for sys_key, sys_name, pred_dir, prefixes in SYSTEMS:
        if not rep_preds[sys_key]:
            continue
        dev_files = find_prediction_files(pred_dir, prefixes, "dev")
        T_list = []
        if dev_files and y_dev is not None:
            for df in dev_files:
                _, dev_sc = load_preds_and_scores(df)
                T_list.append(fit_temperature(dev_sc, y_dev))

        cells = []
        for split_key, _ in SPLITS:
            if split_key not in rep_preds[sys_key]:
                cells.append("N/A")
                continue

            raw_p_list = all_seed_preds[sys_key][split_key]
            raw_s_list = all_seed_scores[sys_key][split_key]
            raw_pos_rates = [float(np.mean(p)) * 100.0 for p in raw_p_list]
            pos_str = f"{np.mean(raw_pos_rates):.1f}%" if len(raw_pos_rates) == 1 else f"{np.mean(raw_pos_rates):.1f}%±{np.std(raw_pos_rates, ddof=1):.1f}%"

            if T_list and len(T_list) == len(raw_s_list):
                cal_accs, cal_aucs, cal_pos_rates = [], [], []
                for sc, T_val in zip(raw_s_list, T_list):
                    cp, cs = apply_temperature(sc, T_val)
                    cal_accs.append(accuracy_score(gold_by_split[split_key], cp))
                    cal_aucs.append(roc_auc_score(gold_by_split[split_key], cs))
                    cal_pos_rates.append(float(np.mean(cp)) * 100.0)
                T_mean = float(np.mean(T_list))
                cal_pos_str = f"{np.mean(cal_pos_rates):.1f}%"
                cal_acc_str = f"{np.mean(cal_accs):.4f}" if len(cal_accs) == 1 else f"{np.mean(cal_accs):.4f}±{np.std(cal_accs, ddof=1):.4f}"
                cal_auc_str = f"{np.mean(cal_aucs):.4f}"
                cells.append(f"Pos: {pos_str} → {cal_pos_str} (T={T_mean:.2f}, CalAcc={cal_acc_str}, AUC={cal_auc_str})")
            else:
                cells.append(f"Pos: {pos_str} (Dev pred missing for TS)")
        md_lines.append(f"| **{sys_name}** | " + " | ".join(cells) + " |")

    # 4. 切片分析
    all_records = []
    all_y = []
    all_sys_preds = {s[0]: [] for s in SYSTEMS if rep_preds[s[0]]}
    for split_key, _ in SPLITS:
        all_records.extend(records_by_split[split_key])
        all_y.append(gold_by_split[split_key])
        for sys_key in all_sys_preds:
            all_sys_preds[sys_key].append(rep_preds[sys_key][split_key])

    all_y_concat = np.concatenate(all_y)
    all_preds_concat = {k: np.concatenate(v) for k, v in all_sys_preds.items()}
    md_lines.append("\n" + run_slice_analysis(all_records, all_y_concat, all_preds_concat))

    # 5. 导出错误分析样本 JSON
    for split_key, _ in SPLITS:
        export_error_samples(
            split_key=split_key,
            gold_records=records_by_split[split_key],
            y_true=gold_by_split[split_key],
            m2_preds=rep_preds["m2_roberta"].get(split_key),
            m2_scores=rep_scores["m2_roberta"].get(split_key),
            m3_preds=rep_preds["m3_dann"].get(split_key),
            m3_scores=rep_scores["m3_dann"].get(split_key),
            out_dir=REPORT_OUT_DIR / "error_samples",
        )

    # 7. 生成 LaTeX 主结果表
    latex_lines = [
        "% ================= LATEX TABLE 1: MAIN RESULTS =================",
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{System} & \textbf{Elec 15--18 (In-Dist)} & \textbf{Elec 2021 (Time)} & \textbf{Books (Cat.)} & \textbf{Home \& Kit. (Cat.)} & \textbf{Beauty (Cat.)} \\",
        r"\midrule",
    ]
    for sys_key, sys_name, _, _ in SYSTEMS:
        cells = []
        has_any = False
        for split_key, _ in SPLITS:
            m_list = metrics_store[sys_key][split_key]
            if not m_list:
                cells.append("--")
                continue
            has_any = True
            if len(m_list) == 1:
                m = m_list[0]
                cells.append(f"{m['accuracy']:.4f} / {m['macro_f1']:.4f} / {m['roc_auc']:.4f}")
            else:
                accs = [x["accuracy"] for x in m_list]
                f1s = [x["macro_f1"] for x in m_list]
                aucs = [x["roc_auc"] for x in m_list]
                cells.append(
                    f"{np.mean(accs):.4f}$\\pm${np.std(accs, ddof=1):.4f} / "
                    f"{np.mean(f1s):.4f} / {np.mean(aucs):.4f}"
                )
        if has_any:
            safe_name = sys_name.replace("&", r"\&")
            latex_lines.append(f"{safe_name} & " + " & ".join(cells) + r" \\")
    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        rf"\caption{{Main evaluation results (Accuracy / Macro-F1 / ROC-AUC) across all five test splits (commit \texttt{{{commit_hash}}}). Multi-seed runs report mean $\pm$ SD over seeds 42--44.}}",
        r"\label{tab:m3_main_results}",
        r"\end{table*}",
    ])

    summary_md = "\n".join(md_lines)
    latex_str = "\n".join(latex_lines)

    (REPORT_OUT_DIR / "M3_EVAL_SUMMARY.md").write_text(summary_md, encoding="utf-8")
    (REPORT_OUT_DIR / "m3_tables.tex").write_text(latex_str, encoding="utf-8")

    print(summary_md)
    print("\n" + latex_str)
    print(f"\nSaved full summary to {REPORT_OUT_DIR / 'M3_EVAL_SUMMARY.md'}")
    print(f"Saved LaTeX tables to {REPORT_OUT_DIR / 'm3_tables.tex'}")
    print(f"Saved error analysis JSONs to {REPORT_OUT_DIR / 'error_samples/'}")


if __name__ == "__main__":
    main()
