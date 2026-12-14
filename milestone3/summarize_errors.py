import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "eval_outputs"
ERR_DIR = OUT_DIR / "error_samples"

SPLITS = [
    ("electronics_2015_2018", "Electronics 2015–2018 (In-Dist)"),
    ("shift_electronics_2021", "Electronics 2021 (Time Shift)"),
    ("shift_books_2015_2018", "Books 2015–2018 (Cat. Shift)"),
    ("shift_home_kitchen_2015_2018", "Home & Kitchen 2015–2018 (Cat. Shift)"),
    ("shift_beauty_2015_2018", "Beauty 2015–2018 (Cat. Shift)"),
]


def classify_error(case: dict) -> str:
    wc = case["word_count"]
    gold = case["gold_label"]
    rating = float(case.get("rating") or 3.0)
    if gold == 1 and wc <= 20:
        return "Type A: Short-Review False Negative (<=20w but >=3 votes)"
    if gold == 0 and wc >= 100:
        return "Type B: Detailed/Long Review False Positive (>=100w but 0 votes / exposure lag)"
    if gold == 0 and rating <= 2.0:
        return "Type C: Strong Negative Sentiment False Positive (1-2 stars, 0 votes)"
    return "Type D: Domain / Semantic Vocabulary Shift"


def main():
    all_top = []
    flip_summary = []

    for sp_key, sp_name in SPLITS:
        data = json.loads((ERR_DIR / f"errors_{sp_key}.json").read_text(encoding="utf-8"))
        top30 = data["top_30_confident_m3_errors"]
        all_top.extend([(sp_name, c) for c in top30])

        fixed_ex = data["m2_wrong_m3_right_examples"][0] if data.get("m2_wrong_m3_right_examples") else None
        reg_ex = data["m2_right_m3_wrong_examples"][0] if data.get("m2_right_m3_wrong_examples") else None
        flip_summary.append((sp_name, data, fixed_ex, reg_ex))

    counts = {}
    examples_by_type = {}
    for sp_name, c in all_top:
        cat = classify_error(c)
        counts[cat] = counts.get(cat, 0) + 1
        examples_by_type.setdefault(cat, []).append((sp_name, c))

    total_sampled = len(all_top)
    lines = [
        "# Error Analysis (Part C — Final Handoff)\n",
        f"Analyzed the top-30 highest-confidence errors per test split ($N = {total_sampled}$ total confident errors across 5 splits).\n",
        "## 1. Error Taxonomy & Proportions\n",
        "| Error Category | Count (out of 150) | Share (%) | Root Cause |",
        "| :--- | :---: | :---: | :--- |",
    ]

    root_causes = {
        "Type A: Short-Review False Negative (<=20w but >=3 votes)": "Length prior penalizes brief praise/warnings that nonetheless resonated with early buyers.",
        "Type B: Detailed/Long Review False Positive (>=100w but 0 votes / exposure lag)": "Label noise / early-bird exposure bias: thorough reviews posted late or on low-traffic items receive 0 votes.",
        "Type C: Strong Negative Sentiment False Positive (1-2 stars, 0 votes)": "Model equates detailed 1–2 star complaints with helpfulness even when 0 helpful votes accumulated.",
        "Type D: Domain / Semantic Vocabulary Shift": "Cross-category phrasing or DANN positive-prior shift misleads confidence calibration.",
    }

    for cat in sorted(counts.keys()):
        pct = counts[cat] / total_sampled * 100.0
        lines.append(f"| **{cat}** | {counts[cat]} | {pct:.1f}% | {root_causes[cat]} |")

    lines.append("\n## 2. Representative Examples per Error Category\n")
    for cat in sorted(examples_by_type.keys()):
        lines.append(f"### {cat}")
        for sp_name, ex in examples_by_type[cat][:3]:
            snippet = ex["text_snippet"].replace("\n", " ").replace("<br />", " ")
            lines.append(
                f"- **[{sp_name}, row {ex['row_id']}]** `gold={ex['gold_label']}`, `m3_score={ex['m3_score']}`, "
                f"`rating={ex['rating']}`, `words={ex['word_count']}`: *\"{ex['title']} — {snippet}...\"*"
            )
        lines.append("")

    lines.append("## 3. Prediction Flips: M2 RoBERTa vs. M3 Extension 1\n")
    for sp_name, data, fixed_ex, reg_ex in flip_summary:
        lines.append(
            f"### {sp_name} (M2 Wrong → M3 Right: **{data.get('m2_wrong_m3_right_count')}** | "
            f"M2 Right → M3 Wrong: **{data.get('m2_right_m3_wrong_count')}**)"
        )
        if fixed_ex:
            s1 = fixed_ex["text_snippet"].replace("\n", " ").replace("<br />", " ")
            lines.append(
                f"- **Fixed (M2 ✗ → M3 ✓, row {fixed_ex['row_id']})**: `gold={fixed_ex['gold_label']}`, "
                f"`m2_score={fixed_ex['m2_score']}` → `m3_score={fixed_ex['m3_score']}` (`rating={fixed_ex['rating']}`, "
                f"`verified={fixed_ex['verified_purchase']}`, `words={fixed_ex['word_count']}`): *\"{fixed_ex['title']} — {s1[:180]}...\"*"
            )
        if reg_ex:
            s2 = reg_ex["text_snippet"].replace("\n", " ").replace("<br />", " ")
            lines.append(
                f"- **Regressed (M2 ✓ → M3 ✗, row {reg_ex['row_id']})**: `gold={reg_ex['gold_label']}`, "
                f"`m2_score={reg_ex['m2_score']}` → `m3_score={reg_ex['m3_score']}` (`rating={reg_ex['rating']}`, "
                f"`verified={reg_ex['verified_purchase']}`, `words={reg_ex['word_count']}`): *\"{reg_ex['title']} — {s2[:180]}...\"*"
            )
        lines.append("")

    out_path = OUT_DIR / "ERROR_ANALYSIS.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
