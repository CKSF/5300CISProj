"""Figures for the final report and slides.

    python milestone3/make_figures.py     # after final_eval.py; writes final_report/figures/*.pdf and *.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "milestone3" / "final_outputs" / "results.json"
SEARCH = ROOT / "milestone3" / "CIS5300_M3_Extension1_Expanded" / "runs" / "selection.json"
OUT = ROOT / "final_report" / "figures"
SPLITS = ["electronics_2015_2018", "shift_electronics_2021", "shift_books_2015_2018",
          "shift_home_kitchen_2015_2018", "shift_beauty_2015_2018"]
LABELS = ["Elec\n2015–18", "Elec\n2021", "Books", "Home &\nKitchen", "Beauty"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main_results():
    results = json.loads(RESULTS.read_text())["systems"]
    systems = [("m2_roberta", "RoBERTa text only (M2)", "#9a9a9a"),
               ("text", "RoBERTa text only (3 seeds)", "#5b7a99"),
               ("meta", "Ext. 1: + metadata", "#3c8d93"),
               ("dann", "Ext. 1: + metadata + DANN", "#c98b5b"),
               ("meta_lr", "Metadata-only LR", "#b7b7d6"),
               ("late", "Ext. 2: late fusion", "#c0392b")]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    width = 0.13
    x = np.arange(len(SPLITS))
    for k, (key, label, color) in enumerate(systems):
        acc = [100 * results[key][s]["accuracy"]["mean"] for s in SPLITS]
        sd = [100 * (results[key][s]["accuracy"]["sd"] or 0) for s in SPLITS]
        ax.bar(x + (k - 2.5) * width, acc, width, yerr=sd, label=label, color=color, capsize=1.5,
               error_kw={"elinewidth": 0.6})
    ax.set_xticks(x, LABELS)
    ax.set_ylim(62, 84)
    ax.set_ylabel("Test accuracy (%)")
    ax.axvline(1.5, color="#cccccc", lw=0.8, ls="--")
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "main_results")


def search():
    data = json.loads(SEARCH.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"width_ratios": [2, 1]})
    colors = {1e-05: "#5b7a99", 2e-05: "#c0392b", 3e-05: "#3c8d93"}
    for lr in (1e-05, 2e-05, 3e-05):
        for batch, style in ((16, "-o"), (32, "--s")):
            trials = sorted((t for t in data["optimizer_trials"] if t["learning_rate"] == lr and t["batch_size"] == batch),
                            key=lambda t: t["epochs"])
            left.plot([t["epochs"] for t in trials], [100 * t["best"]["source_dev"]["accuracy"] for t in trials],
                      style, color=colors[lr], ms=3, lw=1, label=f"lr {lr:.0e}, batch {batch}")
    left.set_xticks([2, 3, 4])
    left.set_xlabel("Planned epochs")
    left.set_ylabel("Source dev accuracy (%)")
    left.set_ylim(79.5, 81.5)
    left.legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
    left.set_title("Optimizer grid (text only, seed 42)", fontsize=8)
    lam = sorted(data["lambda_trials"], key=lambda t: t["grl_peak"])
    right.plot([t["grl_peak"] for t in lam], [100 * t["best"]["source_dev"]["accuracy"] for t in lam], "-o",
               color="#c98b5b", ms=3, lw=1)
    right.set_xscale("log")
    right.set_xticks([0.05, 0.1, 0.3, 1], ["0.05", "0.1", "0.3", "1"])
    right.set_xlabel("DANN λ peak")
    right.set_ylim(79.5, 81.5)
    right.set_title("DANN λ (seed 42)", fontsize=8)
    fig.tight_layout()
    save(fig, "search")


def slide_charts():
    results = json.loads(RESULTS.read_text())["systems"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    keys = [("text", "Text only", "#5b7a99"), ("meta", "+ metadata", "#3c8d93"), ("dann", "+ DANN", "#c0392b")]
    vals = [100 * results[k]["shift_books_2015_2018"]["positive_rate"]["mean"] for k, _, _ in keys]
    bars = ax.bar([l for _, l, _ in keys], vals, color=[c for _, _, c in keys], width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=10)
    ax.axhline(50, color="#555555", lw=0.8, ls="--")
    ax.text(2.36, 50, "truth\n50%", ha="left", va="center", fontsize=8, color="#555555")
    ax.set_xlim(-0.5, 2.85)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Books reviews predicted helpful (%)")
    save(fig, "slide_dann_positive_rate")

    cats = json.loads((ROOT / "milestone3" / "final_outputs" / "error_categories.json").read_text())["categories"]
    order = [("D", "Detailed review, 0 votes"), ("G", "Generic short review, \u22653 votes"),
             ("M", "Medium length, just below 0.5"), ("S", "Short but specific (missed)"),
             ("P", "Short positive, little info"), ("N", "Short low-star complaint")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    counts = [cats[k]["n"] for k, _ in order]
    colors = ["#c0392b", "#c0392b"] + ["#5b7a99"] * 4
    bars = ax.barh([label for _, label in order][::-1], counts[::-1], color=colors[::-1])
    ax.bar_label(bars, fontsize=10, padding=2)
    ax.set_xlabel("Errors (of 100 sampled)")
    ax.set_xlim(0, 36)
    save(fig, "slide_error_categories")


if __name__ == "__main__":
    main_results()
    search()
    slide_charts()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
