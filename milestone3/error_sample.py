"""Draw the error-analysis sample for the best system (late fusion, exposure features).

    python milestone3/error_sample.py      # writes milestone3/final_outputs/error_sample.jsonl and flip counts

A review counts as an error when the seed-averaged late-fusion score is on the wrong side of 0.5.
We draw 20 errors per test split uniformly at random (seed 0), so the category shares we annotate
estimate the shares among all errors of that split, not only the most confident ones.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data_m3"
FUSED = ROOT / "milestone3" / "final_predictions"
M2 = ROOT / "milestone2" / "predictions"
EXT2 = FUSED
OUT = ROOT / "milestone3" / "final_outputs"
SPLITS = ("electronics_2015_2018", "shift_electronics_2021", "shift_books_2015_2018",
          "shift_home_kitchen_2015_2018", "shift_beauty_2015_2018")
PER_SPLIT = 20


def scores(path, ids):
    by_id = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        by_id[row["id"]] = row["score"]
    return np.array([by_id[i] for i in ids])


def main():
    rng = np.random.default_rng(0)
    sample, flips = [], {}
    for split in SPLITS:
        rows = [json.loads(line) for line in (DATA / split / "test.jsonl").open(encoding="utf-8")]
        ids = [row["id"] for row in rows]
        gold = np.array([row["label"] for row in rows])
        late = np.mean([scores(FUSED / f"late_text.seed{s}.{split}.jsonl", ids) for s in (42, 43, 44)], axis=0)
        m2 = scores(M2 / f"roberta.{split}.jsonl", ids)
        meta = scores(EXT2 / f"meta_lr.{split}.jsonl", ids)
        late_ok, m2_ok = (late >= 0.5) == gold, (m2 >= 0.5) == gold
        flips[split] = {"errors": int((~late_ok).sum()), "fixed_vs_m2": int((late_ok & ~m2_ok).sum()),
                        "broken_vs_m2": int((~late_ok & m2_ok).sum()),
                        "false_negatives": int((~late_ok & (gold == 1)).sum()),
                        "false_positives": int((~late_ok & (gold == 0)).sum())}
        for i in rng.choice(np.flatnonzero(~late_ok), PER_SPLIT, replace=False):
            r = rows[i]
            sample.append({"split": split, "row": int(i), "gold": int(gold[i]), "helpful_vote": r["helpful_vote"],
                           "late": round(float(late[i]), 3), "m2_roberta": round(float(m2[i]), 3),
                           "meta_lr": round(float(meta[i]), 3), "rating": r["rating"],
                           "verified": r["verified_purchase"], "images": r.get("images"),
                           "rating_number": r.get("rating_number"), "average_rating": r.get("average_rating"),
                           "words": len(f"{r.get('title') or ''} {r.get('text') or ''}".split()),
                           "title": r.get("title"), "text": r.get("text")})
    with (OUT / "error_sample.jsonl").open("w", encoding="utf-8") as handle:
        for item in sample:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (OUT / "error_counts.json").write_text(json.dumps(flips, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(flips, indent=1))


if __name__ == "__main__":
    main()
