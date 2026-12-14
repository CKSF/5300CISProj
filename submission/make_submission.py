"""Build the final submission folder (report, slides, data/, code/, output/) and check that the
submitted predictions reproduce the report's tables.

    python submission/make_submission.py /path/to/CIS5300_Final
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "submission"
SPLITS = ("electronics_2015_2018", "shift_electronics_2021", "shift_books_2015_2018",
          "shift_home_kitchen_2015_2018", "shift_beauty_2015_2018")
CODE = ["build_dataset.py", "milestone2/score.py", "milestone2/simple-baseline.py", "milestone2/strong-baseline.py",
        "milestone2/scoring.md", "milestone2/simple-baseline.md", "milestone2/strong-baseline.md",
        "milestone3/review_data.py", "milestone3/train_extension1.py", "milestone3/train_fusion_arms.py",
        "milestone3/final_fusion.py", "milestone3/final_eval.py", "milestone3/error_sample.py",
        "milestone3/make_figures.py", "milestone3/make_report_tables.py", "milestone3/audit_token_lengths.py", "milestone3/TRAINING_HANDOFF.md"]
EXT1 = ROOT / "milestone3" / "CIS5300_M3_Extension1_Expanded" / "predictions"


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        shutil.rmtree(out)
    copy(ROOT / "final_report" / "main.pdf", out / "final_report.pdf")
    copy(ROOT / "final_report" / "final_slides.pdf", out / "final_slides.pdf")
    copy(HERE / "README.md", out / "README.md")

    # data/
    copy(ROOT / "data" / "data_m3.zip", out / "data" / "data_m3.zip")
    with (ROOT / "data" / "data_m3" / "electronics_2015_2018" / "train.jsonl").open() as handle:
        example = json.loads(handle.readline())
    example["text"] = example["text"][:300] + ("…" if len(example["text"]) > 300 else "")
    (out / "data" / "README.md").write_text((HERE / "data_README.md").read_text().replace(
        "EXAMPLE_PLACEHOLDER", "```json\n" + json.dumps(example, indent=1, ensure_ascii=False) + "\n```"))

    # code/
    for rel in CODE:
        copy(ROOT / rel, out / "code" / rel)
    copy(HERE / "code_README.md", out / "code" / "README.md")

    # output/
    o = out / "output"
    for split in SPLITS:
        rows = [json.loads(line) for line in (ROOT / "data" / "data_m3" / split / "test.jsonl").open()]
        gold = o / "gold" / split / "test.jsonl"
        gold.parent.mkdir(parents=True, exist_ok=True)
        gold.write_text("".join(json.dumps({"row_id": i, "id": r["id"], "label": r["label"]}) + "\n"
                                for i, r in enumerate(rows)))
        for prefix in ("all_zero", "word_count", "tf-idf", "roberta"):
            copy(ROOT / "milestone2" / "predictions" / f"{prefix}.{split}.jsonl", o / "predictions" / "m2" / f"{prefix}.{split}.jsonl")
    for path in EXT1.glob("*.jsonl"):
        copy(path, o / "predictions" / "extension1" / path.name)
    copy(EXT1 / "extension1_manifest.json", o / "predictions" / "extension1" / "extension1_manifest.json")
    for path in (ROOT / "milestone3" / "final_predictions").iterdir():
        copy(path, o / "predictions" / "extension2" / path.name)
    for path in (ROOT / "milestone3" / "final_outputs").iterdir():
        copy(path, o / "results" / path.name)

    # check: rescore from the submitted files only, compare with the committed results
    py = sys.executable
    subprocess.run([py, str(out / "code/milestone3/final_eval.py"), "--data-dir", "gold", "--m2-dir", "predictions/m2",
                    "--ext1-dir", "predictions/extension1", "--ext2-dir", "predictions/extension2",
                    "--out-dir", "rescored"], cwd=o, check=True, capture_output=True)
    same = (o / "rescored" / "FINAL_RESULTS.md").read_text() == (o / "results" / "FINAL_RESULTS.md").read_text()
    shutil.rmtree(o / "rescored")
    if not same:
        raise SystemExit("Rescoring the submitted predictions does not reproduce FINAL_RESULTS.md")
    score = subprocess.run([py, "../code/milestone2/score.py", "--predictions",
                            "predictions/extension2/late_text.seed42.shift_books_2015_2018.jsonl",
                            "--gold", "gold/shift_books_2015_2018/test.jsonl"],
                           cwd=o, check=True, capture_output=True, text=True).stdout.strip()
    table = "\n".join((o / "results" / "FINAL_RESULTS.md").read_text().splitlines()[4:11])
    (o / "README.md").write_text((HERE / "output_README.md").read_text()
                                 .replace("SCORE_OUTPUT_PLACEHOLDER", score).replace("TABLE_PLACEHOLDER", table))
    print(f"Built {out}; rescoring reproduces FINAL_RESULTS.md.\n{score}")


if __name__ == "__main__":
    main()
