# Code — Review helpfulness under time and category shift

All commands run from the `code/` directory after the data has been unpacked (step 0). Python 3.10+.

```bash
python -m pip install numpy scipy scikit-learn matplotlib tqdm torch "transformers==4.51.3"
```

| Step | Script | What it does | Hardware / time |
|---|---|---|---|
| 0 | — | `unzip ../data/data_m3.zip -d data/` → `data/data_m3/<split>/{train,dev,test}.jsonl` and `data/data_m3/dann_auxiliary/` | — |
| 1 | `milestone2/score.py` | Official scorer: accuracy, macro-F1, ROC-AUC for one prediction file | CPU, seconds |
| 2 | `milestone2/simple-baseline.py` | Majority class, word count ≥ 43, TF-IDF + metadata LR | CPU, ~15 s |
| 3 | `milestone2/strong-baseline.py` | Published baseline: fine-tuned RoBERTa-base, text only (Milestone 2 run) | GPU |
| 4 | `milestone3/train_extension1.py` | Extension 1: hyperparameter search, text-only / + metadata / + DANN, length ablations, 3 seeds | T4 GPU, ~13–20 min per run |
| 5 | `milestone3/final_fusion.py` | Extension 2: late fusion of RoBERTa with metadata; controls: recalibrated RoBERTa logit, metadata-only LR, TF-IDF + exposure | CPU, ~15 s |
| 6 | `milestone3/final_eval.py` | Scores every system (5 test sets + pooled shifted), mean ± SD over seeds, paired bootstrap 95% CIs, p-values, Holm correction over 150 tests, per-seed differences → `FINAL_RESULTS.md`, `results.json` | CPU, ~1 min |
| 7 | `milestone3/error_sample.py` | Draws the 100 random late-fusion errors used in the error analysis | CPU, seconds |
| 8 | `milestone3/make_figures.py`, `milestone3/make_report_tables.py` | Report and slide figures; LaTeX tables of the report (`final_report/tables/`) | CPU, seconds |

Other files: `build_dataset.py` (builds the splits from the raw Amazon Reviews 2023 files),
`milestone3/review_data.py` (data loader and metadata features for Extension 2),
`milestone3/train_fusion_arms.py` (the single-seed end-to-end variants in the report's appendix:
early fusion with exposure features and wide & deep), `milestone3/audit_token_lengths.py`
(truncation statistics).

## Reproduce the report

```bash
# 0. data
mkdir -p data && unzip -q ../data/data_m3.zip -d data/

# 1-2. simple baselines (writes milestone2/predictions/{all_zero,word_count,tf-idf}.<split>.jsonl)
python milestone2/simple-baseline.py --data-dir data/data_m3

# 3. published baseline (writes milestone2/predictions/roberta.<split>.jsonl)
python milestone2/strong-baseline.py --data-dir data/data_m3

# 4. Extension 1: search, then 8 arms x 3 seeds (writes
#    milestone3/CIS5300_M3_Extension1_Expanded/{runs,predictions}/)
python milestone3/train_extension1.py --stage all --device cuda --search-seed 42 --seeds 42 43 44

# 5. Extension 2 (writes milestone3/final_predictions/)
python milestone3/final_fusion.py

# 6. all tables (writes milestone3/final_outputs/FINAL_RESULTS.md, results.json, tables.tex)
python milestone3/final_eval.py

# 7-8. error sample, figures and report tables
python milestone3/error_sample.py
python milestone3/make_figures.py
python milestone3/make_report_tables.py
```

Steps 3–4 need a GPU. To skip them, copy the submitted predictions from `../output/predictions/`
into `milestone2/predictions/` and `milestone3/CIS5300_M3_Extension1_Expanded/predictions/`
(see `../output/README.md`); steps 5–8 then reproduce every number in the report on a CPU.

## Score one file

```bash
python milestone2/score.py --predictions ../output/predictions/extension2/late_text.seed42.shift_books_2015_2018.jsonl \
                           --gold ../output/gold/shift_books_2015_2018.jsonl
```

Prediction files are JSON lines with `row_id`, `id`, `prediction` (0/1) and `score` (probability of
class 1); the Extension 1 files also have `logit`, `token_count` and `truncated`.
