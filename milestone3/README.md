# Milestone 3 — Extension 1 code

Fully fine-tuned RoBERTa-base with review/product metadata (and an optional domain-adversarial
head), evaluated on the source test set and four shifted test sets.

| File | What it does |
|---|---|
| `review_data.py` | Loads `data/data_m3/`, builds the metadata feature sets, fits the scaler on source train only; `python milestone3/review_data.py` audits the splits (missing fields, product/review overlap). |
| `train_extension1.py` | Trains one arm (one feature set, optional DANN), selects the checkpoint by source-dev accuracy, writes predictions for source dev + 5 test splits. |
| `fusion_m3.py` | CPU only: metadata-only LR, TF-IDF + exposure LR, and late fusion (LR on source dev over [RoBERTa logit; metadata]); writes prediction files for `eval_m3.py`. |
| `eval_m3.py` | Scores every M2/M3 system and compares them with paired-bootstrap 95% CIs → `eval_outputs/M3_RESULTS.md`. |
| `colab_m3.ipynb` | Colab (free T4) run for the early-fusion arms (exposure, text only, exposure_clean). |
| `colab_m3_fusion.ipynb` | Colab run for late fusion, baselines and the wide & deep arm, plus the final scoring. |
| `eval_outputs/M3_RESULTS.md` | Final M3 numbers. |

## Setup

```bash
unzip -q data/data_m3.zip -d data/data_m3     # creates data/data_m3/<split>/{train,dev,test}.jsonl
python -m pip install torch "transformers==4.51.3" scikit-learn tqdm numpy
```

## Feature sets (`--features`)

| Name | Metadata (standardized on source train) |
|---|---|
| `none` | — (text-only control, same script and head) |
| `base` | star rating, verified purchase, log(1 + word count) |
| `exposure_clean` | `base` + review has images |
| `exposure` | `exposure_clean` + log(1 + product rating count), product average rating, rating − average, \|rating − average\| |

`rating_number` and `average_rating` are product-level values from the 2023 dump (see the report's
caveat). `helpful_vote`, which the label is built from, is never read.

## Train and predict

Run from the project root, one arm per call (~21 min per arm on a T4, fp16):

```bash
python milestone3/train_extension1.py --features exposure --output-dir milestone3/outputs/roberta_exposure/seed42
python milestone3/train_extension1.py --features none
python milestone3/train_extension1.py --features exposure_clean
python milestone3/train_extension1.py --features base --dann          # DANN arm (aux. domain: Electronics 2019–20)
python milestone3/train_extension1.py --features exposure --fusion wide   # wide & deep: + linear metadata->logit, heads at lr 1e-3

python milestone3/train_extension1.py --features exposure --smoke-test-only --device cpu   # one step, sanity check
python milestone3/train_extension1.py --features exposure --predict-only                   # re-predict from best.pt
```

Defaults: seed 42, batch 8, lr 2e-5, 3 epochs, 10% warmup, max 256 tokens. Output dir defaults to
`milestone3/outputs/roberta_<features>[_dann]/seed<seed>/` and contains `best.pt`, `training.json`
and `predictions/roberta_<features>.<split>.jsonl` (`row_id`, `prediction`, `score`, `id`).
Training resumes from `last.pt` after a disconnect.

## Late fusion, baselines, evaluation

```bash
mkdir -p milestone3/m3_predictions
cp milestone3/outputs/*/seed42/predictions/*.jsonl milestone3/m3_predictions/
python milestone3/fusion_m3.py                 # needs roberta_none / roberta_exposure dev + test predictions
python milestone3/eval_m3.py --resamples 10000  # -> milestone3/eval_outputs/M3_RESULTS.md
```

`fusion_m3.py` writes `meta_lr`, `meta_lr_clean`, `tfidf_exposure`, `late_roberta_none`,
`late_roberta_none_clean` and `late_roberta_exposure` prediction files. The late-fusion combiner is
fit on source-dev labels only (5-fold CV for its regularization); test labels are never used.

Systems whose prediction files are missing are skipped. M2 predictions are read from
`milestone2/predictions/`, the earlier base-metadata runs from `milestone3/extension1_predictions/`.

## Colab

Open `colab_m3.ipynb`, set the runtime to T4 GPU and run the cells in order: it clones this branch,
unzips the data, smoke-tests each arm, trains the three arms (outputs to Google Drive so a
disconnect can resume) and runs `eval_m3.py`.
