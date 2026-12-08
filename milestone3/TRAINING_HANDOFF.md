# CIS 5300 Milestone 3 Training Handoff

The expanded Extension 1 experiment compares fully fine-tuned RoBERTa-base models for Amazon review helpfulness. It includes three main models and five length ablations. The final runs use **learning rate `2e-5`, batch size `16`, two epochs, seeds `42/43/44`, and NVIDIA T4 with CUDA fp16 AMP**. The selected DANN gradient reversal peak is **`0.3`**.

From the `5300CISProj` repository root, the results directory is `milestone3/CIS5300_M3_Extension1_Expanded/`. The paths in this table are relative to that results directory.

| Resource | Files |
| --- | --- |
| Main experiment | `runs/predictions_main.zip` (54 prediction JSONLs), `runs/predictions_main.json` |
| All final experiments | `runs/predictions.zip` (144 prediction JSONLs), `runs/predictions.json` |
| Tuning and logs | `runs/selection.json`, `runs/search/`, `runs/final/` |
| Per-seed predictions and input checksums | `predictions/`, `predictions/extension1_manifest.json` |

## 1. Model architecture

The tokenizer combines the review title and body as `title </s> body` when a title exists. We take the first token's last-layer hidden state from RoBERTa-base as the **768-dimensional text representation**. All runs update the embedding and Transformer layers along with the task heads used in that arm.

The metadata vector has **11 features**. Five dimensions encode the star rating as a one-hot vector. The other six hold verified purchase, `log1p` of title-plus-body word count, decimal digits per word, title word count, a body paragraph-break indicator, and a review-image indicator. We standardize these six on source train and reuse those statistics throughout. Missing optional image values map to the train mean after scaling. The optional product-snapshot features are disabled.

The metadata branch projects `11 → 32` with a linear layer and Tanh, then concatenates the result with the 768-dimensional text vector. Text only uses a zero vector in the same 32-dimensional slot. The shared helpfulness head is `Dropout(0.1) → Linear(800, 768) → Tanh → Dropout(0.1) → Linear(768, 2)`. It is supervised by source helpfulness labels.

```mermaid
flowchart TD
    S["Labeled source review"] --> E["Shared RoBERTa-base encoder"]
    T["Unlabeled target review"] -->|DANN only| E
    S --> M["Optional metadata projection to 32"]
    E -->|Source text state| C["Concatenate to 800 dimensions"]
    M --> C
    C --> H["Helpfulness classifier"]
    E -->|Source and target text states| G["Gradient reversal"]
    G --> D["Source vs. target classifier"]
```

In the DANN arm, source and auxiliary target text use the same encoder. The GRL passes the text representation through in the forward pass and multiplies its incoming encoder gradient by `-λ`. The domain head takes the 768-dimensional text representation and applies `Linear(768, 256) → GELU → Dropout(0.1) → Linear(256, 2)`. The source label is `0` and the pooled target label is `1`. A batch has 16 labeled source reviews and 16 unlabeled target reviews. The auxiliary target reviews contribute only to the domain task. The domain branch consumes text representations before metadata fusion and is unused at inference.

The scalar training objective is `helpfulness CE + 0.5 × (source domain CE + target domain CE)` for DANN. On the encoder path, the GRL scales the domain gradient by `-λ`. The domain head receives its usual cross-entropy gradient. The schedule is `λ(k) = peak × min(k / max(batches_per_epoch − 1, 1), 1)` for zero-based global batch index `k`. It starts at 0, reaches the selected peak at the last batch of epoch 1, and stays there through epoch 2.

## 2. Data and final training settings

The labeled source is Electronics 2015–2018 with 24,000 train and 3,000 dev reviews. The DANN auxiliary pool contains 5,000 unlabeled text reviews from each of the four shifted domains for a total of 20,000. The five held-out test files total 23,000 reviews. Dev accuracy selects both configurations and checkpoints. Test scores are computed after the best dev checkpoint has been selected.

| Test split | JSONL under `data_m3/` | Rows | CRC32 |
| --- | --- | --- | --- |
| Electronics 2015–2018 | `electronics_2015_2018/test.jsonl` | 3,000 | `e194c4eb` |
| Electronics 2021 | `shift_electronics_2021/test.jsonl` | 5,000 | `2a9d27de` |
| Books 2015–2018 | `shift_books_2015_2018/test.jsonl` | 5,000 | `cbffb3a5` |
| Home & Kitchen 2015–2018 | `shift_home_kitchen_2015_2018/test.jsonl` | 5,000 | `ad097d94` |
| Beauty & Personal Care 2015–2018 | `shift_beauty_2015_2018/test.jsonl` | 5,000 | `cbf6aa0a` |

**Shared settings for all eight final arms**

- **Model and tokenizer** `FacebookAI/roberta-base` at `e2da8e2f811d1448a5b465c236feacd80ffbac7b` with `transformers==4.51.3`.
- **Optimizer** AdamW over the full model, learning rate `2e-05`, weight decay `0.01`, linear schedule with `10%` warmup. The two-epoch run schedules 3,000 source steps and 300 warmup steps. The scheduler advances on successful optimizer steps.
- **Batches and precision** 16 train, 32 eval, fp16 autocast and gradient scaling on an NVIDIA T4. DANN adds 16 target samples per step. CUDA batches use dynamic padding to a multiple of eight within the arm's length cap.
- **Epochs and seeds** Two epochs for each of seeds `42`, `43`, `44`. Search used seed `42` for each trial. The DANN auxiliary loader uses the run seed plus one.
- **Checkpoint selection** Source dev evaluation every half epoch. Highest dev accuracy wins. An exact tie keeps the earlier checkpoint. The other dev metrics come from that same checkpoint. The positive score is `sigmoid(logit_1 − logit_0)` with a `0.5` prediction threshold.
- **Length policies** The token cap includes special tokens. `head` keeps the prefix. `head_tail` splits the available token budget between the prefix and suffix, assigning any extra token to the prefix. Length masking sets the standardized `log_word_count` input to zero and preserves the other ten metadata inputs.

| Experiment | Run prefix | Max length | Truncation | Metadata | λ peak |
| --- | --- | --- | --- | --- | --- |
| Text only | `roberta_text` | 256 | `head` | Zero vector | Off |
| Text + metadata | `roberta_metadata` | 256 | `head` | Yes | Off |
| Text + metadata + DANN | `roberta_metadata_dann` | 256 | `head` | Yes | 0.3 |
| Text only, 512 | `roberta_text_512` | 512 | `head` | Zero vector | Off |
| Text + metadata, 512 | `roberta_metadata_512` | 512 | `head` | Yes | Off |
| Text only, head + tail | `roberta_text_head_tail` | 256 | `head_tail` | Zero vector | Off |
| Text + metadata, head + tail | `roberta_metadata_head_tail` | 256 | `head_tail` | Yes | Off |
| Text + metadata, length feature masked | `roberta_metadata_no_length` | 256 | `head` | Length masked | Off |

## 3. Hyperparameter search

Stage 1 trained text only for all 18 combinations. Stage 2 kept the winning optimizer settings fixed, added metadata and DANN, and tested four GRL peaks. Every row reports the checkpoint with the highest source dev accuracy within that trial. Search used a single seed (`42`), so use these rows for the parameter-sensitivity table and the paired three-seed final runs for the main comparison. Each final seed was trained in a separate run. The log paths are relative to `milestone3/CIS5300_M3_Extension1_Expanded/`.

### Stage 1 · Text-only grid

| LR | Planned epochs | Batch | Best epoch | Dev accuracy | Dev macro-F1 | Dev ROC-AUC | Selected | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1e-05` | 2 | 16 | 2 | 0.8033 | 0.8033 | 0.8756 |  | `runs/search/optimizer/lr-1e-05_epochs-2_batch-16/training.json` |
| `1e-05` | 2 | 32 | 2 | 0.7993 | 0.7993 | 0.8728 |  | `runs/search/optimizer/lr-1e-05_epochs-2_batch-32/training.json` |
| `1e-05` | 3 | 16 | 1.5 | 0.8053 | 0.8053 | 0.8737 |  | `runs/search/optimizer/lr-1e-05_epochs-3_batch-16/training.json` |
| `1e-05` | 3 | 32 | 2.5 | 0.8063 | 0.8063 | 0.8745 |  | `runs/search/optimizer/lr-1e-05_epochs-3_batch-32/training.json` |
| `1e-05` | 4 | 16 | 1.5 | 0.8050 | 0.8050 | 0.8736 |  | `runs/search/optimizer/lr-1e-05_epochs-4_batch-16/training.json` |
| `1e-05` | 4 | 32 | 3 | 0.8033 | 0.8032 | 0.8729 |  | `runs/search/optimizer/lr-1e-05_epochs-4_batch-32/training.json` |
| `2e-05` | 2 | 16 | 2 | 0.8070 | 0.8070 | 0.8766 | **Yes** | `runs/search/optimizer/lr-2e-05_epochs-2_batch-16/training.json` |
| `2e-05` | 2 | 32 | 2 | 0.8013 | 0.8013 | 0.8736 |  | `runs/search/optimizer/lr-2e-05_epochs-2_batch-32/training.json` |
| `2e-05` | 3 | 16 | 1.5 | 0.8060 | 0.8060 | 0.8734 |  | `runs/search/optimizer/lr-2e-05_epochs-3_batch-16/training.json` |
| `2e-05` | 3 | 32 | 2 | 0.8037 | 0.8036 | 0.8751 |  | `runs/search/optimizer/lr-2e-05_epochs-3_batch-32/training.json` |
| `2e-05` | 4 | 16 | 2 | 0.8020 | 0.8020 | 0.8766 |  | `runs/search/optimizer/lr-2e-05_epochs-4_batch-16/training.json` |
| `2e-05` | 4 | 32 | 1.5 | 0.8007 | 0.8007 | 0.8719 |  | `runs/search/optimizer/lr-2e-05_epochs-4_batch-32/training.json` |
| `3e-05` | 2 | 16 | 2 | 0.8007 | 0.8007 | 0.8718 |  | `runs/search/optimizer/lr-3e-05_epochs-2_batch-16/training.json` |
| `3e-05` | 2 | 32 | 2 | 0.8027 | 0.8026 | 0.8730 |  | `runs/search/optimizer/lr-3e-05_epochs-2_batch-32/training.json` |
| `3e-05` | 3 | 16 | 1.5 | 0.8043 | 0.8043 | 0.8730 |  | `runs/search/optimizer/lr-3e-05_epochs-3_batch-16/training.json` |
| `3e-05` | 3 | 32 | 3 | 0.8013 | 0.8013 | 0.8707 |  | `runs/search/optimizer/lr-3e-05_epochs-3_batch-32/training.json` |
| `3e-05` | 4 | 16 | 1.5 | 0.8017 | 0.8015 | 0.8733 |  | `runs/search/optimizer/lr-3e-05_epochs-4_batch-16/training.json` |
| `3e-05` | 4 | 32 | 2 | 0.8013 | 0.8009 | 0.8737 |  | `runs/search/optimizer/lr-3e-05_epochs-4_batch-32/training.json` |

### Stage 2 · DANN GRL grid

Fixed at `2e-5`, two epochs, and source/auxiliary batch size 16 each.

| λ peak | Best epoch | Dev accuracy | Dev macro-F1 | Dev ROC-AUC | Selected | Log |
| --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 2 | 0.8050 | 0.8050 | 0.8797 |  | `runs/search/dann/lambda-0.05/training.json` |
| 0.1 | 2 | 0.8103 | 0.8103 | 0.8823 |  | `runs/search/dann/lambda-0.1/training.json` |
| 0.3 | 2 | 0.8127 | 0.8127 | 0.8820 | **Yes** | `runs/search/dann/lambda-0.3/training.json` |
| 1 | 2 | 0.8073 | 0.8073 | 0.8772 |  | `runs/search/dann/lambda-1/training.json` |

The final optimizer settings are **`2e-5` / 2 epochs / batch 16**, selected at dev accuracy **0.8070**. The final DANN peak is **`0.3`**, selected at **0.8127** dev accuracy. Peak `0.1` had the highest search ROC-AUC, while the selection criterion was accuracy.

## 4. Training logs by epoch

Each saved `training.json` records metrics at epochs `0.5`, `1.0`, `1.5`, and `2.0` for final runs. The tables below use **end-of-epoch dev metrics** and training losses averaged across that full epoch. For each loss or domain accuracy, the two logged half-epoch values are weighted by their batch counts. All batches are full in these runs. DANN accuracy is the mean of the source and target domain accuracies. The raw JSON contains the original half-epoch entries, the two domain accuracies, `λ`, and skipped AMP optimizer steps.

The training console log matches **140 evaluation events** from all **24 final runs** and **8 search trials**. The other **14 search trials** were reused and are included from their saved JSON logs.

### Main arms · Full-epoch logs

| Experiment | Seed | Epoch | Helpfulness loss | Domain loss | Domain accuracy | Dev accuracy | Dev macro-F1 | Dev ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Text only | 42 | 1 | 0.4838 | — | — | 0.7900 | 0.7891 | 0.8705 |
| Text only | 42 | 2 | 0.4242 | — | — | 0.8010 | 0.8010 | 0.8741 |
| Text only | 43 | 1 | 0.4838 | — | — | 0.7930 | 0.7921 | 0.8707 |
| Text only | 43 | 2 | 0.4294 | — | — | 0.8033 | 0.8033 | 0.8746 |
| Text only | 44 | 1 | 0.4904 | — | — | 0.7807 | 0.7788 | 0.8688 |
| Text only | 44 | 2 | 0.4313 | — | — | 0.7957 | 0.7956 | 0.8733 |
| Text + metadata | 42 | 1 | 0.4762 | — | — | 0.7960 | 0.7952 | 0.8768 |
| Text + metadata | 42 | 2 | 0.4141 | — | — | 0.8100 | 0.8100 | 0.8815 |
| Text + metadata | 43 | 1 | 0.4799 | — | — | 0.8003 | 0.8001 | 0.8773 |
| Text + metadata | 43 | 2 | 0.4216 | — | — | 0.8063 | 0.8063 | 0.8809 |
| Text + metadata | 44 | 1 | 0.4817 | — | — | 0.7820 | 0.7794 | 0.8774 |
| Text + metadata | 44 | 2 | 0.4201 | — | — | 0.8063 | 0.8063 | 0.8823 |
| Text + metadata + DANN | 42 | 1 | 0.4823 | 0.6903 | 0.5459 | 0.7987 | 0.7986 | 0.8748 |
| Text + metadata + DANN | 42 | 2 | 0.4362 | 0.9371 | 0.3749 | 0.8137 | 0.8137 | 0.8809 |
| Text + metadata + DANN | 43 | 1 | 0.4817 | 0.7101 | 0.5366 | 0.7820 | 0.7800 | 0.8745 |
| Text + metadata + DANN | 43 | 2 | 0.4270 | 0.8670 | 0.3907 | 0.8073 | 0.8073 | 0.8792 |
| Text + metadata + DANN | 44 | 1 | 0.4801 | 0.6763 | 0.5763 | 0.7730 | 0.7692 | 0.8783 |
| Text + metadata + DANN | 44 | 2 | 0.4334 | 0.9522 | 0.2941 | 0.8133 | 0.8133 | 0.8800 |

### Length ablations · Full-epoch logs

| Experiment | Seed | Epoch | Helpfulness loss | Dev accuracy | Dev macro-F1 | Dev ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Text only, 512 | 42 | 1 | 0.4813 | 0.7923 | 0.7915 | 0.8713 |
| Text only, 512 | 42 | 2 | 0.4258 | 0.7983 | 0.7983 | 0.8742 |
| Text only, 512 | 43 | 1 | 0.4864 | 0.7980 | 0.7979 | 0.8685 |
| Text only, 512 | 43 | 2 | 0.4359 | 0.8013 | 0.8013 | 0.8739 |
| Text only, 512 | 44 | 1 | 0.4859 | 0.7737 | 0.7710 | 0.8680 |
| Text only, 512 | 44 | 2 | 0.4290 | 0.8020 | 0.8020 | 0.8745 |
| Text + metadata, 512 | 42 | 1 | 0.4758 | 0.7857 | 0.7843 | 0.8758 |
| Text + metadata, 512 | 42 | 2 | 0.4166 | 0.8067 | 0.8067 | 0.8799 |
| Text + metadata, 512 | 43 | 1 | 0.4776 | 0.8007 | 0.8006 | 0.8758 |
| Text + metadata, 512 | 43 | 2 | 0.4163 | 0.8087 | 0.8086 | 0.8825 |
| Text + metadata, 512 | 44 | 1 | 0.4841 | 0.7873 | 0.7855 | 0.8742 |
| Text + metadata, 512 | 44 | 2 | 0.4267 | 0.8077 | 0.8076 | 0.8823 |
| Text only, head + tail | 42 | 1 | 0.4816 | 0.7973 | 0.7969 | 0.8711 |
| Text only, head + tail | 42 | 2 | 0.4231 | 0.8047 | 0.8047 | 0.8753 |
| Text only, head + tail | 43 | 1 | 0.4852 | 0.7893 | 0.7884 | 0.8690 |
| Text only, head + tail | 43 | 2 | 0.4315 | 0.8020 | 0.8020 | 0.8762 |
| Text only, head + tail | 44 | 1 | 0.4875 | 0.7757 | 0.7737 | 0.8702 |
| Text only, head + tail | 44 | 2 | 0.4296 | 0.7990 | 0.7990 | 0.8755 |
| Text + metadata, head + tail | 42 | 1 | 0.4774 | 0.7930 | 0.7925 | 0.8705 |
| Text + metadata, head + tail | 42 | 2 | 0.4230 | 0.8103 | 0.8103 | 0.8806 |
| Text + metadata, head + tail | 43 | 1 | 0.4801 | 0.8040 | 0.8039 | 0.8767 |
| Text + metadata, head + tail | 43 | 2 | 0.4194 | 0.8077 | 0.8077 | 0.8803 |
| Text + metadata, head + tail | 44 | 1 | 0.4877 | 0.7930 | 0.7923 | 0.8702 |
| Text + metadata, head + tail | 44 | 2 | 0.4338 | 0.8057 | 0.8056 | 0.8801 |
| Text + metadata, length feature masked | 42 | 1 | 0.4782 | 0.7683 | 0.7683 | 0.8482 |
| Text + metadata, length feature masked | 42 | 2 | 0.4280 | 0.8073 | 0.8073 | 0.8789 |
| Text + metadata, length feature masked | 43 | 1 | 0.4798 | 0.8027 | 0.8025 | 0.8755 |
| Text + metadata, length feature masked | 43 | 2 | 0.4199 | 0.8090 | 0.8090 | 0.8806 |
| Text + metadata, length feature masked | 44 | 1 | 0.4789 | 0.7880 | 0.7863 | 0.8786 |
| Text + metadata, length feature masked | 44 | 2 | 0.4178 | 0.8090 | 0.8090 | 0.8833 |

## 5. Hardware and per-run duration

The final runs used an **NVIDIA T4** with **CUDA fp16 AMP**, with three seeds per arm. The JSON records the precision. The durations are **end-to-end estimates** from the original run-directory and `training.json` creation timestamps. They include model setup, training, dev evaluations, and prediction export to staging. The console log contains progress and ETA. Exact training-only timing is unavailable.

| Final arm | Seed 42 | Seed 43 | Seed 44 | Median | GPU |
| --- | --- | --- | --- | --- | --- |
| Text only | 12:54 | 12:47 | 12:47 | 12:47 | NVIDIA T4 |
| Text + metadata | 12:48 | 12:48 | 12:47 | 12:48 | NVIDIA T4 |
| Text + metadata + DANN | 19:04 | 19:05 | 19:05 | 19:05 | NVIDIA T4 |
| Text only, 512 | 20:25 | 20:21 | 20:22 | 20:22 | NVIDIA T4 |
| Text + metadata, 512 | 20:25 | 20:18 | 20:22 | 20:22 | NVIDIA T4 |
| Text only, head + tail | 12:47 | 12:47 | 12:46 | 12:47 | NVIDIA T4 |
| Text + metadata, head + tail | 12:47 | 12:48 | 12:46 | 12:47 | NVIDIA T4 |
| Text + metadata, length feature masked | 12:46 | 12:46 | 12:45 | 12:46 | NVIDIA T4 |

Times are `m:ss`. Find the original per-seed logs at `milestone3/CIS5300_M3_Extension1_Expanded/runs/final/<run-prefix>.seed<seed>/training.json`. The 24 final runs correspond to 8 arms × 3 seeds. The search adds 18 optimizer trials and 4 DANN trials, each with one seed. The resumed `3e-5` / 3 epochs / batch 16 trial reused an earlier run directory, so its directory age is excluded from runtime comparisons.

## 6. Reproduction README

### From a fresh checkout

1. Put the expanded `train_extension1.py` in `milestone3/`. Extract `data_m3.zip` at the repository root so the path `data_m3/electronics_2015_2018/train.jsonl` exists. The bundle also contains the four `data_m3/dann_auxiliary/*.jsonl` inputs. Confirm the data version against the prediction manifest listed in §7.
2. Use a CUDA-enabled PyTorch environment on a GPU. Install the trainer dependencies and verify the GPU from the same environment that will run the script.

```bash
python -m pip install 'transformers==4.51.3' numpy scikit-learn tqdm
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

3. Run all stages from the repository root. The trainer searches and trains missing runs, reuses completed runs with matching settings, and packages the predictions and metrics. The defaults use the pinned model revision, leave product snapshot features disabled, and write to the results directory described above. Use empty directories with `--output-dir` and `--predictions-dir` for an independent rerun.

```bash
python milestone3/train_extension1.py \
  --stage all --device cuda \
  --data-dir data_m3 \
  --output-dir milestone3/CIS5300_M3_Extension1_Expanded/runs \
  --predictions-dir milestone3/CIS5300_M3_Extension1_Expanded/predictions \
  --search-seed 42 --seeds 42 43 44
```

### Run one stage or regenerate predictions

The commands below use the same default data and output directories shown above. `search` writes `selection.json`. `main` reuses that selection and runs only the three main arms. `length` runs the five length variants and their two reference arms, reusing completed matching files when present. Add `--mode text-only`, `--mode metadata`, or `--mode dann` to `--stage main` to run a single architecture.

```bash
python milestone3/train_extension1.py --stage search --device cuda
python milestone3/train_extension1.py --stage main --device cuda
python milestone3/train_extension1.py --stage length --device cuda
```

Within the results directory, `main` writes `runs/predictions_main.zip` and `runs/predictions_main.json`. The `all` stage writes `runs/predictions.zip` and `runs/predictions.json`. The `length` stage writes `runs/predictions_length.zip` and `runs/predictions_length.json`.

Add `--save-checkpoints` to the original final training command if the team needs durable `best.pt` files. To aggregate existing predictions or regenerate missing files from matching saved checkpoints, use the following command with the original selection, data, and output paths. The supplied results contain prediction files and training logs. Use the exported JSONLs for evaluation. Regenerating a missing JSONL from these results requires rerunning training for that arm and seed.

```bash
python milestone3/train_extension1.py --stage all --predict-only --device cuda
```

## 7. Prediction handoff

The predictions are in `milestone3/CIS5300_M3_Extension1_Expanded/predictions/`. The main ZIP contains 54 files (three arms × three seeds × six splits). The full ZIP contains 144 (eight arms × three seeds × six splits). Both archives store the JSONL files at their root.

| Main model | Filename pattern in `predictions/` | Example filename |
| --- | --- | --- |
| Text only | `roberta_text.seed<seed>.<split>.jsonl` | `roberta_text.seed42.dev.jsonl` |
| Text + metadata | `roberta_metadata.seed<seed>.<split>.jsonl` | `roberta_metadata.seed42.dev.jsonl` |
| Text + metadata + DANN | `roberta_metadata_dann.seed<seed>.<split>.jsonl` | `roberta_metadata_dann.seed42.dev.jsonl` |

`<seed>` is `42`, `43`, or `44`. `<split>` is `dev`, `electronics_2015_2018`, `shift_electronics_2021`, `shift_books_2015_2018`, `shift_home_kitchen_2015_2018`, or `shift_beauty_2015_2018`. Files include `row_id` (zero-based), `id`, `prediction`, `score`, `logit` (positive minus negative), `token_count`, and `truncated`. Only dev exports include `label`. Join test scores to their source test files by `id` and preserve row order. The `predictions/extension1_manifest.json` file in the results directory records the model revision, settings, seeds, and input CRC32s.

### Main test metrics for cross-checking

Cells show mean ± sample standard deviation over the three final seeds. See `runs/predictions_main.json` for the full-precision aggregates and per-seed test metrics.

| Model | Test split | Accuracy | Macro-F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Text only | Electronics 2015–2018 | 0.8017 ± 0.0019 | 0.8016 ± 0.0019 | 0.8735 ± 0.0008 |
| Text only | Electronics 2021 | 0.7579 ± 0.0027 | 0.7578 ± 0.0027 | 0.8318 ± 0.0004 |
| Text only | Books 2015–2018 | 0.7697 ± 0.0030 | 0.7695 ± 0.0031 | 0.8370 ± 0.0018 |
| Text only | Home & Kitchen 2015–2018 | 0.7656 ± 0.0037 | 0.7646 ± 0.0039 | 0.8422 ± 0.0031 |
| Text only | Beauty & Personal Care 2015–2018 | 0.7460 ± 0.0051 | 0.7439 ± 0.0063 | 0.8291 ± 0.0010 |
| Text + metadata | Electronics 2015–2018 | 0.8062 ± 0.0021 | 0.8062 ± 0.0022 | 0.8841 ± 0.0006 |
| Text + metadata | Electronics 2021 | 0.7621 ± 0.0033 | 0.7620 ± 0.0032 | 0.8375 ± 0.0014 |
| Text + metadata | Books 2015–2018 | 0.7760 ± 0.0007 | 0.7759 ± 0.0008 | 0.8418 ± 0.0018 |
| Text + metadata | Home & Kitchen 2015–2018 | 0.7795 ± 0.0021 | 0.7786 ± 0.0025 | 0.8559 ± 0.0038 |
| Text + metadata | Beauty & Personal Care 2015–2018 | 0.7535 ± 0.0049 | 0.7512 ± 0.0063 | 0.8392 ± 0.0004 |
| Text + metadata + DANN | Electronics 2015–2018 | 0.8068 ± 0.0025 | 0.8067 ± 0.0025 | 0.8805 ± 0.0012 |
| Text + metadata + DANN | Electronics 2021 | 0.7637 ± 0.0009 | 0.7636 ± 0.0009 | 0.8335 ± 0.0010 |
| Text + metadata + DANN | Books 2015–2018 | 0.6489 ± 0.0198 | 0.6128 ± 0.0290 | 0.8274 ± 0.0064 |
| Text + metadata + DANN | Home & Kitchen 2015–2018 | 0.7595 ± 0.0123 | 0.7581 ± 0.0136 | 0.8478 ± 0.0042 |
| Text + metadata + DANN | Beauty & Personal Care 2015–2018 | 0.7161 ± 0.0225 | 0.7079 ± 0.0280 | 0.8369 ± 0.0050 |

## Appendix · Full-epoch search logs

These tables use the same epoch aggregation as §4. The optimizer table uses a labeled source loss only. See §3 for the raw half-epoch log paths.

### Text-only optimizer trials

| LR | Epochs planned | Batch | Epoch | Helpfulness loss | Dev accuracy | Dev macro-F1 | Dev ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1e-05` | 2 | 16 | 1 | 0.4851 | 0.7873 | 0.7859 | 0.8722 |
| `1e-05` | 2 | 16 | 2 | 0.4306 | 0.8033 | 0.8033 | 0.8756 |
| `1e-05` | 2 | 32 | 1 | 0.4902 | 0.7963 | 0.7959 | 0.8701 |
| `1e-05` | 2 | 32 | 2 | 0.4370 | 0.7993 | 0.7993 | 0.8728 |
| `1e-05` | 3 | 16 | 1 | 0.4898 | 0.7967 | 0.7961 | 0.8724 |
| `1e-05` | 3 | 16 | 2 | 0.4352 | 0.7993 | 0.7990 | 0.8756 |
| `1e-05` | 3 | 16 | 3 | 0.4008 | 0.7997 | 0.7997 | 0.8737 |
| `1e-05` | 3 | 32 | 1 | 0.4943 | 0.7857 | 0.7840 | 0.8707 |
| `1e-05` | 3 | 32 | 2 | 0.4376 | 0.8040 | 0.8039 | 0.8745 |
| `1e-05` | 3 | 32 | 3 | 0.4118 | 0.8013 | 0.8013 | 0.8747 |
| `1e-05` | 4 | 16 | 1 | 0.4929 | 0.7970 | 0.7966 | 0.8717 |
| `1e-05` | 4 | 16 | 2 | 0.4368 | 0.8027 | 0.8025 | 0.8773 |
| `1e-05` | 4 | 16 | 3 | 0.4025 | 0.7973 | 0.7973 | 0.8724 |
| `1e-05` | 4 | 16 | 4 | 0.3536 | 0.7933 | 0.7933 | 0.8709 |
| `1e-05` | 4 | 32 | 1 | 0.5000 | 0.7867 | 0.7850 | 0.8711 |
| `1e-05` | 4 | 32 | 2 | 0.4392 | 0.7987 | 0.7982 | 0.8746 |
| `1e-05` | 4 | 32 | 3 | 0.4123 | 0.8033 | 0.8032 | 0.8729 |
| `1e-05` | 4 | 32 | 4 | 0.3799 | 0.8010 | 0.8010 | 0.8723 |
| `2e-05` | 2 | 16 | 1 | 0.4813 | 0.7933 | 0.7927 | 0.8719 |
| `2e-05` | 2 | 16 | 2 | 0.4230 | 0.8070 | 0.8070 | 0.8766 |
| `2e-05` | 2 | 32 | 1 | 0.4872 | 0.7897 | 0.7884 | 0.8710 |
| `2e-05` | 2 | 32 | 2 | 0.4317 | 0.8013 | 0.8013 | 0.8736 |
| `2e-05` | 3 | 16 | 1 | 0.4871 | 0.7917 | 0.7912 | 0.8710 |
| `2e-05` | 3 | 16 | 2 | 0.4301 | 0.8043 | 0.8043 | 0.8762 |
| `2e-05` | 3 | 16 | 3 | 0.3691 | 0.8040 | 0.8040 | 0.8701 |
| `2e-05` | 3 | 32 | 1 | 0.4886 | 0.7840 | 0.7821 | 0.8708 |
| `2e-05` | 3 | 32 | 2 | 0.4333 | 0.8037 | 0.8036 | 0.8751 |
| `2e-05` | 3 | 32 | 3 | 0.3879 | 0.7987 | 0.7986 | 0.8728 |
| `2e-05` | 4 | 16 | 1 | 0.4910 | 0.7967 | 0.7964 | 0.8695 |
| `2e-05` | 4 | 16 | 2 | 0.4365 | 0.8020 | 0.8020 | 0.8766 |
| `2e-05` | 4 | 16 | 3 | 0.3853 | 0.7930 | 0.7929 | 0.8675 |
| `2e-05` | 4 | 16 | 4 | 0.3013 | 0.7870 | 0.7870 | 0.8581 |
| `2e-05` | 4 | 32 | 1 | 0.4920 | 0.7860 | 0.7844 | 0.8712 |
| `2e-05` | 4 | 32 | 2 | 0.4339 | 0.8000 | 0.7998 | 0.8753 |
| `2e-05` | 4 | 32 | 3 | 0.3842 | 0.7913 | 0.7913 | 0.8667 |
| `2e-05` | 4 | 32 | 4 | 0.3064 | 0.7910 | 0.7910 | 0.8588 |
| `3e-05` | 2 | 16 | 1 | 0.4877 | 0.7967 | 0.7965 | 0.8679 |
| `3e-05` | 2 | 16 | 2 | 0.4312 | 0.8007 | 0.8007 | 0.8718 |
| `3e-05` | 2 | 32 | 1 | 0.4887 | 0.7837 | 0.7819 | 0.8687 |
| `3e-05` | 2 | 32 | 2 | 0.4328 | 0.8027 | 0.8026 | 0.8730 |
| `3e-05` | 3 | 16 | 1 | 0.4901 | 0.7987 | 0.7987 | 0.8695 |
| `3e-05` | 3 | 16 | 2 | 0.4349 | 0.8003 | 0.8003 | 0.8754 |
| `3e-05` | 3 | 16 | 3 | 0.3729 | 0.7983 | 0.7983 | 0.8682 |
| `3e-05` | 3 | 32 | 1 | 0.4896 | 0.7787 | 0.7765 | 0.8692 |
| `3e-05` | 3 | 32 | 2 | 0.4351 | 0.8000 | 0.7999 | 0.8742 |
| `3e-05` | 3 | 32 | 3 | 0.3823 | 0.8013 | 0.8013 | 0.8707 |
| `3e-05` | 4 | 16 | 1 | 0.4907 | 0.7983 | 0.7983 | 0.8678 |
| `3e-05` | 4 | 16 | 2 | 0.4425 | 0.8000 | 0.8000 | 0.8742 |
| `3e-05` | 4 | 16 | 3 | 0.3997 | 0.7960 | 0.7960 | 0.8674 |
| `3e-05` | 4 | 16 | 4 | 0.3324 | 0.7917 | 0.7916 | 0.8616 |
| `3e-05` | 4 | 32 | 1 | 0.4915 | 0.7837 | 0.7821 | 0.8704 |
| `3e-05` | 4 | 32 | 2 | 0.4392 | 0.8013 | 0.8009 | 0.8737 |
| `3e-05` | 4 | 32 | 3 | 0.3920 | 0.7940 | 0.7940 | 0.8678 |
| `3e-05` | 4 | 32 | 4 | 0.3117 | 0.7877 | 0.7877 | 0.8588 |

### DANN peak trials

| λ peak | Epoch | Helpfulness loss | Domain loss | Domain accuracy | Dev accuracy | Dev macro-F1 | Dev ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 1 | 0.4826 | 0.6432 | 0.6246 | 0.7920 | 0.7907 | 0.8761 |
| 0.05 | 2 | 0.4300 | 0.6498 | 0.6251 | 0.8050 | 0.8050 | 0.8797 |
| 0.1 | 1 | 0.4784 | 0.6491 | 0.6197 | 0.7950 | 0.7941 | 0.8775 |
| 0.1 | 2 | 0.4223 | 0.7203 | 0.5049 | 0.8103 | 0.8103 | 0.8823 |
| 0.3 | 1 | 0.4824 | 0.7284 | 0.5394 | 0.8020 | 0.8015 | 0.8767 |
| 0.3 | 2 | 0.4280 | 0.8853 | 0.4089 | 0.8127 | 0.8127 | 0.8820 |
| 1 | 1 | 0.4944 | 0.9932 | 0.3672 | 0.7997 | 0.7997 | 0.8745 |
| 1 | 2 | 0.4404 | 1.1136 | 0.1958 | 0.8073 | 0.8073 | 0.8772 |
