# Milestone 3 Data Handoff

**Owner:** Qingyang Feng  
**Course deadline:** December 7, 2026 (Milestone 3).   

## 1. Version and sample counts
Data preparation code is available at commit `c6d161999d7048ea34c22395451bcdcddf3a964f`. 

The audited JSONL files match the input checksums recorded in `training.json` and `training_dann.json` at [commit `23dceb789f58bbf46983213892672eafac163450`](https://github.com/CKSF/5300CISProj/commit/23dceb789f58bbf46983213892672eafac163450). The published training and evaluation at that commit used the three original metadata features and the 2019–2020 Electronics auxiliary split. Use that commit to reproduce the published results.

| Split | JSONL path under the data directory | Rows |
| --- | --- | ---: |
| Source train | `electronics_2015_2018/train.jsonl` | 24,000 |
| Source dev | `electronics_2015_2018/dev.jsonl` | 3,000 |
| Original DANN auxiliary | `electronics_2019_2020/train.jsonl` | 24,000 |
| In-distribution test | `electronics_2015_2018/test.jsonl` | 3,000 |
| 2021 Electronics test | `shift_electronics_2021/test.jsonl` | 5,000 |
| Books test | `shift_books_2015_2018/test.jsonl` | 5,000 |
| Home & Kitchen test | `shift_home_kitchen_2015_2018/test.jsonl` | 5,000 |
| Beauty & Personal Care test | `shift_beauty_2015_2018/test.jsonl` | 5,000 |
| New 2021 Electronics auxiliary | `dann_auxiliary/shift_electronics_2021.jsonl` | 5,000 |
| New Books auxiliary | `dann_auxiliary/shift_books_2015_2018.jsonl` | 5,000 |
| New Home & Kitchen auxiliary | `dann_auxiliary/shift_home_kitchen_2015_2018.jsonl` | 5,000 |
| New Beauty & Personal Care auxiliary | `dann_auxiliary/shift_beauty_2015_2018.jsonl` | 5,000 |

Robert ran the full expanded build on his Mac using the existing splits and the Amazon Reviews 2023 raw files from Hugging Face. The resulting `data_m3/stats.json` reports 104,000 existing reviews with full coverage for all three enrichment fields (89,000 Electronics and 5,000 each for Books, Home & Kitchen, and Beauty & Personal Care). It also reports 20,000 new unlabeled auxiliary reviews, 5,000 per target domain. The expanded output has not yet been associated with a repository commit. The expanded loader and builder Git blob IDs are `95d53ea0066ad3e52bc68fdb4cc35aafcf735128` (`review_data.py`) and `6dbd473cc80eacf4b3895af1dba430eaacaf546d` (`build_dataset.py`). The audits and examples below use the eight original input files. Fixture counts are excluded from the table.

## 2. Metadata dictionary

| Feature | Calculation and encoding | Missing value handling |
| --- | --- | --- |
| Rating (original) | Scalar from 1 to 5, standardized in the published run | Loader reports an error for missing or invalid ratings |
| Rating (expanded) | Five binary indicators in order 1, 2, 3, 4, 5. Indicators stay 0/1 | Same validation as the original rating |
| Verified purchase | Boolean encoded as 0/1, then standardized | Loader reports an error for missing or invalid values |
| Review length | Natural log of 1 + whitespace-separated word count in the full title and body, then standardized | Empty or absent title/body contributes zero words for that field |
| Digits per word | Count Unicode decimal digits in the full title and body, divide by total word count, then standardize | Zero for empty text |
| Title length | Whitespace-separated title word count, then standardized | Zero for an empty or absent title |
| Body break | 1 if the body contains an HTML `<br>` variant or a newline, otherwise 0, then standardized | Zero for an empty or absent body |
| Review includes images | 1 for a nonempty raw review image list and 0 for an empty list, then standardized | Null if unmatched or if the list is unavailable |
| Product rating count | Natural log of 1 + product `rating_number`, then standardized | Null if unmatched or invalid |
| Deviation from product average | Review rating minus product `average_rating`, then standardized | Null if unmatched or invalid |

The published configuration has 3 columns. The expanded configuration has 10 columns before optional image and snapshot features. All standardization statistics are fitted on **the 24,000 source training reviews only** and reused on dev and test. Optional features with missing values are mapped to the source-train mean, equivalent to 0 after scaling. Enabling an optional feature with zero observed source-train values raises an error.

The source-train positive share was **73.0% at 1 star** and **41.6% at 5 stars**. With the expanded definitions above, single-feature source-train ROC-AUC was **0.699** for digit density, **0.680** for title length, and **0.650** for body breaks. The feedback's 0.743 for digit density was not reproduced with the documented definition and split.

## 3. Feature sources and limits

The first three features come from the existing review JSONL. Digit density, title word count, and paragraph markers use that same text. A body break is a formatting proxy. Literal decimal digits can count parts of model names, versions, and prices. The loader parses `user_id` and the original numeric timestamp from `category:product:user:timestamp`. Neither is part of the feature matrix. Each test row has an evaluation group with rating, verified status, and a title-plus-body word-count interval (0–49, 50–99, 100–199, or 200+). The grouped build was verified against all 23,000 real test rows. The row order and original fields matched exactly across all five files. Regenerate those files with `python build_dataset.py --existing-data data --out data_m3_grouped`.

The builder matches review images using the review ID and joins product fields by category and parent ASIN. The item data is an **Amazon Reviews 2023 snapshot**. Rating counts and product averages can include ratings made after the historical review date. Any result using those fields should be described as a snapshot-based experiment. Snapshot features are opt-in. Build options and feature ordering distinguish this follow-up from the published M3 run.

The new DANN pool uses 2021 Electronics and 2015–2018 Books, Home & Kitchen, and Beauty & Personal Care. The builder excludes all dev/test product IDs and exact normalized title/body matches from the labeled splits. The JSONL output contains title and body only. The loader assigns auxiliary domain label 1 in memory and supplies no helpfulness labels.

[Amazon Reviews 2023 schema](https://amazon-reviews-2023.github.io/)

## 4. Overlap check

Across the original source and auxiliary train files versus dev and the five test files, **all 12 comparisons returned zero shared product IDs, review IDs, and normalized review texts**. In the expanded build, the four product overlap comparisons printed in `stats.json` were also zero (source train/dev, source train/test, source dev/test, and source train/2021 Electronics test). The new text-only auxiliary pool uses the product exclusion enforced by the builder.

## 5. Length audit at 256 tokens

The model input is `title </s> body` (body only for an empty title). The audit counts RoBERTa byte-level BPE tokens before truncation, including the opening and closing special tokens. The positive share is conditional on the review exceeding 256 tokens.

| Split | Total | Over 256 | Over 256 share | Positive among over 256 | Positive share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source train | 24,000 | 2,641 | 11.00% | 2,509 | 95.00% |
| Electronics 2015–2018 test | 3,000 | 331 | 11.03% | 317 | 95.77% |
| Electronics 2021 test | 5,000 | 403 | 8.06% | 386 | 95.78% |
| Books test | 5,000 | 700 | 14.00% | 602 | 86.00% |
| Home & Kitchen test | 5,000 | 245 | 4.90% | 231 | 94.29% |
| Beauty & Personal Care test | 5,000 | 211 | 4.22% | 203 | 96.21% |

Robert verified all six rows locally with the Hugging Face fast tokenizer for `FacebookAI/roberta-base` at revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, using Transformers 4.51.3. The per-split totals, counts over 256 tokens, and positive counts among those reviews matched the offline audit exactly. Reproduce the verified counts with the following command.

```bash
python -m milestone3.audit_token_lengths --data-dir data
```

## 6. Two source-training examples

The examples use raw features prior to standardization, with no account IDs shown. Label 1 means at least three helpful votes. Label 0 means zero helpful votes.

| Field | Example A | Example B |
| --- | --- | --- |
| Input | One Star `</s>` Not working with smart things and I can't get it off of my system... Waste of 50 dollars... | Five Stars `</s>` Despite the fact that this case does not fully accommodate my GT 8.0, it is very well constructed, |
| Rating and one-hot | 1, `[1, 0, 0, 0, 0]` | 5, `[0, 0, 0, 0, 1]` |
| Verified purchase | 1 | 1 |
| Total words and title words | 20 and 2 | 20 and 2 |
| Digits per word | 2 / 20 = 0.10 | 2 / 20 = 0.10 |
| Body break | 0 | 0 |
| Helpful votes and label | 3, **1** | 0, **0** |

## Reproduce the expanded data build

Use the latest `build_dataset.py` that supports `--enrich-metadata` as the source of truth for the expanded metadata. Use its generated `data_m3/` files and `stats.json` to report metadata coverage and verified row counts for the new build.

```bash
python build_dataset.py --existing-data data --out data_m3 \
  --enrich-metadata --aux-per-domain 5000
python -m milestone3.review_data --data-dir data_m3
```

The example requests up to 5,000 auxiliary reviews per domain. The builder records the actual counts and raw-field coverage in `data_m3/stats.json` and preserves the original review order. To use local raw files, pass repeatable `--src Category=/path/reviews.jsonl.gz` and `--meta-src Category=/path/meta.jsonl.gz`. The full raw-data build completed on Robert’s Mac. The script was run as `milestone3/build_dataset_m3.py`, a copy of the expanded builder.

For the updated trainer, call `load_source_data("data_m3", expanded=True, include_images=True)` and `load_auxiliary_train("data_m3", target_domains=True)`. Enable `include_snapshot=True` only if the experiment includes the 2023 snapshot features. Keep the same fitted scaler for dev/test in both runs, and apply the auxiliary batch to domain loss only. The original training script is configured for the published 3-column setup and the 24,000-row original auxiliary file.

