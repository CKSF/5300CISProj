# Milestone 3 Extension 1 data handoff

The comparison uses two full fine-tunes of RoBERTa. Both models receive the same review text and metadata and update the entire encoder and helpfulness head. The domain-adversarial run also uses the 2019–2020 Electronics auxiliary split for the domain loss.

## Inputs

All paths are relative to the repository root.

| Role | JSONL file | Reviews | Labels provided to the model |
| --- | --- | ---: | --- |
| Source training | `data/electronics_2015_2018/train.jsonl` | 24,000 | Helpfulness and source domain `0` |
| Source development | `data/electronics_2015_2018/dev.jsonl` | 3,000 | Helpfulness for checkpoint selection |
| Auxiliary training | `data/electronics_2019_2020/train.jsonl` | 24,000 | Auxiliary domain `1` |
| In-distribution test | `data/electronics_2015_2018/test.jsonl` | 3,000 | None during inference |
| Time-shift test | `data/shift_electronics_2021/test.jsonl` | 5,000 | None during inference |
| Books test | `data/shift_books_2015_2018/test.jsonl` | 5,000 | None during inference |
| Home & Kitchen test | `data/shift_home_kitchen_2015_2018/test.jsonl` | 5,000 | None during inference |
| Beauty & Personal Care test | `data/shift_beauty_2015_2018/test.jsonl` | 5,000 | None during inference |

Source helpfulness labels retain the M2 definition. Class `1` means at least three helpful votes and class `0` means zero. The auxiliary loader returns `labels=None` even though the original auxiliary JSONL has a label column. The test loader also returns `labels=None`. `milestone2/score.py` can still use the original test JSONL as its gold file.

## Use in the training code

Place `review_data.py` in `milestone3/`. The loader uses NumPy and scikit-learn, which are already dependencies of the M2 baseline. Run the following from the repository root or import the functions into the M3 training script.

```python
from pathlib import Path

from milestone3.review_data import (
    TEST_SPLITS,
    load_auxiliary_train,
    load_source_data,
    load_test_split,
)

data_dir = Path("data")
train, dev, metadata_scaler = load_source_data(data_dir)

# Use this split for the domain-adversarial run.
auxiliary = load_auxiliary_train(data_dir, metadata_scaler)

for name in TEST_SPLITS:
    test = load_test_split(data_dir, name, metadata_scaler)
    print(name, len(test), test.metadata.shape)
```

Each `ReviewSplit` exposes `texts`, `review_ids`, `metadata`, `labels` and `domain_labels`. Text uses M2's `title </s> body` formatting. Metadata is a `float32` array with one row per review and three columns in this order:

1. Star rating.
2. Verified purchase encoded as `0` or `1`.
3. `log(1 + word count)`, where the word count is the number of whitespace-delimited words in the full title and body before tokenization.

The loader fits `StandardScaler` on source training metadata alone and uses it for all other splits. Reuse the returned scaler for both runs and for inference. A separate inference process can recover the same scaler by loading the same source training data. The loader reports the file and line if rating or verified-purchase data does not match the repository schema.

For training, pass the metadata row to the helpfulness head together with the encoded text representation. Compute helpfulness loss on labeled source reviews and domain loss on source and auxiliary reviews. The domain head receives the text representation. In evaluation, keep the original zero-based row index as `row_id` and use `review_ids[row_id]` if writing the optional `id` field. The loader preserves JSONL order, including for the five test splits.

## Data checks

Reproduce the audit from the repository root:

```bash
python -m milestone3.review_data --data-dir data
```

The audit covered all **74,000 reviews** in the eight files above. All star ratings and verified-purchase values were present and valid, and all reviews had nonempty combined text. Both training splits were compared independently with source dev and each of the five test splits. All 12 comparisons had **zero shared product IDs, zero shared review IDs and zero shared normalized title-and-body strings**. Text normalization lowercases and collapses whitespace, following the dataset builder.

The audited data snapshot is commit `738a000007eca32be598a0737c39099496c1e4f8`. The feature definition follows the [M2 report](https://docs.google.com/document/d/1trh6uCrfT1c2g7qSww4ZDCVsQJ3lX42V45LDUXg-D1w/edit) and [M2 baseline code](https://github.com/CKSF/5300CISProj/blob/738a000007eca32be598a0737c39099496c1e4f8/milestone2/simple-baseline.py).
