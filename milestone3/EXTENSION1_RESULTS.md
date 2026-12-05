# Milestone 3 Extension 1 Evaluation Results

All predictions are evaluated with `../milestone2/score.py` across the five test splits.

## Comparison Table

| Test Split | M2 RoBERTa (Acc / F1 / AUC) | +Meta No-DANN (Acc / F1 / AUC) | Ext1 +Meta+DANN (Acc / F1 / AUC) | Δ Acc (Ext1 - M2) | Δ Acc (DANN - NoDANN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `electronics_2015_2018` | 0.7997 / 0.7996 / 0.8737 | 0.7990 / 0.7990 / 0.8717 | **0.7973** / 0.7973 / 0.8732 | **-0.0024** | -0.0017 |
| `shift_electronics_2021` | 0.7568 / 0.7568 / 0.8305 | 0.7538 / 0.7538 / 0.8294 | **0.7560** / 0.7560 / 0.8303 | **-0.0008** | +0.0022 |
| `shift_books_2015_2018` | 0.7556 / 0.7541 / 0.8343 | 0.7724 / 0.7721 / 0.8433 | **0.7732** / 0.7732 / 0.8421 | **+0.0176** | +0.0008 |
| `shift_home_kitchen_2015_2018` | 0.7620 / 0.7616 / 0.8386 | 0.7664 / 0.7659 / 0.8413 | **0.7644** / 0.7636 / 0.8431 | **+0.0024** | -0.0020 |
| `shift_beauty_2015_2018` | 0.7356 / 0.7332 / 0.8202 | 0.7464 / 0.7458 / 0.8272 | **0.7458** / 0.7434 / 0.8302 | **+0.0102** | -0.0006 |

## Key Takeaways
1. **Temporal Shift (`shift_electronics_2021`)**: Overall accuracy is virtually unchanged compared to M2 RoBERTa (`-0.0008`), though DANN recovers `+0.0022` over the `+Meta` ablation (`0.7538 -> 0.7560`). Feature-space adversarial alignment alone cannot overcome 2021 label-construction shift (shorter reviews and shorter vote-accumulation windows).
2. **In-Distribution (`electronics_2015_2018`)**: Performance remains stable (`-0.0024` accuracy, `-0.0005` ROC-AUC).
3. **Category Shift (`Books`, `Home & Kitchen`, `Beauty`)**: Consistent accuracy improvements (`+0.0176`, `+0.0024`, `+0.0102`), primarily driven by adding domain-invariant metadata features (`rating`, `verified_purchase`, review length).
