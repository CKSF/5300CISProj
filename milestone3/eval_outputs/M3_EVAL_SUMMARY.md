# Milestone 3 Evaluation Report (Commit `23dceb7`)

## 1. Main Results Table (Accuracy / Macro-F1 / ROC-AUC)

| System | electronics_2015_2018 | shift_electronics_2021 | shift_books_2015_2018 | shift_home_kitchen_2015_2018 | shift_beauty_2015_2018 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Word-Count Baseline** | 0.7647 / 0.7647 / 0.8435 | 0.7404 / 0.7403 / 0.8129 | 0.7638 / 0.7636 / 0.8244 | 0.7492 / 0.7485 / 0.8232 | 0.7438 / 0.7429 / 0.8207 |
| **TF-IDF + Metadata** | 0.7947 / 0.7947 / 0.8681 | 0.7472 / 0.7470 / 0.8257 | 0.7718 / 0.7718 / 0.8405 | 0.7592 / 0.7578 / 0.8406 | 0.7460 / 0.7443 / 0.8327 |
| **M2 RoBERTa (Text-only)** | 0.7997 / 0.7996 / 0.8737 | 0.7568 / 0.7568 / 0.8305 | 0.7556 / 0.7541 / 0.8343 | 0.7620 / 0.7616 / 0.8386 | 0.7356 / 0.7332 / 0.8202 |
| **M3 +Meta RoBERTa** | 0.7990 / 0.7990 / 0.8717 | 0.7538 / 0.7538 / 0.8294 | 0.7724 / 0.7721 / 0.8433 | 0.7664 / 0.7659 / 0.8413 | 0.7464 / 0.7458 / 0.8272 |
| **M3 +Meta+DANN (Ext 1)** | 0.7973 / 0.7973 / 0.8732 | 0.7560 / 0.7560 / 0.8303 | 0.7732 / 0.7732 / 0.8421 | 0.7644 / 0.7636 / 0.8431 | 0.7458 / 0.7434 / 0.8302 |

## 2. Key Pairwise Comparisons (Paired Bootstrap 95% CI, N=10,000)

| Comparison | electronics_2015_2018 | shift_electronics_2021 | shift_books_2015_2018 | shift_home_kitchen_2015_2018 | shift_beauty_2015_2018 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| +Meta vs. M2 RoBERTa (Text-only) | -0.0007 [-0.0093, +0.0083] **(ns)** | -0.0030 [-0.0106, +0.0046] **(ns)** | +0.0168 [+0.0092, +0.0244] ***** | +0.0044 [-0.0036, +0.0122] **(ns)** | +0.0108 [+0.0022, +0.0194] ***** |
| +Meta+DANN vs. +Meta | -0.0017 [-0.0080, +0.0050] **(ns)** | +0.0022 [-0.0038, +0.0082] **(ns)** | +0.0008 [-0.0050, +0.0068] **(ns)** | -0.0020 [-0.0076, +0.0038] **(ns)** | -0.0006 [-0.0076, +0.0066] **(ns)** |
| +Meta+DANN vs. TF-IDF + Metadata | +0.0027 [-0.0070, +0.0127] **(ns)** | +0.0088 [+0.0000, +0.0176] **(ns)** | +0.0014 [-0.0070, +0.0098] **(ns)** | +0.0052 [-0.0036, +0.0140] **(ns)** | -0.0002 [-0.0086, +0.0084] **(ns)** |
| +Meta RoBERTa vs. TF-IDF + Metadata | +0.0043 [-0.0057, +0.0147] **(ns)** | +0.0066 [-0.0022, +0.0154] **(ns)** | +0.0006 [-0.0082, +0.0092] **(ns)** | +0.0072 [-0.0014, +0.0158] **(ns)** | +0.0004 [-0.0084, +0.0092] **(ns)** |

## 3. Positive Prediction Rate (%) & Temperature Scaling Calibration

| System | electronics_2015_2018 | shift_electronics_2021 | shift_books_2015_2018 | shift_home_kitchen_2015_2018 | shift_beauty_2015_2018 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Word-Count Baseline** | Pos: 50.5% (Dev pred missing for TS) | Pos: 47.6% (Dev pred missing for TS) | Pos: 52.5% (Dev pred missing for TS) | Pos: 44.8% (Dev pred missing for TS) | Pos: 44.2% (Dev pred missing for TS) |
| **TF-IDF + Metadata** | Pos: 49.5% (Dev pred missing for TS) | Pos: 47.4% (Dev pred missing for TS) | Pos: 50.5% (Dev pred missing for TS) | Pos: 42.4% (Dev pred missing for TS) | Pos: 41.8% (Dev pred missing for TS) |
| **M2 RoBERTa (Text-only)** | Pos: 48.6% (Dev pred missing for TS) | Pos: 49.1% (Dev pred missing for TS) | Pos: 57.8% (Dev pred missing for TS) | Pos: 45.9% (Dev pred missing for TS) | Pos: 40.6% (Dev pred missing for TS) |
| **M3 +Meta RoBERTa** | Pos: 50.2% (Dev pred missing for TS) | Pos: 50.2% (Dev pred missing for TS) | Pos: 53.7% (Dev pred missing for TS) | Pos: 45.2% (Dev pred missing for TS) | Pos: 45.3% (Dev pred missing for TS) |
| **M3 +Meta+DANN (Ext 1)** | Pos: 49.7% (Dev pred missing for TS) | Pos: 49.2% (Dev pred missing for TS) | Pos: 51.1% (Dev pred missing for TS) | Pos: 44.1% (Dev pred missing for TS) | Pos: 40.3% (Dev pred missing for TS) |

## 4. Slice-Level Accuracy Analysis

| Slice | N | Word-Count Baseline | TF-IDF + Metadata | M2 RoBERTa (Text-only) | M3 +Meta RoBERTa | M3 +Meta+DANN (Ext 1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Length: <= 64 subwords (~<=50w) | 13204 | 0.7228 | 0.7424 | 0.7367 | 0.7398 | 0.7421 |
| Length: 65 - 256 subwords | 7894 | 0.7591 | 0.7548 | 0.7573 | 0.7702 | 0.7659 |
| Length: > 256 subwords (Truncated in RoBERTa) | 1902 | 0.9169 | 0.9169 | 0.9169 | 0.9169 | 0.9169 |
| Rating: 1 - 2 Stars (Negative) | 4355 | 0.6868 | 0.7398 | 0.7417 | 0.7424 | 0.7403 |
| Rating: 3 Stars (Neutral) | 1716 | 0.7500 | 0.7442 | 0.7675 | 0.7692 | 0.7663 |
| Rating: 4 - 5 Stars (Positive) | 16929 | 0.7680 | 0.7683 | 0.7621 | 0.7702 | 0.7709 |
| Verified Purchase: True | 20432 | 0.7594 | 0.7675 | 0.7656 | 0.7711 | 0.7708 |
| Verified Purchase: False | 2568 | 0.6865 | 0.7099 | 0.7037 | 0.7153 | 0.7169 |
