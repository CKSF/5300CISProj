# Milestone 3 — Extension 1: Fusing Fine-Tuned RoBERTa with Review and Exposure Metadata

Tianning Feng, Yang Hu, Zhaowen Gu, Qingyang Feng · Mentor: Yihao Li

**Extension.** In M2, fine-tuned RoBERTa (text only) lost to TF-IDF + metadata under category shift.
Our label counts helpful votes, and a review only gets votes if shoppers see it. We therefore give
the model *review-level* metadata (star rating, verified purchase, log length, has images) and
*exposure* metadata (log product rating count, product average rating, rating − average,
and its absolute value; Danescu-Niculescu-Mizil et al., 2009). We compare three fusion strategies:
- **Early fusion:** [h; m] → 2-layer head.
- **Wide & deep:** early fusion plus a linear m → logit path, with the heads at lr 1e-3.
- **Late fusion:** logistic regression on [logit of the text-only RoBERTa; m], fit on source dev with 5-fold CV.

RoBERTa-base is always fully fine-tuned (lr 2e-5, 3 epochs, one T4, seed 42). We also tried
domain-adversarial training (DANN). All differences are tested with a paired bootstrap
(10k resamples, 95% CI).

| Accuracy (%) | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| RoBERTa text only (M2) | 79.97 | 75.68 | 75.56 | 76.20 | 73.56 |
| TF-IDF + metadata (M2) | 79.47 | 74.72 | 77.18 | 75.92 | 74.60 |
| Early fusion, exposure | 80.23 | 77.00* | 76.64* | 77.34* | 74.90* |
| Wide & deep, exposure | 81.43* | 78.00* | 76.76* | 78.66* | 76.00* |
| Late fusion, review-level only | 80.73 | 76.74* | 77.94* | 79.28* | 76.48* |
| **Late fusion, exposure** | **82.33*** | **78.20*** | **77.86*** | **79.46*** | **76.66*** |
| Metadata-only LR (8 feats, no text) | 80.87 | 77.86* | 77.88* | 79.26* | 77.14* |

Asterisk: 95% CI of the difference vs. M2 RoBERTa excludes 0 (paired bootstrap).

**Did it work? Yes.**
- **Main result.** Late fusion with exposure metadata beats M2 RoBERTa on **all five test sets**,
  by +2.3 to +3.3 points. Every CI lower bound is ≥ +1.37, about three times the ~1-point change
  caused by setup alone. It also beats M2 TF-IDF on 4/5 splits.
- **No later information needed.** Fusing the same RoBERTa with only the review-level features,
  which exist when the review is posted, is still significant against that same model on all five
  splits (+1.0 to +3.6).
- **Early fusion and DANN.** Early fusion left the 8 metadata dimensions nearly unused next to 768
  text dimensions: it is significantly worse than a metadata-only LR on three category sets.
  Wide & deep repairs most of this end-to-end. DANN changed nothing (|Δ| ≤ 0.22).

**What it tells us.**
- **Text helps only within Electronics.** Over the same metadata alone, text adds +1.3 points on
  the source and 2021 sets, both significant. On new categories it adds nothing measurable
  (+0.2, n.s.).
- **What transfers across categories is the metadata, not RoBERTa's Electronics-specific text
  knowledge.**
- **Exposure features.** Many product ratings mean fewer votes per review (LR weight −0.60), and
  disagreeing with the product average means more (+0.59).

**Caveats.** Product statistics are 2023 snapshots (the review-level variant avoids them). The
combiner is fit on the dev set used for checkpoint selection (≤ 9 weights). All runs use one seed.
Code and commands: `milestone3/README.md`.
