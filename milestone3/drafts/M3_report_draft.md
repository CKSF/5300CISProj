# Milestone 3 — Extension 1: Fusing a Fine-Tuned RoBERTa with Review and Exposure Metadata

Tianning Feng, Yang Hu, Zhaowen Gu, Qingyang Feng

> DRAFT. All numbers from `milestone3/eval_outputs/M3_RESULTS.md` (branch `m3-fusion`; RoBERTa
> seed 42). Target length: about 1 page plus tables.

## Motivation

In Milestone 2, fine-tuned RoBERTa-base (text only) was the best system on the source test set
(79.97%) and on Electronics 2021 (75.68%). Under category shift it lost to TF-IDF + metadata on
Books and Beauty, and on Books it labeled 57.8% of reviews positive in a 50%-positive test set. Our
first extension concatenated star rating, verified purchase and length to RoBERTa's representation
and added domain-adversarial training (DANN; Ganin et al., 2016). Gains were small (≤ 1.7 points),
significant on only two splits, and never beat TF-IDF.

Two observations changed the plan.

1. **Votes need viewers.** Our label counts helpful votes, and a review only collects votes if
   shoppers see it. That depends on the product: how many people rate it, and whether the review
   disagrees with the product consensus (Danescu-Niculescu-Mizil et al., 2009).
2. **The model ignored the metadata.** A logistic regression on 8 metadata features, with no text at
   all, beat that RoBERTa + metadata model on every split. The fine-tuned model was not using the
   metadata it was given.

Extension 1 therefore asks two questions. How should a fully fine-tuned RoBERTa be combined with
review and exposure metadata? And once it is, how much does the text still add under shift?

## Method

**Encoder.** All RoBERTa models fully fine-tune `roberta-base`, updating every encoder and head
parameter. Settings: AdamW, lr 2×10⁻⁵, batch 8, 3 epochs, 10% warmup, 256 tokens, fp16, one
Colab T4 (~21 min per run). The checkpoint is selected by source-dev accuracy.

**Metadata.** All features are standardized on source train.
- *Review-level (4):* star rating, verified purchase, log(1 + word count), has images.
- *Exposure (8):* the review-level features plus product rating count (log), product average
  rating, rating − average, and |rating − average|.

**Fusion.**
- *Early fusion (concat).* [**h**; **m**] → 2-layer head, where **h** is RoBERTa's first-token
  state. This was the first-attempt design, optionally with DANN (λ = 0.1; auxiliary domain:
  unlabeled 2019–20 Electronics).
- *Wide & deep.* Early fusion plus a linear **m** → logit path. The heads train at lr 10⁻³, so
  the metadata weights can actually be learned within 3 epochs.
- *Late fusion.* A logistic regression on [logit of the text-only RoBERTa score; **m**] (5 or
  9 weights), fit on source dev with 5-fold CV for regularization. No test labels are used.

**Baselines.** Metadata-only LR and TF-IDF + metadata LR, both fit on source train.

**Significance.** Paired bootstrap over test reviews (10,000 resamples), 95% CI.

## Results

**Table 1.** Test accuracy (%). Cat. avg = mean of Books, Home & Kitchen and Beauty.

| System | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty | Cat. avg |
|---|---|---|---|---|---|---|
| TF-IDF + base metadata (M2) | 79.47 | 74.72 | 77.18 | 75.92 | 74.60 | 75.90 |
| RoBERTa text only (M2) | 79.97 | 75.68 | 75.56 | 76.20 | 73.56 | 75.11 |
| RoBERTa text only (M3 script) | 79.30 | 75.70 | 76.52 | 75.72 | 74.40 | 75.55 |
| Early fusion, base metadata | 79.90 | 75.38 | 77.24 | 76.64 | 74.64 | 76.17 |
| Early fusion, base + DANN | 79.73 | 75.60 | 77.32 | 76.44 | 74.58 | 76.11 |
| Early fusion, exposure | 80.23 | 77.00 | 76.64 | 77.34 | 74.90 | 76.29 |
| Wide & deep, exposure | 81.43 | 78.00 | 76.76 | 78.66 | 76.00 | 77.14 |
| **Late fusion, review-level (4)** | 80.73 | 76.74 | **77.94** | 79.28 | 76.48 | 77.90 |
| **Late fusion, exposure (8)** | **82.33** | **78.20** | 77.86 | **79.46** | 76.66 | **77.99** |
| Metadata-only LR, review-level (4) | 79.43 | 75.36 | 77.66 | 79.12 | 76.20 | 77.66 |
| Metadata-only LR, exposure (8) | 80.87 | 77.86 | 77.88 | 79.26 | **77.14** | 78.09 |
| TF-IDF + exposure LR | 82.30 | 78.20 | 77.60 | 79.08 | 77.20 | 77.96 |

**Table 2.** Accuracy differences (points), 95% CI; * means the CI excludes 0.

| Comparison | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| (a) Late, review-level − same RoBERTa alone | +1.43* | +1.04* | +1.42* | +3.56* | +2.08* |
| (b) Late, exposure − M2 RoBERTa | +2.37* | +2.52* | +2.30* | +3.26* | +3.10* |
| (c) Late, exposure − M2 TF-IDF | +2.87* | +3.48* | +0.68 | +3.54* | +2.06* |
| (d) Wide & deep − M2 RoBERTa | +1.47* | +2.32* | +1.20* | +2.46* | +2.44* |
| (e) Late, review-level − metadata-only, review-level | +1.30* | +1.38* | +0.28 | +0.16 | +0.28 |
| (f) Late, exposure − late, review-level | +1.60* | +1.46* | −0.08 | +0.18 | +0.18 |

CIs for (a): [+0.73, +2.10], [+0.40, +1.70], [+0.90, +1.94], [+2.94, +4.20], [+1.52, +2.66].
CIs for (b): lower bounds +1.37 to +2.32.

### Did it work?

**Yes.**
- **Same model, only fusion added (row a).** Late fusion of the fine-tuned RoBERTa with only the
  4 review-level features significantly beats the same RoBERTa alone on **all five** test sets
  (+1.0 to +3.6). These features are known when the review is posted, so this result does not
  depend on any later information.
- **Against the M2 baseline (row b).** With exposure features, late fusion beats M2 RoBERTa by
  **+2.3 to +3.3 points on every split**, with every CI lower bound above +1.3. That is about three
  times the ~1-point difference we see from setup alone (row "M3 script" vs. M2).
- **Against TF-IDF (row c).** It beats M2 TF-IDF on 4 of 5 splits.
- **Over-prediction.** The Books positive-prediction rate falls from 57.8% to 52.5%.

**Early fusion was the problem.** Concatenating 8 metadata dimensions to a 768-dimensional
representation, at the encoder's learning rate, left the metadata almost unused: early fusion with
exposure features is significantly *worse* than metadata-only LR on Books, Home & Kitchen and
Beauty. Wide & deep fixes most of this. It beats M2 RoBERTa on all five splits (row d) and is the
best end-to-end model, but it still trails late fusion. DANN had no effect on any split
(|Δ| ≤ 0.22); its domain loss sat at ln 2.

**Where the text helps.**
- **In Electronics, text adds information.** In the source category, at the same and a later time,
  late fusion beats the same metadata alone (row e: +1.3, +1.4).
- **In new categories, it adds nothing.** On Books, Home & Kitchen and Beauty, the text adds
  nothing measurable over metadata (+0.2 to +0.3, n.s.).

So what transfers to a new category is the metadata, not what RoBERTa learned from Electronics
text. This is the clearest answer so far to our project question of where a fine-tuned classifier
fails.

**What the exposure features add.**
- **They only help in Electronics.** Product rating count and the rating–average deviation help
  only there (row f: +1.6 source, +1.5 on 2021).
- **The model learned the opposite of "popular products get more votes".** In the
  metadata-only LR, log rating count has a negative weight (−0.60) and |rating − average| a
  positive one (+0.59). On a popular product a review competes with many others, and reviews that
  disagree with the consensus get more votes.

**Caveats.**
1. **Snapshot timing.** Rating count and average rating come from the 2023 dump, after the review
   was posted. Rows (a) and (e) avoid these fields and support the same conclusions.
2. **Combiner fitting.** The late-fusion combiner is fit on the dev set that also selected the
   RoBERTa checkpoint. It has at most 9 weights and is regularized by cross-validation.
3. **One seed.** All RoBERTa runs use a single seed.

## Next steps

- Two more seeds for text-only RoBERTa, late fusion and wide & deep.
- Product statistics computed only from ratings dated before each review.
- Extension 2 (final report): train on 2012–14, 2015–18 and 2019–20 Electronics and test on 2021.
  This asks whether the time drop comes from language change or from vote exposure.

## References

Danescu-Niculescu-Mizil, C., Kossinets, G., Kleinberg, J., & Lee, L. (2009). How opinions are
received by online communities: A case study on Amazon.com helpfulness votes. *WWW 2009*, 141–150.

Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., &
Lempitsky, V. (2016). Domain-adversarial training of neural networks. *JMLR*, 17(59), 1–35.

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging language and items for
retrieval and recommendation. arXiv:2403.03952.

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., &
Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
