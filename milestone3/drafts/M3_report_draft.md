# Milestone 3 — Extension 1: Exposure Metadata for Fine-Tuned RoBERTa

Tianning Feng, Yang Hu, Zhaowen Gu, Qingyang Feng

> DRAFT. All numbers from `milestone3/eval_outputs/M3_RESULTS.md` (single seed, 42).
> Target length: about 1 page.

## Motivation

In Milestone 2, fine-tuned RoBERTa-base (text only) was the best system on the source test set
(79.97% accuracy) and on Electronics 2021 (75.68%). Under category shift it fell behind TF-IDF +
metadata on Books and Beauty, and on Books it labeled 57.8% of reviews positive in a 50%-positive
test set. A first extension gave RoBERTa the same metadata the TF-IDF model uses (star rating,
verified purchase, length) and added domain-adversarial training (DANN; Ganin et al., 2016). It only
caught up with TF-IDF, did nothing on 2021, and DANN changed nothing.

Our label counts helpful votes, and a review can only collect votes if shoppers see it. How many see
it depends mostly on the product, not on the review text. Danescu-Niculescu-Mizil et al. (2009) also
found that votes depend on how far a review's rating is from the product's average. Extension 1
therefore asks whether **exposure metadata** improves a fully fine-tuned RoBERTa under time and
category shift. The exposure metadata covers how popular the product is, where the review stands
relative to the product consensus, and whether it has images. None of this is visible in the text.

## Method

Every arm fully fine-tunes `roberta-base` with the same script; all encoder and head parameters are
updated. The first-token representation **h** ∈ ℝ⁷⁶⁸ is concatenated with a metadata vector **m**.
The pair goes through a two-layer head: dropout, linear 768+|m| → 768, tanh, dropout, linear → 2.
**m** is standardized with statistics from source training data only. The arms differ only in **m**:

| Arm | Metadata **m** |
|---|---|
| Text only (control) | none |
| + base | star rating, verified purchase, log(1 + word count) |
| + base + images | base + whether the review has images |
| + exposure | base + images + log(1 + product rating count), product average rating, rating − average, \|rating − average\| |
| + base + DANN | base, plus a domain classifier behind a gradient-reversal layer (λ = 0.1; auxiliary domain: unlabeled Electronics 2019–20) |

Settings: AdamW, learning rate 2×10⁻⁵, batch 8, 3 epochs, 10% warmup, 256 tokens, fp16, seed 42.
The new arms ran on one Colab T4, about 21 minutes each; the base and DANN arms ran on an A100. The
checkpoint is chosen by source-dev accuracy, and no test labels are used. Significance comes from a
paired bootstrap over test reviews (10,000 resamples, 95% CI).

## Results

**Table 1.** Test accuracy (%). "Cat. avg" is the mean of the three category-shift sets. In the
exposure row, **bold** marks a significant gain over M2 RoBERTa.

| System | Elec 15–18 | Elec 2021 | Books | Home & Kitchen | Beauty | Cat. avg |
|---|---|---|---|---|---|---|
| TF-IDF + metadata (M2) | 79.47 | 74.72 | 77.18 | 75.92 | 74.60 | 75.90 |
| RoBERTa, text only (M2) | 79.97 | 75.68 | 75.56 | 76.20 | 73.56 | 75.11 |
| RoBERTa, text only (M3 script) | 79.30 | 75.70 | 76.52 | 75.72 | 74.40 | 75.55 |
| + base metadata | 79.90 | 75.38 | 77.24 | 76.64 | 74.64 | 76.17 |
| + base metadata + DANN | 79.73 | 75.60 | 77.32 | 76.44 | 74.58 | 76.11 |
| + base + images | 80.40 | 76.06 | 76.00 | 76.28 | 74.46 | 75.58 |
| **+ exposure metadata** | 80.23 | **77.00** | **76.64** | **77.34** | **74.90** | **76.29** |

**Table 2.** Accuracy change (points) of RoBERTa + exposure, with 95% CI; * means the CI excludes 0.

| vs. | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| RoBERTa text (M2) | +0.27 [−0.70, +1.23] | +1.32 [+0.50, +2.14]* | +1.08 [+0.28, +1.88]* | +1.14 [+0.30, +2.00]* | +1.34 [+0.50, +2.14]* |
| TF-IDF + metadata (M2) | +0.77 [−0.30, +1.87] | +2.28 [+1.28, +3.26]* | −0.54 [−1.56, +0.46] | +1.42 [+0.38, +2.42]* | +0.30 [−0.68, +1.28] |
| Text only, same script | +0.93 [+0.00, +1.87] | +1.30 [+0.48, +2.12]* | +0.12 [−0.68, +0.92] | +1.62 [+0.78, +2.46]* | +0.50 [−0.28, +1.28] |

### Did it work?

**Yes, under shift.**
- **Against the M2 baseline.** RoBERTa + exposure beats M2 RoBERTa significantly on all four
  shifted test sets, by 1.1–1.3 points. It is also the only extension that improves Electronics
  2021, where base metadata and DANN did nothing.
- **Against the best M2 system per split.** It beats TF-IDF + metadata significantly on 2021
  (+2.28) and Home & Kitchen (+1.42). It ties TF-IDF on Books and Beauty, and ties M2 RoBERTa on the
  source test set (+0.27, n.s.).
- **Ranking (ROC-AUC).** It has the highest AUC of all systems on four of five splits, for example
  2021: 0.848 vs. 0.831 for M2 RoBERTa.

**Which features carry the gain.**
- **Images add nothing measurable under shift.** The base + images arm is not significantly better
  than the same-script text control on any shifted set.
- **The product-level fields carry the gain.** Exposure vs. base metadata is +1.62 [+0.76, +2.46] on
  2021.

This fits the exposure explanation. 2021 reviews have had less time to collect votes, so knowing
how much traffic a product gets matters most there.

**DANN.** DANN had no significant effect on any split (|Δ| ≤ 0.22). Its domain loss stayed at
ln 2 from epoch 2, so the discriminator never separated the two domains.

**Caveats.**
1. **Snapshot timing.** Rating count and average rating are taken from the 2023 dump, so they include
   ratings posted after the review. They describe the product, not the review, and do not use
   helpful votes. For ranking reviews that already exist, a platform has these values at scoring
   time. For predicting helpfulness at posting time, our numbers are optimistic.
2. **Setup variance.** The same-script text control differs significantly from M2 RoBERTa on Books
   (+0.96) and Beauty (+0.84). Batch size, head and seed differences alone move accuracy by about
   1 point. Part of the earlier "base metadata fixes Books" result is that variance, and only the 2021
   and Home & Kitchen gains survive against the same-script control.
3. **One seed.** All results come from a single seed.

## Next steps

- Rerun the exposure and text-only arms with 2 more seeds and report mean ± sd.
- Recompute rating count and average rating using only ratings dated before each review. This
  removes the snapshot-timing caveat.
- Extension 2 (final report) returns to the time-shift question. We train on 2012–14, 2015–18 and
  2019–20 Electronics with equal sizes and test all three on 2021. This tests whether the 2021 drop is
  language change or shorter vote-accumulation time, which the exposure result already points to.

## References

Danescu-Niculescu-Mizil, C., Kossinets, G., Kleinberg, J., & Lee, L. (2009). How opinions are
received by online communities: A case study on Amazon.com helpfulness votes. *WWW 2009*, 141–150.

Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., &
Lempitsky, V. (2016). Domain-adversarial training of neural networks. *JMLR*, 17(59), 1–35.

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging language and items for
retrieval and recommendation. arXiv:2403.03952.

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., &
Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
