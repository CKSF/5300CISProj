# M3 Draft Presentation — Slide Script with Speaker Notes

Target: about 7 minutes, 12 slides (~35 s each). Paste each slide into a Google Slides template
(any clean built-in theme, e.g. "Simple Light", or a free academic template). **[TBD]** marks
items still to confirm. Numbers: `milestone3/eval_outputs/M3_RESULTS.md` (single seed 42).

---

## Slide 1 — Title

**On slide**
- Where Does a Fine-Tuned Classifier Fail? Review-Helpfulness Prediction Under Time and Category Shift
- Tianning Feng, Yang Hu, Zhaowen Gu, Qingyang Feng · CIS 5300 · Mentor: Yihao Li (TA)

**Speaker notes**
Hi, we are Tianning, Yang, Zhaowen and Qingyang. Our project asks what happens to a fine-tuned text classifier when the reviews
it sees come from a later year or from a different product category than the ones it was trained on.

---

## Slide 2 — An example

**On slide** (two cards side by side, real training examples)
- ⭐ 1 star · "One Star — Not working with smart things and I can't get it off of my system… Waste of 50 dollars…" → **3 helpful votes → label 1**
- ⭐⭐⭐⭐⭐ 5 stars · "Five Stars — Despite the fact that this case does not fully accommodate my GT 8.0, it is very well constructed…" → **0 helpful votes → label 0**
- Question: can a model tell, from the review alone, which one shoppers will find helpful?

**Speaker notes**
Here are two real reviews from our training data, same length, same number of digits. The angry
one-star review got three helpful votes; the five-star one got none. Platforms rank reviews by
predicted helpfulness, so they need a model that does this, and keeps doing it on new products
and new years.

---

## Slide 3 — Task definition

**On slide**
- Input x: review title + body (+ review/product metadata in Extension 1)
- Output y ∈ {0, 1}: 1 = at least 3 helpful votes, 0 = zero votes (1–2 votes dropped)
- Train on Electronics 2015–2018; test on
  - same distribution, a later year (Electronics 2021), other categories (Books, Home & Kitchen, Beauty)
- Measure: performance drop from source test to shifted test

**Speaker notes**
Formally it is binary text classification. The label is built from vote counts because the 2023
Amazon data has no total-vote count, so this is a popularity proxy, not a helpfulness ratio. We
train on one source and evaluate on three kinds of test set, and the quantity we care about is the
drop.

---

## Slide 4 — Why this is interesting / link to the class

**On slide**
- Models are usually tested on a random split of the same data; deployment is not like that
- Helpfulness depends on category ("battery died" vs. "great read") and on time
- Trap: votes accumulate over time → a newer review has had less time to reach 3 votes
- Class topics: fine-tuning pretrained transformers, text classification, evaluation design
- What we learned: how the label is made (votes need viewers) matters as much as the model

**Speaker notes**
We liked this topic because a held-out split overstates how well a model works. There is also a
trap: a 2021 review has had less time to collect votes than a 2016 one, so a drop on 2021 is not
automatically "language changed". That connects to what we covered on fine-tuning and on careful
evaluation.

---

## Slide 5 — Data

**On slide**
- Amazon Reviews 2023 (Hou et al., 2024); every split exactly 50% positive
- Split by product (80/10/10), no product or duplicate text shared across splits

| Set | Role | Train / Dev / Test |
|---|---|---|
| Electronics 2015–18 | source | 24,000 / 3,000 / 3,000 |
| Electronics 2012–14, 2019–20 | other training windows | 24,000 / 3,000 / – |
| Electronics 2021 | time shift | – / – / 5,000 |
| Books, Home & Kitchen, Beauty 2015–18 | category shift | – / – / 5,000 each |

**Speaker notes**
We built the dataset ourselves from Amazon Reviews 2023. Positives and negatives are balanced in
every year, so chance is 50%. Splits are by product, so the model never sees a test product in
training. The category-shift sets come from the same years as training, which separates category
from time.

---

## Slide 6 — Evaluation

**On slide**
- Accuracy (primary): balanced test sets → 50% = chance, comparable across sets
- Macro-F1: average of per-class F1; punishes predicting one class
- ROC-AUC = P(score of a random positive > score of a random negative)
  - threshold-free: separates "ranks badly" from "threshold in the wrong place"
- Paired bootstrap 95% CIs for every comparison

**Speaker notes**
Accuracy is our headline metric because every set is balanced. AUC may be less familiar: pick one
helpful and one unhelpful review at random; AUC is the chance the model scores the helpful one
higher. That matters for us because under shift a model can still rank well but put its threshold
in the wrong place.

---

## Slide 7 — Prior work

**On slide**
- Kim et al. (2006): SVM regression; length, unigrams and star rating are the best features
- Chen et al. (2018): Electronics → other categories loses accuracy vs. in-category training
- Luu et al. (2022): temporal misalignment; fixed test year, equal-size training windows; reviews degrade slowly
- Liu et al. (2007): early-bird bias in helpfulness votes
- Danescu-Niculescu-Mizil et al. (2009): votes depend on rating vs. product average
- Ganin et al. (2016): domain-adversarial training (tried in our first attempt)

**Speaker notes**
Kim et al. gave us the feature baseline. Chen et al. showed category transfer hurts. Luu et al.
gave us the design for the time experiment and found reviews drift slowly, so a big 2021 drop
needs another explanation, for example Liu et al.'s early-bird bias. Danescu-Niculescu-Mizil et al.
showed votes depend on where a review stands relative to the product average, which motivates our
extension.

---

## Slide 8 — Baselines (Milestone 2)

**On slide** — test accuracy (%)

| System | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| All-zero | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| Word count ≥ 43 | 76.5 | 74.0 | 76.4 | 74.9 | 74.4 |
| TF-IDF + metadata (LR) | 79.5 | 74.7 | 77.2 | 75.9 | 74.6 |
| RoBERTa-base, fine-tuned | **80.0** | **75.7** | 75.6 | **76.2** | 73.6 |

**Speaker notes**
The simplest baseline gets 50%. A single rule, "long reviews are helpful", already reaches 76.5%,
which tells you how much of this task is length. Fine-tuned RoBERTa is best on the source and on
2021, dropping about 4 points over time, but on Books and Beauty it loses to TF-IDF plus metadata.

---

## Slide 9 — What went wrong first

**On slide**
- First try: RoBERTa + rating/verified/length (+ DANN) → ≤ 1.7 pts, significant on 2 of 5 splits, never beats TF-IDF
- Votes need viewers → add exposure metadata (product #ratings, rating vs. product average, images)
- Still weak — and a logistic regression on the 8 metadata features alone, **no text**, beat our fine-tuned model on every split
- → The model was not using the metadata. Fix the fusion, not the features.

**Speaker notes**
Our first extension gave RoBERTa the metadata TF-IDF had, and the gains were small. Adding exposure
metadata helped a bit, but then we ran the obvious check: a logistic regression on just eight
metadata numbers, no text, beat our fine-tuned model everywhere. So the information was there and
the model ignored it.

---

## Slide 10 — Extension 1: three ways to fuse

**On slide** (three small diagrams)
- Early fusion: [h ; m] → 2-layer head (first attempt)
- Wide & deep: early fusion + linear m → logit, heads at lr 1e-3
- Late fusion: fine-tuned text RoBERTa → logit; LR on [logit ; m], fit on source dev (≤ 9 weights)
- m = review-level (rating, verified, length, images) or + exposure (product #ratings, avg rating, rating − avg, |rating − avg|)
- RoBERTa always fully fine-tuned; seed 42, 1× T4; paired bootstrap 95% CIs

**Speaker notes**
Eight numbers next to a 768-dimensional vector, trained at the encoder's tiny learning rate, get
drowned out. Wide and deep adds a direct linear path from the metadata to the output. Late fusion
keeps the fine-tuned text model as is and learns a small logistic regression on its score plus the
metadata, on the development set.

---

## Slide 11 — Results

**On slide** — accuracy (%)

| System | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| TF-IDF + metadata (M2) | 79.5 | 74.7 | 77.2 | 75.9 | 74.6 |
| RoBERTa text (M2) | 80.0 | 75.7 | 75.6 | 76.2 | 73.6 |
| Early fusion, exposure | 80.2 | 77.0 | 76.6 | 77.3 | 74.9 |
| Wide & deep, exposure | 81.4 | 78.0 | 76.8 | 78.7 | 76.0 |
| **Late fusion, exposure** | **82.3** | **78.2** | **77.9** | **79.5** | **76.7** |
| Metadata only (LR, 8) | 80.9 | 77.9 | 77.9 | 79.3 | 77.1 |

- Late fusion vs. M2 RoBERTa: **+2.3 to +3.3 on all 5 splits**, every CI lower bound > +1.3
- Leak-free check: same RoBERTa + only review-level features → +1.0 to +3.6, significant on all 5
- Wide & deep (end-to-end) also significant on all 5 vs. M2

**Speaker notes**
Late fusion beats the Milestone 2 RoBERTa by two to three points on every test set, far beyond the
one-point noise we see from setup changes. The same holds without any product statistics: adding
just four review-level features to the same model is significant everywhere. Wide and deep, the
end-to-end version, is also significant everywhere but a bit behind.

---

## Slide 12 — What it tells us

**On slide**
- In Electronics (source, 2021) text adds +1.3 over metadata alone; in new categories: +0.2, n.s.
  → what transfers across categories is the metadata, not what RoBERTa learned from Electronics text
- Exposure: many ratings → *fewer* votes per review (weight −0.6); disagreeing with the average → more (+0.6)
- Caveats: product stats are 2023 snapshots (leak-free variant agrees); combiner fit on dev; one seed
- Next: 3 seeds; Extension 2 — train on 2012–14 / 2015–18 / 2019–20, test 2021: language change or vote exposure?

**Speaker notes**
The interesting part is where the text still helps. Within Electronics it adds over a point beyond
the metadata; in new categories it adds nothing measurable. That is our answer so far to where a
fine-tuned classifier fails: its text knowledge does not travel across categories. Next we add
seeds and run the time-window experiment. Thanks!
