# M3 Draft Presentation — Slide Script with Speaker Notes

Target: about 7 minutes, 12 slides (~35 s each). Paste each slide into a Google Slides template
(any clean built-in theme, e.g. "Simple Light", or a free academic template). **[TBD]** marks
items still to confirm. Numbers: `milestone3/eval_outputs/M3_RESULTS.md` (single seed 42).

---

## Slide 1 — Title

**On slide**
- Where Does a Fine-Tuned Classifier Fail? Review-Helpfulness Prediction Under Time and Category Shift
- Tianning Feng, Yang Hu, Zhaowen Gu, Qingyang Feng · CIS 5300 · Mentor: [TBD]

**Speaker notes**
Hi, we are [names]. Our project asks what happens to a fine-tuned text classifier when the reviews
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
- Ganin et al. (2016): domain-adversarial training (tried in Extension 1)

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

## Slide 9 — What M2 told us

**On slide**
- M2 RoBERTa (text only) loses to TF-IDF + metadata on Books and Beauty; over-predicts "helpful" on Books (57.8%)
- First try (base metadata: rating, verified, length; + DANN) only caught up with TF-IDF, nothing on 2021; DANN changed nothing
- But a review can only get votes if shoppers see it → exposure depends on the product, not the text
- → Extension 1: give RoBERTa **exposure metadata**

**Speaker notes**
Our first attempt gave RoBERTa the same metadata TF-IDF had. It closed the gap but did not beat
anything, and domain-adversarial training changed nothing. So we asked what the label really
measures: votes, and votes need viewers. How many people see a review depends on the product.

---

## Slide 10 — Extension 1: method

**On slide** (diagram: review text → RoBERTa → h; [h ; m] → 2-layer head → helpful?)
- Full fine-tuning of RoBERTa-base, same script for every arm, only m changes
- m = base (rating, verified, log length) + review has images
  + product popularity: log(1 + #ratings), product avg rating, rating − avg, |rating − avg|
- Controls: text only (same script), base only, base + images; DANN arm from the first try
- Single seed, 1× T4 (~21 min/arm), checkpoint by source dev; paired bootstrap 95% CIs

**Speaker notes**
Architecture is unchanged: the RoBERTa sentence vector is concatenated with the metadata vector.
The new part is product-level exposure: how many ratings the product has, and how far this
review's stars are from the product average. We train controls with the same script so the only
thing that changes is the metadata.

---

## Slide 11 — Extension 1: results

**On slide** — accuracy (%)

| System | Elec 15–18 | Elec 2021 | Books | Home & K. | Beauty |
|---|---|---|---|---|---|
| TF-IDF + metadata (M2) | 79.5 | 74.7 | 77.2 | 75.9 | 74.6 |
| RoBERTa text (M2) | 80.0 | 75.7 | 75.6 | 76.2 | 73.6 |
| + base metadata | 79.9 | 75.4 | 77.2 | 76.6 | 74.6 |
| + base + DANN | 79.7 | 75.6 | 77.3 | 76.4 | 74.6 |
| **+ exposure metadata** | 80.2 | **77.0** | **76.6** | **77.3** | **74.9** |

- Bold = significant vs. M2 RoBERTa: +1.1 to +1.3 on **all four shifted sets**
- vs. TF-IDF: +2.3 on 2021, +1.4 on Home & K. (significant); ties elsewhere
- Highest ROC-AUC on 4 of 5 splits (2021: 0.848 vs. 0.831)

**Speaker notes**
Exposure metadata is the first extension that beats the M2 baseline significantly on every shifted
test set, and the only one that helps 2021. Images alone add nothing; the gain comes from the
product-level fields, and it is largest on 2021, where reviews had the least time to collect votes.

---

## Slide 12 — Caveats, takeaways, next steps

**On slide**
- Caveat: product #ratings / avg rating are 2023 snapshots → fine for ranking existing reviews, optimistic at posting time
- Caveat: setup alone moves accuracy ~1 pt (same-script text vs. M2); vs. that control only 2021 and Home & K. are significant; one seed
- Takeaway: the shift gap is partly a **label** effect (exposure), not just language
- Next: 3 seeds; time-correct product stats; Extension 2 — train on 2012–14 / 2015–18 / 2019–20, test 2021 → language change or vote time?

**Speaker notes**
Two honest caveats: the product statistics come from 2023, and a single seed with a setup that
alone moves results by a point. Our takeaway is that part of what looks like domain shift is really
how many people saw the review. For the final report we test that directly with the three training
windows. Thanks!
