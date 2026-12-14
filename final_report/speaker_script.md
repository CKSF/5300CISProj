# Final presentation — speaker script

About 7 minutes at ~150 words per minute. Slides: final_report/final_slides.pdf.
Total: 1043 words.

## Slide 1 — What Transfers When Helpfulness Prediction Shifts?  (~30 s)

Hi, we are Tianning, Yang, Zhaowen and Qingyang. Our project asks what happens to a fine-tuned text classifier for review helpfulness when the reviews come from a later year or from a different product category than the ones it was trained on, and what actually transfers. Short answer: adding information about how visible a review is gives a significant gain under every shift, and on new categories that information does most of the work.

## Slide 2 — The task: will a review get at least 3 helpful votes?  (~37 s)

Here are two real five-star reviews from our test set. The first gives specific, reusable information and got five votes. The second says 'Works great' on a product with thirty-five thousand ratings and got none. Our task is to predict which kind a review is. We train on Electronics from 2015 to 2018 and test on the same period, on 2021, and on three other categories. The catch is that a vote requires a viewer, so the label also depends on how visible a review was, not only on what it says.

## Slide 3 — Data and evaluation  (~33 s)

We built the data from Amazon Reviews 2023. Every split is balanced, so chance is fifty percent, and we split by product so no test product is seen in training. The category-shift sets come from the same years as training, which separates category from time. Accuracy is our main metric; we run three seeds for every RoBERTa model and test every comparison with a paired bootstrap. Note that a single rule, 'long reviews are helpful', already gets seventy-six and a half percent.

## Slide 4 — Baseline: fine-tuned RoBERTa loses 3–6 points under shift  (~31 s)

Our published baseline follows Boluki and colleagues: fine-tune RoBERTa-base on the title and body. We searched eighteen optimizer settings and they all land within one point on dev, so this baseline is not under-tuned, and reading more tokens does not help either. In distribution it reaches eighty point two percent, but it loses four points on 2021 and between three and six points on the new categories, where a TF-IDF model with metadata does as well or better.

## Slide 5 — Extension 1: give RoBERTa the metadata, make it domain-invariant  (~30 s)

Our first extension gave RoBERTa the review metadata through early fusion and added domain-adversarial training with unlabeled text from the target domains. Metadata helps, but only by about eight tenths of a point on the shifted sets. DANN is the surprise: it has the best source dev accuracy of every model we trained, yet on Books it drops to sixty-five percent. So the only selection signal we have, source dev accuracy, picked the worst model.

## Slide 6 — DANN shifted the threshold, not the ranking  (~29 s)

Why did DANN fail? Its ranking is almost intact: ROC-AUC on Books only falls from point eight four to point eight three. What changed is the threshold: it calls eighty percent of Books reviews helpful in a set that is half and half. Temperature scaling cannot repair that, because it does not move the decision boundary. The broader lesson is that without target labels, source dev accuracy cannot see this kind of failure.

## Slide 7 — Extension 2: late fusion with exposure metadata  (~31 s)

Extension two treats exposure directly. We add four product-level features: how many ratings the product has, its average rating, and how far this review's stars are from that average. Instead of concatenating them inside the network, we stack: a small logistic regression on the RoBERTa logit plus eight features, fit on source dev. The learned weights make sense: images and disagreement with the consensus help, while a popular product hurts, because the review competes with thousands of others.

## Slide 8 — Late fusion: +2.3 points under shift, significant everywhere  (~37 s)

Here is the main result. The red bars are late fusion. Averaged over the four shifted test sets it is two point three points above the same text-only RoBERTa, and three points above our milestone-two model, which removes about a tenth of the errors. On each of the five test sets the gain is between one and three points. It has the best pooled shifted accuracy of every system we built. Notice the lilac bars, though: a logistic regression on the metadata alone is already close, and we come back to that.

## Slide 9 — Is the gain real? Five checks  (~50 s)

We checked that this gain is real in five ways. First, we ran a paired bootstrap for one hundred and fifty comparisons and corrected for all of them with Holm; the late-fusion gains stay significant on every test set. Second, it holds for each of our three seeds on each test set, fifteen out of fifteen, never below one point. Third, it is not recalibration: refitting the RoBERTa logit alone gains exactly nothing. Fourth, it does not depend on product statistics from the 2023 snapshot: with only what is known when a review is posted, the gain is still one point eight. Fifth, with the same review features, late fusion beats early fusion by a point, for every seed, so the fusion method itself matters.

## Slide 10 — On new categories, the metadata does most of the work  (~33 s)

The controls tell us where the gain comes from. Within Electronics, the text adds one and a half to two points over the metadata alone. On the three new categories it adds about half a point per category, which is not significant on any one of them, and a bag-of-words model with the same features is statistically tied with RoBERTa. So under category shift the metadata does most of the work: what transfers best is information about how visible a review is.

## Slide 11 — Error analysis: most errors are label–content mismatches  (~39 s)

We read one hundred random errors of the best model. More than half are cases where the votes contradict the content: detailed, careful reviews with no votes, and one-line reviews like 'nice smell, on my second set' with four. These are hard for any model that only sees the review, and the milestone-two RoBERTa gets almost all of them wrong too. The errors we could fix are short reviews with a concrete warning, which the length and popularity features push down. Overall, late fusion fixes about fourteen hundred of the baseline's errors and introduces about seven hundred.

## Slide 12 — Takeaways  (~38 s)

To sum up. Fine-tuned RoBERTa is strong in distribution but loses three to six points under shift. Concatenating metadata helps a little, and domain-adversarial training fails in a way source validation cannot see. Late fusion with exposure metadata gains two point three points under shift, and that gain survives every check we ran. On new categories, though, most of it comes from the metadata, because the label is largely about visibility. The main limitations are the 2023 product snapshot, which our four-feature variant avoids, and the time-window experiment we have not run yet. Thank you.
