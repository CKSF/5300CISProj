# Final presentation — speaker script

About 7 minutes at ~150 words per minute. Slides: final_report/final_slides.pdf.
Total: 867 words.

## Slide 1 — What Transfers When Helpfulness Prediction Shifts?  (~24 s)

Hi, we are Tianning, Yang, Zhaowen and Qingyang. Our project asks what happens to a fine-tuned text classifier for review helpfulness when the reviews come from a later year or from a different product category than the ones it was trained on, and what actually transfers. Short answer: not the text knowledge, but information about how visible a review is.

## Slide 2 — The task: will a review get at least 3 helpful votes?  (~37 s)

Here are two real five-star reviews from our test set. The first gives specific, reusable information and got five votes. The second says 'Works great' on a product with thirty-five thousand ratings and got none. Our task is to predict which kind a review is. We train on Electronics from 2015 to 2018 and test on the same period, on 2021, and on three other categories. The catch is that a vote requires a viewer, so the label also depends on how visible a review was, not only on what it says.

## Slide 3 — Data and evaluation  (~33 s)

We built the data from Amazon Reviews 2023. Every split is balanced, so chance is fifty percent, and we split by product so no test product is seen in training. The category-shift sets come from the same years as training, which separates category from time. Accuracy is our main metric; we run three seeds for every RoBERTa model and test every comparison with a paired bootstrap. Note that a single rule, 'long reviews are helpful', already gets seventy-six and a half percent.

## Slide 4 — Baseline: fine-tuned RoBERTa loses 3–6 points under shift  (~31 s)

Our published baseline follows Boluki and colleagues: fine-tune RoBERTa-base on the title and body. We searched eighteen optimizer settings and they all land within one point on dev, so this baseline is not under-tuned, and reading more tokens does not help either. In distribution it reaches eighty point two percent, but it loses four points on 2021 and between three and six points on the new categories, where a TF-IDF model with metadata does as well or better.

## Slide 5 — Extension 1: give RoBERTa the metadata, make it domain-invariant  (~30 s)

Our first extension gave RoBERTa the review metadata through early fusion and added domain-adversarial training with unlabeled text from the target domains. Metadata helps, but only by half a point to one and a half points. DANN is the surprise: it has the best source dev accuracy of every model we trained, yet on Books it drops to sixty-five percent. So the only selection signal we have, source dev accuracy, picked the worst model.

## Slide 6 — DANN shifted the threshold, not the ranking  (~29 s)

Why did DANN fail? Its ranking is almost intact: ROC-AUC on Books only falls from point eight four to point eight three. What changed is the threshold: it calls eighty percent of Books reviews helpful in a set that is half and half. Temperature scaling cannot repair that, because it does not move the decision boundary. The broader lesson is that without target labels, source dev accuracy cannot see this kind of failure.

## Slide 7 — Extension 2: late fusion with exposure metadata  (~31 s)

Extension two treats exposure directly. We add four product-level features: how many ratings the product has, its average rating, and how far this review's stars are from that average. Instead of concatenating them inside the network, we stack: a small logistic regression on the RoBERTa logit plus eight features, fit on source dev. The learned weights make sense: images and disagreement with the consensus help, while a popular product hurts, because the review competes with thousands of others.

## Slide 8 — Late fusion is best or tied for best on every test set  (~34 s)

Here is the main result. The red bars are late fusion. It improves on the same text-only RoBERTa by one to three points on every test set, significant everywhere with three seeds, and by two to three and a half points over our milestone-two model. A version that uses no product statistics at all, so nothing from after the review was posted, keeps most of the gain. Notice the lilac bars, though: a logistic regression on the metadata alone, with no text, is already close.

## Slide 9 — On new categories, the text adds almost nothing  (~26 s)

The controls change how we read this. Within Electronics, the text adds one to two points over the metadata. On the three new categories it adds nothing we can measure, and a bag-of-words model with the same features is statistically tied with RoBERTa. So what transfers to a new category is information about how visible the review is, not what RoBERTa learned about Electronics text.

## Slide 10 — Error analysis: most errors are label–content mismatches  (~37 s)

We read one hundred random errors of the best model. More than half are cases where the votes contradict the content: detailed, careful reviews with no votes, and one-line reviews like 'nice smell, on my second set' with four. No text model can fix these, and the milestone-two RoBERTa gets almost all of them wrong too. The errors we could fix are short reviews with a concrete warning, which the length and popularity features push down. Overall, late fusion fixes about fourteen hundred of the baseline's errors and introduces about seven hundred.

## Slide 11 — Takeaways  (~35 s)

To sum up. Fine-tuned RoBERTa is strong in distribution but loses three to six points under shift. Concatenating metadata helps a little, and domain-adversarial training fails in a way source validation cannot see. Late fusion with exposure metadata is the best model on every test set. But on new categories the text adds nothing over the metadata, because the label is largely about visibility. The main limitations are the 2023 product snapshot, which our four-feature variant avoids, and the time-window experiment we have not run yet. Thank you.
