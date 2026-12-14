const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const FIG = "/Users/fengtianning/Desktop/5300/proj/final_report/figures";
const OUT = process.argv[2];

const THEME = {
  name: "Helpfulness Shift",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "22252B", lt1: "FFFFFF", dk2: "2B2D33", lt2: "F5F2ED",
    accent1: "C0392B", accent2: "2A8C88", accent3: "5B7A99", accent4: "C98B5B",
    accent5: "8E8E93", accent6: "E8B04B", hlink: "2A8C88", folHlink: "5B7A99",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "What Transfers When Helpfulness Prediction Shifts?";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [{ rect: { x: 0.8, y: 4.55, w: 1.2, h: 0.06, fill: { color: HEX.accent1 } } }],
  placeholders: undefined,
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt2 },
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontFace: "Cambria",
      fontSize: 28, bold: true, color: HEX.dk2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Review helpfulness under shift · CIS 5300", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: HEX.accent5, margin: 0 } } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: HEX.dk2 },
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontFace: "Cambria",
      fontSize: 28, bold: true, color: HEX.lt1, valign: "middle", margin: 0 }, text: "" } },
  ],
});

const body = (extra = {}) => ({ fontSize: 18, color: C.text1, isTextBox: true, valign: "top", margin: 0, ...extra });
const bullets = (items, opts = {}) => items.map((t, i) => {
  const run = typeof t === "string" ? { text: t } : t;
  return { text: run.text, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1, paraSpaceAfter: 8, ...(run.options || {}) } };
});
const card = (slide, x, y, w, h, fill, line) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: line || fill, width: 1 } });
const stat = (slide, x, y, w, big, small, color) => {
  slide.addText(big, { x, y, w, h: 0.9, fontFace: "Cambria", fontSize: 40, bold: true, color, isTextBox: true, margin: 0 });
  slide.addText(small, { x, y: y + 0.9, w, h: 0.8, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
};
function table(slide, rows, opts) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, align: "center" } }));
  const bodyRows = rows.slice(1).map((r, i) => r.map((t, j) => {
    const cellText = typeof t === "string" ? t : t.text;
    const o = typeof t === "string" ? {} : t.options;
    return { text: cellText, options: { align: j === 0 ? "left" : "center", fill: { color: i % 2 ? "FFFFFF" : "EFEBE4" }, ...o } };
  }));
  slide.addTable([head, ...bodyRows], { fontSize: 14, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D9D4CC" },
    rowH: 0.42, valign: "middle", ...opts });
}

// 1 Title
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("What Transfers When Helpfulness Prediction Shifts?", { x: 0.8, y: 1.6, w: 11.5, h: 1.4, fontFace: "Cambria",
    fontSize: 40, bold: true, color: HEX.lt1, isTextBox: true, margin: 0, valign: "bottom" });
  s.addText("Fusing fine-tuned RoBERTa with review and exposure metadata", { x: 0.8, y: 3.1, w: 11.5, h: 0.7,
    fontSize: 22, color: "D6D3CD", isTextBox: true, margin: 0 });
  s.addText("Tianning Feng · Yang Hu · Zhaowen Gu · Qingyang Feng\nCIS 5300 Term Project · Mentor: Yihao Li", {
    x: 0.8, y: 4.85, w: 11.5, h: 1.0, fontSize: 16, color: "BDBAB4", isTextBox: true, margin: 0 });
  s.addNotes("Hi, we are Tianning, Yang, Zhaowen and Qingyang. Our project asks what happens to a fine-tuned text classifier for review helpfulness when the reviews come from a later year or from a different product category than the ones it was trained on, and what actually transfers. Short answer: adding information about how visible a review is gives a significant gain under every shift, and on new categories that information does most of the work.");
}

// 2 Task
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("The task: will a review get at least 3 helpful votes?", { placeholder: "title" });
  card(s, 0.6, 1.5, 5.9, 2.6, "FFFFFF", "D9D4CC");
  s.addText([
    { text: "Perfect for adding a microphone or light to your rig.", options: { bold: true, breakLine: true } },
    { text: "“I ordered this so I could add an external microphone to my Smooth 4 and it worked perfectly… You can also use this to mount a small light on your gimbal.”", options: { breakLine: true } },
    { text: "5★ · verified · photos · product has 207 ratings", options: { color: HEX.accent5, fontSize: 13 } },
  ], body({ x: 0.85, y: 1.7, w: 5.4, h: 1.8, fontSize: 17 }));
  s.addText("5 votes → y = 1", body({ x: 0.85, y: 3.55, w: 5.4, h: 0.4, bold: true, color: C.accent2 }));
  card(s, 6.85, 1.5, 5.9, 2.6, "FFFFFF", "D9D4CC");
  s.addText([
    { text: "Great purchase!", options: { bold: true, breakLine: true } },
    { text: "“Works great!”", options: { breakLine: true } },
    { text: "5★ · not verified · no photos · product has 35,516 ratings", options: { color: HEX.accent5, fontSize: 13 } },
  ], body({ x: 7.1, y: 1.7, w: 5.4, h: 1.8, fontSize: 17 }));
  s.addText("0 votes → y = 0", body({ x: 7.1, y: 3.55, w: 5.4, h: 0.4, bold: true, color: C.accent1 }));
  s.addText(bullets([
    "Input: title + body (+ metadata). Output: 1 if ≥ 3 helpful votes, 0 if none (1–2 votes dropped)",
    "Train on Electronics 2015–18; test on the same years, Electronics 2021, Books, Home & Kitchen, Beauty",
    "The catch: votes need viewers — popularity, posting time and disagreement decide who sees a review",
  ]), body({ x: 0.6, y: 4.5, w: 12.1, h: 2.3, fontSize: 18 }));
  s.addNotes("Here are two real five-star reviews from our test set. The first gives specific, reusable information and got five votes. The second says 'Works great' on a product with thirty-five thousand ratings and got none. Our task is to predict which kind a review is. We train on Electronics from 2015 to 2018 and test on the same period, on 2021, and on three other categories. The catch is that a vote requires a viewer, so the label also depends on how visible a review was, not only on what it says.");
}

// 3 Data + evaluation
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Data and evaluation", { placeholder: "title" });
  table(s, [
    ["Set", "Role", "Reviews"],
    ["Electronics 2015–18", "train / dev / test", "24,000 / 3,000 / 3,000"],
    ["Electronics 2021", "time shift", "5,000"],
    ["Books 2015–18", "category shift", "5,000"],
    ["Home & Kitchen 2015–18", "category shift", "5,000"],
    ["Beauty 2015–18", "category shift", "5,000"],
  ], { x: 0.6, y: 1.5, w: 6.6, colW: [2.6, 1.9, 2.1] });
  s.addText(bullets([
    "Amazon Reviews 2023; every split exactly 50% positive",
    "Split by product; shifted sets contain only unseen products",
    "Accuracy is the headline metric (chance = 50%); also macro-F1 and ROC-AUC",
    "3 seeds per RoBERTa model; paired bootstrap 95% CIs (10,000 resamples), Holm-corrected over 150 tests",
  ]), body({ x: 7.6, y: 1.5, w: 5.1, h: 3.6, fontSize: 17 }));
  s.addText("Simple baselines: majority class 50.0% · word count ≥ 43 words 76.5% in distribution", body({
    x: 0.6, y: 4.6, w: 6.6, h: 0.8, fontSize: 15, color: C.accent3, italic: true }));
  s.addNotes("We built the data from Amazon Reviews 2023. Every split is balanced, so chance is fifty percent, and we split by product so no test product is seen in training. The category-shift sets come from the same years as training, which separates category from time. Accuracy is our main metric; we run three seeds for every RoBERTa model and test every comparison with a paired bootstrap. Note that a single rule, 'long reviews are helpful', already gets seventy-six and a half percent.");
}

// 4 Baseline problem
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Baseline: fine-tuned RoBERTa loses 3–6 points under shift", { placeholder: "title" });
  table(s, [
    ["Accuracy (%)", "Elec 15–18", "Elec 2021", "Books", "Home & K.", "Beauty"],
    ["Word count ≥ 43", "76.5", "74.0", "76.4", "74.9", "74.4"],
    ["TF-IDF + metadata LR", "79.5", "74.7", "77.2", "75.9", "74.6"],
    ["RoBERTa text only (M2)", "80.0", "75.7", "75.6", "76.2", "73.6"],
    [{ text: "RoBERTa text only (tuned, 3 seeds)", options: { bold: true } }, "80.2", "75.8", "77.0", "76.6", "74.6"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [4.1, 1.6, 1.6, 1.6, 1.6, 1.6] });
  s.addText(bullets([
    "Hyperparameter search: 18 settings (lr × epochs × batch) all within 79.9–80.7% dev accuracy — the baseline is not under-tuned",
    "Reading 512 tokens instead of 256 changes nothing (≤ 0.3 points, n.s.)",
    "Under shift, TF-IDF + metadata matches or beats RoBERTa on Books and Beauty",
  ]), body({ x: 0.6, y: 4.0, w: 12.1, h: 2.6, fontSize: 18 }));
  s.addNotes("Our published baseline follows Boluki and colleagues: fine-tune RoBERTa-base on the title and body. We searched eighteen optimizer settings and they all land within one point on dev, so this baseline is not under-tuned, and reading more tokens does not help either. In distribution it reaches eighty point two percent, but it loses four points on 2021 and between three and six points on the new categories, where a TF-IDF model with metadata does as well or better.");
}

// 5 Extension 1
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Extension 1: give RoBERTa the metadata, make it domain-invariant", { placeholder: "title" });
  s.addText(bullets([
    "Early fusion: 11 review features (stars, verified, length, images, …) → 32-dim projection, concatenated with RoBERTa's 768-dim state",
    "DANN: gradient reversal + domain classifier on 20,000 unlabeled reviews from the four shifted domains (λ = 0.3, best on source dev)",
  ]), body({ x: 0.6, y: 1.45, w: 12.1, h: 1.7, fontSize: 18 }));
  card(s, 0.6, 3.35, 5.9, 3.3, "FFFFFF", "D9D4CC");
  stat(s, 0.9, 3.55, 5.3, "+0.8 points", "from metadata on the shifted sets (+0.4 to +1.4 per set) — small; significant after Holm correction on the 3 new categories", HEX.accent2);
  card(s, 6.85, 3.35, 5.9, 3.3, "FFFFFF", "D9D4CC");
  stat(s, 7.15, 3.55, 5.3, "64.9% on Books", "for DANN (−12.7 points), with the best source-dev accuracy of all models (81.2%)", HEX.accent1);
  s.addText("Also −2.0 on Home & Kitchen, −3.7 on Beauty", body({ x: 7.15, y: 5.45, w: 5.3, h: 0.5, fontSize: 14, color: C.accent5 }));
  s.addNotes("Our first extension gave RoBERTa the review metadata through early fusion and added domain-adversarial training with unlabeled text from the target domains. Metadata helps, but only by about eight tenths of a point on the shifted sets. DANN is the surprise: it has the best source dev accuracy of every model we trained, yet on Books it drops to sixty-five percent. So the only selection signal we have, source dev accuracy, picked the worst model.");
}

// 6 Why DANN failed
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("DANN shifted the threshold, not the ranking", { placeholder: "title" });
  s.addImage({ path: path.join(FIG, "slide_dann_positive_rate.png"), x: 0.8, y: 1.45, w: 5.9, h: 4.62, altText: "Share of Books reviews predicted helpful: text only 52.8%, + metadata 51.9%, + DANN 80.3%" });
  s.addText(bullets([
    { text: "ROC-AUC on Books barely moves: 0.842 → 0.827" },
    { text: "Accuracy falls 77.6% → 64.9% because 80% of reviews are called helpful" },
    { text: "Temperature scaling on source dev cannot fix it: it never moves the 0.5 boundary" },
    { text: "Lesson: with no target labels, source dev accuracy cannot detect this failure" },
  ]), body({ x: 7.2, y: 1.7, w: 5.5, h: 4.6, fontSize: 18 }));
  s.addNotes("Why did DANN fail? Its ranking is almost intact: ROC-AUC on Books only falls from point eight four to point eight three. What changed is the threshold: it calls eighty percent of Books reviews helpful in a set that is half and half. Temperature scaling cannot repair that, because it does not move the decision boundary. The broader lesson is that without target labels, source dev accuracy cannot see this kind of failure.");
}

// 7 Extension 2 idea
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Extension 2: late fusion with exposure metadata", { placeholder: "title" });
  s.addText(bullets([
    "Votes need viewers → add 4 exposure features (Danescu-Niculescu-Mizil et al., 2009):",
    { text: "log #product ratings · product average rating · rating − average · |rating − average|", options: { indentLevel: 1, fontSize: 16 } },
    "Late fusion: logistic regression on [RoBERTa logit; 8 features], fit on source dev (5-fold CV, ≤ 9 weights + bias)",
    "Controls: the RoBERTa logit alone (recalibration only), metadata-only LR (no text), TF-IDF + metadata, and a 4-feature variant with no product statistics",
  ]), body({ x: 0.6, y: 1.45, w: 7.4, h: 4.2, fontSize: 18 }));
  card(s, 8.4, 1.5, 4.3, 4.6, "FFFFFF", "D9D4CC");
  s.addText("What the combiner learns", body({ x: 8.7, y: 1.7, w: 3.8, h: 0.5, bold: true, fontSize: 17 }));
  table(s, [
    ["Input", "Weight"],
    ["RoBERTa logit", "+0.60"],
    ["Review has images", "+0.69"],
    ["Length (log words)", "+0.54"],
    ["|rating − product avg|", "+0.50"],
    ["log #product ratings", "−0.49"],
  ], { x: 8.7, y: 2.3, w: 3.7, colW: [2.5, 1.2], fontSize: 13, rowH: 0.38 });
  s.addText("Popular product → more competition → fewer votes", body({ x: 8.7, y: 4.75, w: 3.8, h: 1.0, fontSize: 14, italic: true, color: C.accent3 }));
  s.addNotes("Extension two treats exposure directly. We add four product-level features: how many ratings the product has, its average rating, and how far this review's stars are from that average. Instead of concatenating them inside the network, we stack: a small logistic regression on the RoBERTa logit plus eight features, fit on source dev. The learned weights make sense: images and disagreement with the consensus help, while a popular product hurts, because the review competes with thousands of others.");
}

// 8 Main result
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Late fusion: +2.3 points under shift, significant everywhere", { placeholder: "title" });
  s.addImage({ path: path.join(FIG, "main_results.png"), x: 0.6, y: 1.35, w: 8.3, h: 3.92, altText: "Test accuracy by test set for six systems" });
  s.addText([
    { text: "+2.3", options: { fontFace: "Cambria", fontSize: 40, bold: true, color: HEX.accent1, breakLine: true } },
    { text: "points over the same text-only RoBERTa on the 4 shifted sets [95% CI 2.0–2.7]; +1.1 to +3.3 on each of the 5 test sets", options: { fontSize: 15, breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "+3.1", options: { fontFace: "Cambria", fontSize: 30, bold: true, color: HEX.accent2, breakLine: true } },
    { text: "over our published M2 baseline (shifted sets); 9.7% fewer errors", options: { fontSize: 15 } },
  ], body({ x: 9.2, y: 1.5, w: 3.5, h: 4.8 }));
  s.addText("Late fusion: 82.2 / 78.4 / 78.1 / 79.8 / 77.0%  ·  M2 RoBERTa: 80.0 / 75.7 / 75.6 / 76.2 / 73.6%", body({
    x: 0.6, y: 5.55, w: 8.3, h: 0.5, fontSize: 14, color: C.accent5 }));
  s.addNotes("Here is the main result. The red bars are late fusion. Averaged over the four shifted test sets it is two point three points above the same text-only RoBERTa, and three points above our milestone-two model, which removes about a tenth of the errors. On each of the five test sets the gain is between one and three points. It has the best pooled shifted accuracy of every system we built. Notice the lilac bars, though: a logistic regression on the metadata alone is already close, and we come back to that.");
}

// 8b Robustness
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Is the gain real? Five checks", { placeholder: "title" });
  const items = [
    ["150 tests", "Paired bootstrap, Holm-corrected over all 150 comparisons: late fusion vs. text-only stays significant on all 5 sets (largest p = 0.0002)", HEX.accent1],
    ["15 / 15", "seed × test-set pairs where late fusion beats the same RoBERTa run (smallest gain +1.0)", HEX.accent1],
    ["+0.00", "from recalibrating the RoBERTa logit alone: the gain is not a threshold shift", HEX.accent2],
    ["+1.8", "on shifted sets with no product statistics at all (only what is known when the review is posted)", HEX.accent2],
    ["+1.05", "late vs. early fusion with the same review features: fusion method matters on its own (15 / 15 seeds)", HEX.accent2],
  ];
  items.forEach(([big, small, color], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = i < 3 ? 1.5 : 4.15;
    card(s, x, y, 3.85, 2.45, "FFFFFF", "D9D4CC");
    s.addText(big, { x: x + 0.25, y: y + 0.2, w: 3.4, h: 0.75, fontFace: "Cambria", fontSize: 34, bold: true, color, isTextBox: true, margin: 0 });
    s.addText(small, { x: x + 0.25, y: y + 1.0, w: 3.4, h: 1.35, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  });
  card(s, 8.8, 4.15, 3.85, 2.45, "EFEBE4", "EFEBE4");
  s.addText("Also: higher ROC-AUC than text-only RoBERTa on every set (+0.01 to +0.03), so it ranks reviews better, not just thresholds them better.",
    { x: 9.05, y: 4.4, w: 3.4, h: 2.0, fontSize: 14, italic: true, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  s.addNotes("We checked that this gain is real in five ways. First, we ran a paired bootstrap for one hundred and fifty comparisons and corrected for all of them with Holm; the late-fusion gains stay significant on every test set. Second, it holds for each of our three seeds on each test set, fifteen out of fifteen, never below one point. Third, it is not recalibration: refitting the RoBERTa logit alone gains exactly nothing. Fourth, it does not depend on product statistics from the 2023 snapshot: with only what is known when a review is posted, the gain is still one point eight. Fifth, with the same review features, late fusion beats early fusion by a point, for every seed, so the fusion method itself matters.");
}

// 9 How much does text add
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("On new categories, the metadata does most of the work", { placeholder: "title" });
  table(s, [
    ["Late − meta-only LR", "Elec 15–18", "Elec 2021", "Books", "Home & K.", "Beauty", "Shifted"],
    ["Review-level features (4)", { text: "+1.90†", options: { bold: true, color: HEX.accent2 } }, { text: "+1.49†", options: { bold: true, color: HEX.accent2 } }, "+0.54", "+0.35", "+0.57", { text: "+0.74†", options: { bold: true, color: HEX.accent2 } }],
    ["With exposure features (8)", { text: "+1.30*", options: { bold: true, color: HEX.accent2 } }, "+0.53", "+0.18", "+0.56", "−0.19", "+0.27"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [3.7, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4] });
  s.addText("† significant after Holm correction (150 tests)   * 95% CI excludes 0, uncorrected", body({ x: 0.6, y: 3.0, w: 8, h: 0.3, fontSize: 12, color: C.accent5 }));
  s.addText(bullets([
    "Within Electronics, text and metadata are complementary (+1.5 to +1.9 points from the text)",
    "On Books, Home & Kitchen and Beauty, the text adds only +0.4 to +0.6 per set (+0.5 averaged; n.s. on each set)",
    "TF-IDF + the same exposure features is statistically tied with late fusion",
    { text: "What transfers best across categories is how visible a review is", options: { bold: true } },
  ]), body({ x: 0.6, y: 3.55, w: 12.1, h: 3.0, fontSize: 18 }));
  s.addNotes("The controls tell us where the gain comes from. Within Electronics, the text adds one and a half to two points over the metadata alone. On the three new categories it adds about half a point per category, which is not significant on any one of them, and a bag-of-words model with the same features is statistically tied with RoBERTa. So under category shift the metadata does most of the work: what transfers best is information about how visible a review is.");
}

// 10 Error analysis
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Error analysis: most errors are label–content mismatches", { placeholder: "title" });
  s.addImage({ path: path.join(FIG, "slide_error_categories.png"), x: 0.5, y: 1.4, w: 6.9, h: 4.78, altText: "Error categories among 100 sampled errors" });
  s.addText("100 random errors of late fusion, 20 per test set, read and labeled by hand", body({ x: 0.6, y: 6.15, w: 6.8, h: 0.4, fontSize: 13, color: C.accent5 }));
  s.addText(bullets([
    { text: "54% (red): votes contradict the content — a 308-word review with 0 votes; “Nice smell, texture… on my second set” with 4", options: {} },
    "Hard for any model that sees only the review: unobserved exposure decides the label; M2 RoBERTa makes 48 of the 54 too",
    "Fixable: short reviews with a concrete warning (“not oven safe”, “drawstrings, not zippers”) scored down by the length and popularity features",
    "Vs. M2 RoBERTa: 1,434 errors fixed, 739 new (net +695 of 23,000)",
  ]), body({ x: 7.7, y: 1.5, w: 5.0, h: 5.0, fontSize: 16 }));
  s.addNotes("We read one hundred random errors of the best model. More than half are cases where the votes contradict the content: detailed, careful reviews with no votes, and one-line reviews like 'nice smell, on my second set' with four. These are hard for any model that only sees the review, and the milestone-two RoBERTa gets almost all of them wrong too. The errors we could fix are short reviews with a concrete warning, which the length and popularity features push down. Overall, late fusion fixes about fourteen hundred of the baseline's errors and introduces about seven hundred.");
}

// 11 Conclusion
{
  const s = pres.addSlide({ masterName: "CONTENT_DARK" });
  s.addText("Takeaways", { placeholder: "title" });
  s.addText(bullets([
    "Fine-tuned RoBERTa: 80% in distribution, −3 to −6 points under time and category shift",
    "Early fusion of metadata: small gain; DANN: collapses on Books while looking best on source dev",
    "Late fusion of RoBERTa with exposure metadata: +2.3 points under shift (+1.1 to +3.3 per set), Holm-significant, every seed",
    "Not recalibration, not post-hoc product data; but on new categories the metadata carries most of the gain",
    "Limitations: 2023 product snapshot (the 4-feature variant avoids it); one dev set for checkpoint and combiner; no time-window experiment yet",
  ]), body({ x: 0.6, y: 1.5, w: 12.1, h: 4.6, fontSize: 20, color: C.background1 }));
  s.addText("Thank you — questions?", body({ x: 0.6, y: 6.2, w: 12.1, h: 0.6, fontSize: 22, bold: true, color: "E8B04B" }));
  s.addNotes("To sum up. Fine-tuned RoBERTa is strong in distribution but loses three to six points under shift. Concatenating metadata helps a little, and domain-adversarial training fails in a way source validation cannot see. Late fusion with exposure metadata gains two point three points under shift, and that gain survives every check we ran. On new categories, though, most of it comes from the metadata, because the label is largely about visibility. The main limitations are the 2023 product snapshot, which our four-feature variant avoids, and the time-window experiment we have not run yet. Thank you.");
}

pres.writeFile({ fileName: OUT }).then(async () => { await applyTheme(OUT, THEME); console.log("wrote", OUT); });
