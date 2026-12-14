# Error Analysis (Part C — Final Handoff)

Analyzed the top-30 highest-confidence errors per test split ($N = 150$ total confident errors across 5 splits).

## 1. Error Taxonomy & Proportions

| Error Category | Count (out of 150) | Share (%) | Root Cause |
| :--- | :---: | :---: | :--- |
| **Type A: Short-Review False Negative (<=20w but >=3 votes)** | 100 | 66.7% | Length prior penalizes brief praise/warnings that nonetheless resonated with early buyers. |
| **Type B: Detailed/Long Review False Positive (>=100w but 0 votes / exposure lag)** | 43 | 28.7% | Label noise / early-bird exposure bias: thorough reviews posted late or on low-traffic items receive 0 votes. |
| **Type C: Strong Negative Sentiment False Positive (1-2 stars, 0 votes)** | 2 | 1.3% | Model equates detailed 1–2 star complaints with helpfulness even when 0 helpful votes accumulated. |
| **Type D: Domain / Semantic Vocabulary Shift** | 5 | 3.3% | Cross-category phrasing or DANN positive-prior shift misleads confidence calibration. |

## 2. Representative Examples per Error Category

### Type A: Short-Review False Negative (<=20w but >=3 votes)
- **[Electronics 2015–2018 (In-Dist), row 2782]** `gold=1`, `m3_score=0.0307`, `rating=5.0`, `words=3`: *"Ne — Works great..."*
- **[Electronics 2015–2018 (In-Dist), row 1847]** `gold=1`, `m3_score=0.0316`, `rating=5.0`, `words=5`: *"Five Stars — Super quality one..."*
- **[Electronics 2015–2018 (In-Dist), row 1823]** `gold=1`, `m3_score=0.0318`, `rating=5.0`, `words=7`: *"Five Stars — Perfect for what we needed...."*

### Type B: Detailed/Long Review False Positive (>=100w but 0 votes / exposure lag)
- **[Electronics 2015–2018 (In-Dist), row 1084]** `gold=0`, `m3_score=0.9882`, `rating=5.0`, `words=664`: *"Quality product with a reasonable price tag. — As a photography enthusiast, I knew that eventually I wanted to get into flash photography.  I mainly shoot automotive vehicles, but plan to do a lot of portrait work.  Having already purchased and used an umbrella, the next step for me was to try out a softbox.  After determining what I wanted to s..."*
- **[Electronics 2015–2018 (In-Dist), row 2466]** `gold=0`, `m3_score=0.9633`, `rating=1.0`, `words=237`: *"TV ears work GREAT. For a while that is — TV ears work GREAT. For a while that is. They have this 5 years LIMITED warrantee. Let me tell you what Limited means. When they quit working, they will give you a replacement for ½ price, if over 6 months. I bought most likely 8 sets from Costco. This was the Analog 2.3 mod..."*
- **[Electronics 2015–2018 (In-Dist), row 1610]** `gold=0`, `m3_score=0.9519`, `rating=2.0`, `words=286`: *"Rough Going Initial Look, and I Haven't Even Tested Battery Life Yet.  :/  2016-09-07. — Hoping I can mark this something higher than 2 stars after my initial look, but here goes for now:  2016-09-07. I'm referring to model GDV288.  That's all I know about the model number.  Manual makes no mention of setting the internal clock.  I guess I haves a series of questions more..."*

### Type C: Strong Negative Sentiment False Positive (1-2 stars, 0 votes)
- **[Electronics 2015–2018 (In-Dist), row 55]** `gold=0`, `m3_score=0.9586`, `rating=1.0`, `words=90`: *"Thumbs Down — Where to begin.. The labels on the ink cartridges come unglued soon after installation, and flap around making a lot of noise when printing. The colored inks themselves seem to bung up the print head and I have now lost the cyan print head on my Canon Maxify 2320. The black ink that came with it did..."*
- **[Electronics 2015–2018 (In-Dist), row 850]** `gold=0`, `m3_score=0.947`, `rating=1.0`, `words=92`: *"You get what you pay for — We bought this projector to view a webinar. Luckily, we have a couple of days to rent a decent one.  Several issues with this projector. The user manual is in broken English, in tiny print, and not helpful. Once you figure out the projector, configuration is not bad. The projection it crea..."*

### Type D: Domain / Semantic Vocabulary Shift
- **[Electronics 2021 (Time Shift), row 1603]** `gold=0`, `m3_score=0.9605`, `rating=5.0`, `words=71`: *"Nice manual lens — These are nice little lenses for Canon mirrorless cameras.  The Meike 50mm f/1.7 is substantially larger than the Meike 50mm f/2 and is heavier as well.  I photographed them w/ the Canon 22mm f/2 for comparison.  Very solid metal construction, good quality dials.  Happy with the performance and imag..."*
- **[Home & Kitchen 2015–2018 (Cat. Shift), row 3989]** `gold=1`, `m3_score=0.0438`, `rating=4.0`, `words=31`: *"It does what it's designed to do and does it ... — It does what it's designed to do and does it well; it's elegant enough to leave out on the counter...."*
- **[Beauty 2015–2018 (Cat. Shift), row 1503]** `gold=1`, `m3_score=0.0534`, `rating=5.0`, `words=23`: *"Great Quality — I like how it works... and that is saying something since I rarely find anything that seems to make a difference...."*

## 3. Prediction Flips: M2 RoBERTa vs. M3 Extension 1

### Electronics 2015–2018 (In-Dist) (M2 Wrong → M3 Right: **92** | M2 Right → M3 Wrong: **79**)
- **Fixed (M2 ✗ → M3 ✓, row 347)**: `gold=1`, `m2_score=0.4889` → `m3_score=0.8646` (`rating=4.0`, `verified=True`, `words=99`): *"Great product, but easily smudged — As always, kuzy never disappoints!  This is my second Kuzy for MacBook Air, and so far I'm loving their products.  Colors are AMAZING and I couldn't say that any other company beat..."*
- **Regressed (M2 ✓ → M3 ✗, row 1938)**: `gold=1`, `m2_score=0.6224` → `m3_score=0.1992` (`rating=5.0`, `verified=True`, `words=33`): *"Must buy! — This case is amazing. I didn't realize it covered everything! I bought a tempered glass screen protector then put this case over it & it still fit perfectly. I love it!!!..."*

### Electronics 2021 (Time Shift) (M2 Wrong → M3 Right: **198** | M2 Right → M3 Wrong: **157**)
- **Fixed (M2 ✗ → M3 ✓, row 2456)**: `gold=0`, `m2_score=0.5335` → `m3_score=0.1209` (`rating=5.0`, `verified=True`, `words=10`): *"Everything functions great. love these machines  :) — Loving it :)..."*
- **Regressed (M2 ✓ → M3 ✗, row 2626)**: `gold=0`, `m2_score=0.3886` → `m3_score=0.873` (`rating=5.0`, `verified=True`, `words=29`): *"Muy buen equipo — Fácil de sincronizar, solo debes seguir correctamente los pasos del manual, el teclado funciona muy bien y lo reconoce al instante también la batería dura mucho..."*

### Books 2015–2018 (Cat. Shift) (M2 Wrong → M3 Right: **319** | M2 Right → M3 Wrong: **837**)
- **Fixed (M2 ✗ → M3 ✓, row 726)**: `gold=1`, `m2_score=0.3168` → `m3_score=0.8544` (`rating=5.0`, `verified=True`, `words=42`): *"Glad I found Jane Davenport — This book is for everyone who ever wanted to put something on paper..She gave me the encouragement to keep trying to find my style. I recommend any book or lesson from Jane, She en..."*
- **Regressed (M2 ✓ → M3 ✗, row 2110)**: `gold=0`, `m2_score=0.4209` → `m3_score=0.842` (`rating=1.0`, `verified=True`, `words=21`): *"One Star — The book is described like as a new, it is right, but crayons are used. Very unpleasant buying item...."*

### Home & Kitchen 2015–2018 (Cat. Shift) (M2 Wrong → M3 Right: **343** | M2 Right → M3 Wrong: **327**)
- **Fixed (M2 ✗ → M3 ✓, row 803)**: `gold=1`, `m2_score=0.4559` → `m3_score=0.839` (`rating=3.0`, `verified=True`, `words=64`): *"Typo — I like the mug and use it every weekend when I drink coffee; however, I'm knocking off a star for the typo on &#34;world's&#34; that I just caught yesterday. I also knocked off a s..."*
- **Regressed (M2 ✓ → M3 ✗, row 3142)**: `gold=0`, `m2_score=0.3053` → `m3_score=0.8251` (`rating=5.0`, `verified=True`, `words=48`): *"This toilet brush is great! — This toilet brush is great. The plastic is a nice quality, looks very sturdy. The brush is black color inside and it is exactly what I was looking for. I like the idea with soap di..."*

### Beauty 2015–2018 (Cat. Shift) (M2 Wrong → M3 Right: **604** | M2 Right → M3 Wrong: **670**)
- **Fixed (M2 ✗ → M3 ✓, row 748)**: `gold=1`, `m2_score=0.4282` → `m3_score=0.8974` (`rating=3.0`, `verified=True`, `words=121`): *"The wefts weren't cut and it wasn't as full as I would have liked. I am not really into installing all 3 ... — Overall, I would say the hair is okay.  I ordered 1/2/18 and have officially had the hair installed approximately a month now.  It hasn't tangled, still soft but it is beginning to..."*
- **Regressed (M2 ✓ → M3 ✗, row 1989)**: `gold=1`, `m2_score=0.6118` → `m3_score=0.2317` (`rating=1.0`, `verified=True`, `words=14`): *"One Star — There was only one pair even though it said quantity of 3..."*
