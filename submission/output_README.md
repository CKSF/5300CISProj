# Output — test-set predictions, gold labels and scores

```
gold/<split>/test.jsonl              gold labels (id, label) for the 5 test sets, in scoring order
predictions/m2/                      simple baselines and the published baseline (one run each)
    all_zero, word_count, tf-idf, roberta              .<split>.jsonl
predictions/extension1/              RoBERTa arms, seeds 42/43/44 (dev files include labels)
    roberta_text, roberta_metadata, roberta_metadata_dann, and the length ablations
    roberta_{text,metadata}_512, roberta_{text,metadata}_head_tail, roberta_metadata_no_length
                                     .seed<s>.<split>.jsonl
predictions/extension2/              late fusion (late_text, late_text_clean: .seed<s>.<split>.jsonl),
                                     meta_lr, meta_lr_clean, tfidf_exposure (.<split>.jsonl), fusion_weights.json
results/                             FINAL_RESULTS.md, results.json, tables.tex, error-analysis files
```

`<split>` is one of `electronics_2015_2018` (in distribution), `shift_electronics_2021`,
`shift_books_2015_2018`, `shift_home_kitchen_2015_2018`, `shift_beauty_2015_2018`.
Best system: `predictions/extension2/late_text.seed<s>.<split>.jsonl` (late fusion, exposure features).

## Score one file

From this `output/` directory:

```bash
python ../code/milestone2/score.py --predictions predictions/extension2/late_text.seed42.shift_books_2015_2018.jsonl \
                                   --gold gold/shift_books_2015_2018/test.jsonl
```

Output:

```
SCORE_OUTPUT_PLACEHOLDER
```

## Score everything (all tables in the report)

```bash
python ../code/milestone3/final_eval.py --data-dir gold --m2-dir predictions/m2 \
    --ext1-dir predictions/extension1 --ext2-dir predictions/extension2 --out-dir rescored
```

This writes `rescored/FINAL_RESULTS.md`, identical to `results/FINAL_RESULTS.md`. Its first table
(accuracy, %, mean ± SD over three seeds) begins:

```
TABLE_PLACEHOLDER
```
