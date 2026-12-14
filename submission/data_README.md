# Data

`data_m3.zip` contains every split used in the report (unzip it to get `data_m3/`):

| Directory | Role | Reviews |
|---|---|---|
| `electronics_2015_2018/{train,dev,test}.jsonl` | source (train / dev / in-distribution test) | 24,000 / 3,000 / 3,000 |
| `shift_electronics_2021/test.jsonl` | time shift | 5,000 |
| `shift_books_2015_2018/test.jsonl` | category shift | 5,000 |
| `shift_home_kitchen_2015_2018/test.jsonl` | category shift | 5,000 |
| `shift_beauty_2015_2018/test.jsonl` | category shift | 5,000 |
| `electronics_2012_2014/`, `electronics_2019_2020/` | other training windows (not used in the final report) | 24,000 / 3,000 each |
| `dann_auxiliary/<domain>.jsonl` | unlabeled title + text for the DANN arm, products disjoint from the test sets | 5,000 each |

Source: Amazon Reviews 2023 (Hou et al., 2024), https://amazon-reviews-2023.github.io/.
Label: 1 if a review has at least 3 helpful votes, 0 if it has none (1–2 votes are dropped); every
split is 50% positive. Splits are by product, and identical title + text pairs are removed across
splits. Each line is a JSON object with `id` (`category:product:user:timestamp`), `title`, `text`,
`rating`, `verified_purchase`, `helpful_vote`, `label`, `year`, `product`, `images`,
`rating_number` and `average_rating` (product statistics from the 2023 metadata snapshot).
`code/build_dataset.py` rebuilds the splits from the raw files.

Example (source train):

EXAMPLE_PLACEHOLDER
