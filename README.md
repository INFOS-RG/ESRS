# ESRS: offline experiment and user-study analysis

Code and data for the offline evaluation of an explainable, sustainability-aware recommender (ESRS) and for the analysis of its user study. The offline experiment runs on a catalog of 5,000 Amazon products with modeled environmental attributes and 1,000 simulated user histories. The package also contains the web app and the analysis of the user study.

## Contents

| Path | Contents |
|---|---|
| `reproduce.sh` | Runs every step below and writes all results to `esrs/results/`. |
| `requirements.txt` | Python packages, with the versions used for the results. |
| `esrs/` | The package (`python -m esrs.<module>`). |
| `esrs/data/` | The input files that the code reads (listed below). |
| `esrs/results/` | Results produced by `reproduce.sh`. |
| `esrs/userstudy/` | The web study, the questionnaire and the analysis. See `esrs/userstudy/README.md`. |
| `tests/test_protocol.py` | Unit tests for the formulas and the protocol. |

## Setup

```
pip install -r requirements.txt
```

The code was run with Python 3.12 and the package versions in `requirements.txt`.

## Reproducing the results

```
python -m esrs.datacheck              # validate esrs/data and report how each file is used
python -m unittest discover -s tests -v
./reproduce.sh                        # offline runs, summary, tables, figures, user-study analysis
```

`reproduce.sh` takes about 10 minutes on one CPU core. A second run writes identical numbers, except for the timing fields (`runtime_s`, `inference_ms_median`).

## Individual commands

```
python -m esrs.experiment [--seed 42]                    # one run with a printed report
python -m esrs.esrs_offline_multiseed [--seeds 1,2,3] [--force]
python -m esrs.summarise esrs/results/offline            # mean +- SD over seeds, paired tests
python -m esrs.esrs_make_tables esrs/results/offline     # LaTeX table bodies -> esrs/results/tables
python -m esrs.esrs_make_figures esrs/results/offline    # figures -> esrs/results/figures
python -m esrs.userstudy.run_analysis                    # user-study analysis
./esrs/userstudy/run_study_app.sh                        # the participant web app
```

The multi-seed driver writes one JSON file per seed to `esrs/results/offline/`. Existing files are kept unless `--force` is given.

## Manuscript tables and figures

| Manuscript | Produced by | File |
|---|---|---|
| Table 5 (dataset) | `esrs_make_tables` | `esrs/results/tables/tab_dataset_body.tex` |
| Tables 6 and 7 (systems, paired differences) | `esrs_make_tables` | `tab_offline_body.tex`, `tab_paired_body.tex` |
| Table 8 (alpha sweep) | `esrs_make_tables` | `tab_alpha_body.tex` |
| Table 9 (categories) | `esrs_make_tables` | `tab_category_body.tex` |
| Table 10 (relevance sources and eco-score control) | `esrs_make_tables` | `tab_sources_body.tex` |
| Table 11 (robustness checks) | `esrs_make_tables` | `tab_sens_body.tex` |
| Numbers quoted in the text | `esrs_make_tables` | `tables/text_numbers.txt` |
| Figures 1 and 2 (schematics) | `esrs_make_figures` | `fig_architecture`, `fig_interface` |
| Figures 3 to 5 | `esrs_make_figures` | `fig_offline_quality`, `fig_alpha_sweep`, `fig_category_wise` |
| Table 12 and Figure 6 (user study) | `userstudy.run_analysis`, `esrs_make_figures` |

Each table body is the part between `\midrule` and `\bottomrule` (the sources table also has its own header). Figures are written as PNG and PDF.

## Data

### Catalog (`esrs/data/catalog.csv`)

- 5,000 Amazon products from the Amazon Reviews 2023 metadata: Electronics 2,200, Home Goods 1,600, Clothing 1,200. `item_id` is the row number and must be 0 to 4999 in file order. Real fields: `asin`, `title`, `store`, `price`, `description`, `features`, `average_rating`, `rating_number`.
- Four environmental attributes: `carbon_footprint_raw`, `recycled_material_pct`, `energy_efficiency_tier` and `running_cost`. Amazon metadata contains no such fields. These values are modeled estimates that were attached to the products. They are not measured and not verified for the individual products.

### Histories (`esrs/data/users.json`)

- 1,000 users with 20 to 120 interactions each (43,700 in total, mean 43.7), given as item ids. The same item can occur more than once in a history.
- The histories are simulated, not recorded. Each user interacts with one category. Within the category, items are drawn with Zipf weights (exponent 1.2) over the item position. The popularity of an item falls with its position (log-log slope -1.21 over the first 30 items of each category) and is unrelated to its Amazon rating count. `python -m esrs.datacheck` prints these checks.

### Association between eco-score and simulated popularity

In this catalog the eco-score decreases with the item position (Spearman correlation -0.54 to -0.59 within the categories), so the simulated popularity is associated with the eco-score (Spearman correlation 0.35 between the eco-score and the number of interactions of an item). Promoting green items therefore also promotes popular items, and the accuracy of the sustainability-aware ranking is higher than that of the relevance-only ranking. The experiment includes a control that permutes the eco-score within each category (`control_eco_permuted` in the seed files, lower block of Table 10) and reports the accuracy change without this association.

## Experiment protocol

### Derived quantities

- **Eco-score.** Within each category, `cf = 1 - minmax(carbon footprint)`, `rm = minmax(recycled share)`, `ee = minmax(energy tier)`, and `Eco = 0.5 cf + 0.3 rm + 0.2 ee`.
- **Green item:** `Eco > 0.7`.
- **Saving:** `sav = max(0, median running cost of the category - running cost)`.
- **Sustainability-oriented user:** at least 30% of the user's history items are green.
- **Sustainable popularity:** `pop_s(i)` counts the interactions with item `i` by sustainability-oriented users, divided by the maximum count in its category.
- **Explanation type** of an item, in priority order: environmental if `Eco > 0.7`; economic if `sav > 10`; social if `pop_s > 0.65`; otherwise transparent.

### Item encoder

- Input (135 values): a category one-hot (3), the normalized price (1), the within-category normalized `cf`, `rm` and `ee` (3), and a 128-value block of word counts from the title and description, indexed by vocabulary position modulo 128 and unit-normalized.
- Autoencoder 135 - 256 - 128 - 256 - 135, with ReLU, a linear 128-value code layer and a sigmoid output. Loss: mean squared error. Optimizer: Adam, learning rate 1e-3, batch 64, at most 200 epochs, early stopping with patience 20 on a 10% validation split of the items. The code layer gives the item embedding.
- Each seed trains two encoders: the full encoder, and one with the three sustainability inputs set to zero. The second one is used for the ablation and for the eco-score control.

### Ranking

- The user vector is the mean of the embeddings of the user's history items, excluding the held-out positives, normalized to unit length.
- Relevance is the cosine between the user vector and the item embedding.
- **ESRS** ranks by `Score = alpha Rel + (1 - alpha) Eco` with `alpha = 0.6`, fixed before the runs. An alpha sweep from 0 to 1 is reported on validation and test users, for description only.
- **Std RS** ranks by relevance alone.
- **PostFilter** ranks by relevance, then replaces the first 5 positions with the highest-eco candidates that are not among its top 10.
- Ties are broken by a random column order per user, drawn separately for every user, so ties do not favor the held-out positives.

### Split and candidates

- Users are permuted with the seed: 700 for training, 150 for validation, 150 for test. Validation and test users with fewer than 12 distinct items are dropped.
- For each user, 11 held-out positives are drawn from the distinct items of the history. 89 negatives are drawn uniformly from the items the user never interacted with. Each user therefore ranks 100 candidates.
- The held-out positives are removed from the user vector and from the history matrices.
- The matrix-factorization baseline uses the item factors of a rank-32 SVD of the training users' histories. Each user's vector is the fold-in of the user's history.
- The catalog and the histories are fixed. A seed changes the encoder training, the user split, the held-out positives and the negatives.

### Metrics

Computed on the top 10 of the 100 candidates:
- **P@10** = hits / 10; **R@10** = hits / 11.
- **NDCG@10** with binary gains; the ideal DCG places the positives in the first 10 positions.
- **AvgEco**: the mean eco-score of the list. **GIR**: the share of list items that are green.

`esrs/summarise.py` reports mean and standard deviation over seeds, and paired t-tests of ESRS against each baseline.

### Additional analyses

- **Relevance sources:** popularity and matrix-factorization relevance, and the content-based relevance with per-user min-max scaling, each compared at `alpha = 1` and `alpha = 0.6`.
- **Encoder ablation:** the encoder without the three sustainability inputs.
- **Eco-weights:** equal weights, (0.2, 0.3, 0.5) and carbon footprint only. The green threshold is then the upper-quartile boundary of each weighted eco-score.
- **Category-wise results:** each test user is assigned to the category with most items in the history.
- **Eco-score control:** the eco-score is permuted within each category. Content-based relevance comes from the encoder without sustainability inputs. Lists are scored and counted as green with the permuted eco-score.
- **Full-catalog ranking:** all 5,000 items except the remaining history are ranked and the 11 held-out items are the positives.

### What each seed file contains

Each `seed<k>.json` holds: dataset statistics (`stats`); the test metrics of the three systems (`test`), with per-user values (`peruser`); the alpha sweep (`sweep`); category-wise results (`category`); the share of explanation types (`expl_types`, `expl_types_std`); the relevance-source analysis (`sources`); the encoder ablation (`enc_no_sust`); the eco-weight sensitivity (`eco_weights`); the eco-score control (`control_eco_permuted`); the full-catalog ranking (`full_catalog`); and the runtime of one ranking.

## Results folders

| Path | Contents |
|---|---|
| `esrs/results/offline/seed1.json` to `seed10.json` | One result file per seed. |
| `esrs/results/summary.txt` | Mean and standard deviation over seeds, and paired tests. |
| `esrs/results/tables/` | LaTeX table bodies and `text_numbers.txt`. |
| `esrs/results/figures/` | The figures, as PNG and PDF. |
| `esrs/results/userstudy_analysis.txt` | Output of the user-study analysis. |

## Data files

Each file below is read by the code. `python -m esrs.datacheck` reports an error for any other file in `esrs/data/`.

| File | Read by |
|---|---|
| `catalog.csv` | `data.load_catalog_csv`, `data.prepare_catalog` |
| `users.json` | `data.load_user_histories` |
| `user_study_participants.csv` | `userstudy.analysis` |
| `user_study_items.csv` | `userstudy.analysis`, `esrs_make_figures` (user-study figure) |
| `user_study_qualitative.csv` | `userstudy.analysis` (data checks only) |