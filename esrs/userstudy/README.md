# User study

Code for the web study and for its analysis.

| File | Contents |
|---|---|
| `tasks.py` | The three shopping tasks (ids match the CSV files) and the product slices of each condition. |
| `questionnaire.py` | The 20 questionnaire items (9 attitude items, 4 items for condition C only, 7 demographic and control items) and their validation. |
| `store.py` | SQLite storage, schema version 2: participants, impressions, clicks, item-level responses. |
| `app.py` | Flask web app for participants. |
| `analysis.py` | Analysis of the CSV files or of an app database. |
| `run_analysis.py` | Command-line wrapper for `analysis.py`. |
| `run_study_app.sh`, `run_analysis.sh` | Shell wrappers that start from the repository root. |

## Conditions

- **A**: relevance ranking only (alpha = 1), no explanations.
- **B**: sustainability-aware ranking (alpha = 0.6), no explanations.
- **C**: the ranking of B plus rule-based explanations.

In the app, every participant of a condition sees the same 10 items per task. Only the order of the product grid is randomized. Participants are allocated to the condition with the fewest started participants; ties are broken at random. Participants who never submit the questionnaire keep their allocation but are excluded from the analysis.

## Running the web app

From the repository root (or with `./esrs/userstudy/run_study_app.sh`):

```
ESRS_DB=esrs_userstudy.sqlite python3 -m esrs.userstudy.app
```

Then open http://127.0.0.1:5000/.

- The first request builds the product slices from `esrs/data/catalog.csv` and `esrs/data/users.json`. This trains the item encoder with the offline pipeline's settings (NumPy backend, or torch when installed). The slices of a new run therefore show the products of the current catalog file, and not the products of the study that produced the CSV files below.
- The database is created on the first start. To start a new study, stop the app and move the database file aside. The app refuses a database with another schema version, and there is no reset route.
- `ESRS_SECRET` sets the session secret. Without it, a random secret is used and sessions do not survive a restart.
- Run the app with `python3`, not `python3 -I`: isolated mode leaves the working directory off `sys.path`, so the package cannot be imported.

## Measures and tests (`analysis.py`)

- **CTR** of a participant: clicks on green items divided by green items shown, over the three tasks. An item is green when its eco-score is above 0.7. A participant who saw no green item has an undefined CTR and is excluded from the CTR tests; the output reports how many.
- **Purchase intention, trust, perceived transparency**: the mean of the three 5-point Likert items of each construct. A construct is missing if any of its items is missing.
- **Tests**: two-sample t-tests for B vs A, C vs B and C vs A. Student's t (equal variances) is the primary test; Welch's t is printed as a sensitivity check. The Bonferroni threshold is 0.05 / 3 = 0.0167. Cohen's d uses the pooled standard deviation. A one-way ANOVA is printed for each measure.
- **Exploratory** condition-C ratings (persuasiveness, specificity, coherence, fidelity) are printed descriptively and are not tested.

## Analyzing the data

```
./esrs/userstudy/run_analysis.sh                     # the CSV files in esrs/data
./esrs/userstudy/run_analysis.sh /path/to/study.sqlite   # a study database (read-only)
python3 -m esrs.userstudy.run_analysis --data DIR   # another folder of CSV files
```

The analysis reads a database read-only and never creates or changes a file.

## The CSV files in `esrs/data`

`user_study_participants.csv` (150 rows, 50 per condition), `user_study_items.csv` (4,500 item impressions: 150 participants x 3 tasks x 10 slots) and `user_study_qualitative.csv` (1,500 rows of condition-C ratings, one per item). The CSV files hold age, gender and country only. Shopping frequency, sustainability attitude, device and prior exposure are not included.
