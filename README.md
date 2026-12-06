# Freight rate prediction

Predict the posted price of a US freight load in dollars. The submission covers **12,000 November–December 2025 loads** plus a **31-day fixed-lane December scenario**. Both files passed the unchanged organizer-provided `score.py`. The scorer checks format and generates a chart; it does **not** reveal hidden-label accuracy.

**Result:** On 9,523 later, labeled loads (September–October), the selected model achieved **$106.00 mean absolute error (MAE)** versus **$229.10** for a distance × equipment-median-rate baseline, a **53.73% reduction**. The official November–December error is unknown.

## Review the deliverables

| File | Purpose |
|---|---|
| [`validation_predictions.csv`](validation_predictions.csv) | Final submission: exactly `load_id,predicted_rate`, matched by ID, in template order |
| [`december_predictions.csv`](december_predictions.csv) | All seven original scenario columns; only the rate is filled |
| [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) | Official chart generated from the scenario CSV |
| [`freight.py`](freight.py) | Cleaning, train-only transformations, features and estimators |
| [`run.py`](run.py) | Date splits, model comparison, holdout analysis, refit, prediction and scorer invocation |
| [`results/`](results/) | Full-precision fold/pooled metrics, holdout slices, quote stability, input hashes and data audit |
| [`verify_submission.py`](verify_submission.py) | Independent check of the exact output schema, row count, template order, original validation IDs and rates (no third-party dependencies) |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | Seven synthetic contract tests; no original data needed |

## Reproduce from the assessment files

Tested with **64-bit CPython 3.13.5, CPU, Linux**. Use the pinned packages; no GPU, API keys, network features or external pricing dataset are needed. The example below uses Conda but a Python 3.13 virtual environment also works. Run from the repository root.

```shell
conda create -n spotter-freight python=3.13.5 -y
conda activate spotter-freight
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Extract the organizer's archive **outside the repository**. Point `--data` at the folder containing `train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv` and the original `score.py`. The loader also accepts the underscore filenames and `data/` layout in the brief. Use quotes for paths with spaces.

```shell
python run.py --data "../Requested" --out reproduced
```

The brief uses `data/train_test.csv`; the supplied ZIP calls the same file `Requested/train-test.csv`. Likewise, `validation_predictions_template.csv` and `december_chart_inputs.csv` use hyphens in the ZIP. **Do not rename or edit the originals.** A reviewer can use either layout. `validation.csv` is a prediction input, not a test set with known outcomes.

After the run, independently compare the exported rows against both original validation files:

```shell
python verify_submission.py --data "../Requested" --predictions reproduced/validation_predictions.csv
```

The instructions above reproduce all experiments; to check only the committed submission, omit `--predictions` from this last command. Expected: `PASS: exactly load_id,predicted_rate; all 12,000 unique input IDs in template order; all rates finite and positive.`

Windows example (replace the path with the actual extracted folder):

```powershell
python run.py --data "D:\Spotter\Requested" --out reproduced
```

The runner executes the organizer's unmodified scorer as its last step. When `score.py` is elsewhere, pass `--scorer "path/to/score.py"`. To check the committed predictions **without retraining**, run just the scorer:

```shell
python "../Requested/score.py" --predictions validation_predictions.csv --december-predictions december_predictions.csv --output-dir reproduced/scorer_results
```

Expected terminal messages: `Validated 12,000 final predictions.` and `Validated 31 fixed December predictions.` The script leaves the originals untouched. Output is written under `--out`. The private input files and organizer's scorer are deliberately not redistributed. Input SHA-256 hashes identify the exact data release in `results/audit.json`.

## Data and feature decisions

* **Total price versus price per mile.** Predict `posted_rate / distance` in training and multiply by miles at inference. Development median price per mile is $2.50 on loads up to 500 miles and $1.95 above 1,500 miles. Log-mileage and piecewise-linear terms capture that relationship. Selection and reporting use **total load dollars**, not dollars per mile.
* **Quality checks.** 48,000 labeled rows; no duplicate IDs or duplicate non-ID feature rows. There are 300 missing and 292 nonpositive weights and 374 missing market indices. Keep every positive target, including rare expensive loads. Treat invalid weights as missing, add an indicator, and fill from training equipment medians (then global median). No unsupported sign correction. Duplicate IDs, invalid dates, or nonpositive/missing distance or target raise errors.
* **Point-in-time features.** Coordinates, direction, origin and destination, directed lane, coarse geographic zones, equipment/weight, weekday, month end and a quarter-end ramp. Fit encoders, coordinate lookups and medians on the training prefix only. Unknown categorical levels can fall back to shared geographic and distance features. Use a supplied market index only under the assumption it is known at quote time. Missing market values use the training prefix's last 28 days of weekday medians (then its overall median).
* **Unstable quote feature.** Monthly Spearman correlation between `quote_signal` and realized price per mile was +0.97 in March, −0.96 in April and −0.02 in August. Provenance is unspecified; this is evidence of instability, not proof of leakage. It is excluded from the submitted model. Adding it to the calendar/geography additive model worsened pooled MAE from $101.40 to $124.45. `load_id` is only a key, never a feature.

## Experiment design

Three disjoint two-month evaluation windows mirror the two-month submission horizon. There is no random row split, and a date never appears on both sides of one split. The candidate with the lowest **pooled total-price MAE** across the three windows wins; months are weighted by row count. Multiple feature specifications were explored before the September cutoff, so the later local holdout is the more independent check. The quote probe is a sensitivity analysis, not a selection candidate.

| Role | Training dates (2025) | Evaluation dates | Train rows | Evaluation rows |
|---|---|---|---:|---:|
| Selection 1 | Jan–Feb | Mar–Apr | 9,255 | 9,855 |
| Selection 2 | Jan–Apr | May–Jun | 19,110 | 9,696 |
| Selection 3 | Jan–Jun | Jul–Aug | 28,806 | 9,671 |
| Local holdout | Jan–Aug | Sep–Oct | 38,477 | 9,523 |
| Final refit | Jan–Oct | Nov–Dec (unlabeled) | 48,000 | 12,000 |

| Eligible model | Pooled MAE | Eligible model | Pooled MAE |
|---|---:|---|---:|
| **Blended RPM** | **$94.76** | Boosted trees | $114.11 |
| Recent-level additive | $97.77 | Robust additive + trend | $130.91 |
| Robust additive | $101.36 | Ridge | $131.38 |
| Calendar + geography | $101.40 | Equipment median | $206.56 |

**What won.** Fixed blend of 75% recent-level additive regression and 25% LightGBM. The first component is ridge regression with six Huber-style reweighting fits; recent level is the median training residual over the last 28 days. The second uses 380 Huber-loss trees, learning rate 0.055 and 31 leaves. Both predict price per mile and neither uses the quote signal. The additive model limits the influence of exceptional targets. The trees capture interactions; the blend reduced July–August MAE to $90.26 versus $105.87 for the additive component and $110.21 for trees. The blend was **not** best in every fold. Hyperparameters and blend weights are fixed in source, not tuned on the local holdout.

## What the holdout says

| Metric | Selected blend | Equipment baseline |
|---|---:|---:|
| MAE | $106.00 | $229.10 |
| Median absolute error | $35.55 | $115.72 |
| 90th percentile absolute error | $123.30 | $476.40 |
| RMSE | $633.05 | $670.66 |
| WAPE (sum absolute error / sum actual rates) | 4.43% | 9.58% |
| Signed mean error (prediction − actual) | −$75.42 | +$40.93 |
| R² | 0.828 | 0.807 |

The largest 1% of holdout errors produced **49.0% of total absolute error**. The mean is biased low; typical-load accuracy is not a guarantee against severe underquotes. September MAE was $91.91; October's was $119.56. The approximate 95% paired day-bootstrap interval for mean improvement is $117.52–$128.38 per load (2,000 resamples of the 61 observed days; it does not quantify future regime uncertainty).

**New lanes.** Eight cities are new in November–December, affecting 1,447/12,000 loads; 1,461 have an unseen directed lane. A separate stress fit removed eight known cities from the January–August training set. On the same 2,288 later loads, MAE was $99.95 with cities withheld versus $96.81 with cities available. It is a proxy, not a measured score on the eight actual new cities.

## December scenario

![Official fixed-lane December chart](scorer_results/candidate_december.png)

Lexington → Fort Wayne; 360 miles; Dry Van; 32,000 lb. Only the input date changes. With no supplied coordinates, the model uses its training city lookup. With no supplied market index, it uses the training-only weekday fallback. It uses no November–December labels, future daily market averages, hand-drawn adjustments or explicit holiday premium. The model gives **$828.01 on Dec 1**, **$871.73 on Dec 31** and **$848.77 on average**. Weekly oscillations and the quarter-end rise are learned calendar effects, not proof of realized holiday demand. Removing the same extra fields from all local holdout rows gave $100.57 MAE; that is a schema stress test, not evaluation of this specific December lane.

## Scope and attribution

Assessment brief, input data, template and charting/scoring specification: Spotter, candidate materials. AI assistance was used for implementation, experiment execution and report drafting. All numeric results above are from running the supplied repository workflow, not from external benchmarks. No official rank, final interview outcome or hidden-set accuracy is claimed.
