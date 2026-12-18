# CreditScoringML

[![tests](https://github.com/BehruzMaxmudov1203/CreditScoringML/actions/workflows/tests.yml/badge.svg)](https://github.com/BehruzMaxmudov1203/CreditScoringML/actions/workflows/tests.yml)

## 1. Overview

CreditScoringML is a reproducible binary-classification benchmark for loan default on the data bundled with this repository. It compares four scikit-learn model families against a prevalence baseline under a leakage-safe protocol. It calibrates the selected model's probabilities and measures the trade-off between missed defaults and unnecessary reviews at a frozen threshold. The project began as a set of exploratory notebooks with leakage problems. It was rebuilt as a tested Python package after a technical audit ([audit](reports/audit.md)).

**Scope.** This is a methodological research project on one educational data snapshot whose original creator and licence are unverified. It is not a validated credit-scoring system, it is not calibrated to any country or lender, and it must not be used for lending decisions.

## 2. Research question

Using eight financial, employment, and loan attributes, how well can a model **rank** applications by risk of the bundled `default` label and **estimate its probability**, when every modelling decision is made without the test set? What does a recall-oriented review threshold cost in false positives?

## 3. Dataset and provenance limitations

The four source tables join one-to-one into 89,999 records, of which 4,594 (5.10%) are labelled as defaults.

**Dataset source.** The dataset was obtained from the course materials of Anvar Narzullaev's Data Science course, and was used for learning and project development. The original dataset creator, publication source, licence, and redistribution permissions have not been independently verified. The dataset is therefore used here for educational and experimental purposes, and no claim is made that it represents real or production banking data.

| Provenance question | Status |
| --- | --- |
| Immediate source (how the data reached this project) | Course materials of Anvar Narzullaev's Data Science course (author's account) |
| Original creator or publisher | Unknown; not independently verified |
| Licence and redistribution permissions | Unknown; not independently verified |
| Real or synthetic records | Unknown |

The collection period, country, default definition, and outcome horizon are also undocumented. Several verified patterns are consistent with a constructed teaching dataset: a column named `random_noise_1`, evenly distributed spelling variants, and injected currency formatting. None of these proves its origin.

Full datasheet, covering every column, the joins, cleaning rules, exclusions, fingerprints, and facts versus assumptions: **[data/README.md](data/README.md)**.

## 4. Target and features

- **Target:** `default` (0 or 1) from `application_metadata (2).csv`. The model estimates the probability of this label, which is not a regulatory probability of default.
- **Features (allow-list):** `annual_income`, `employment_length`, `employment_type` (from `demographics.csv`); `existing_monthly_debt`, `credit_utilization`, `revolving_balance` (from `financial_ratios.jsonl`); `loan_amount`, `loan_type` (from `loan_details.xlsx`).
- **Missing values:** `employment_length` 2,253 rows and `revolving_balance` 1,377 rows. All other cells are complete.
- **Not verified:** that each feature was known at application time. `loan_amount` and `loan_type` may describe the booked loan rather than the request.

Identifiers, demographic attributes (age, education, marital status, dependants), servicing behaviour, loan terms set during underwriting, and derived ratios are excluded. The legacy `merged.csv` is excluded because it contains a target-encoded feature computed from all labels.

## 5. Data preparation

1. Load the four tables and require identical, unique customer keys and valid binary labels.
2. Parse currency text (`$74,000`) with fixed rules. Reject malformed or out-of-range values with the column name and row positions; nothing is silently coerced. Map 16 employment-type and 12 loan-type spellings to 4 and 3 canonical levels.
3. Inside the model pipeline, refitted on every training fold: median imputation and standardization for numbers; a reserved missing level and one-hot encoding for categories. Categories not seen in training are encoded as all zeros.

## 6. Experimental protocol

```
89,999 records ──stratified split, seed 42──┬─ train 53,999 (60%) ── 5-fold stratified CV: model + hyperparameter choice (AP)
                                            │                     └─ out-of-fold scores: fit sigmoid calibrator
                                            ├─ validation 18,000 (20%) ── choose raw vs calibrated (Brier) and threshold (max F2)
                                            └─ test 18,000 (20%) ── scored once, after all decisions are frozen
```

- Preprocessing is part of each pipeline, so no statistic is learned from a held-out fold, validation, or test.
- The test split is used only for final reporting. An end-to-end test on synthetic data re-runs training with the test rows' features and labels scrambled and checks that the fitted model, selections, and threshold are byte-identical.
- All randomness is seeded, and model fitting is single-threaded for determinism.

## 7. Models compared

| Family | Search grid (each with and without balanced class weights) |
| --- | --- |
| Class-prior baseline | none |
| Logistic regression | C ∈ {0.1, 1.0} |
| Decision tree (min leaf 100) | max depth ∈ {4, 8} |
| Random forest (100 trees, min leaf 15) | max depth ∈ {8, 14} |
| Histogram gradient boosting (100 iterations, min leaf 100) | max leaf nodes ∈ {7, 15} |

## 8. Model selection

Each model family was cross-validated on the training split, and the configuration with the highest mean cross-validated average precision (AP) was selected.

| Best configuration per family | CV AP (mean ± SD) | CV ROC-AUC |
| --- | ---: | ---: |
| **Histogram gradient boosting**, balanced weights, 7 leaves (selected) | **0.1770 ± 0.0095** | 0.7586 ± 0.0075 |
| Random forest | 0.1744 ± 0.0071 | 0.7550 ± 0.0058 |
| Logistic regression | 0.1706 ± 0.0113 | 0.7590 ± 0.0072 |
| Decision tree | 0.1486 ± 0.0052 | 0.7278 ± 0.0088 |
| Class-prior baseline | 0.0510 | 0.5000 |

The top three families differ by less than one fold standard deviation, so the selection is not decisive. Logistic regression would be an equally defensible, more interpretable choice. [All 17 configurations](reports/reference/cv_results.csv)

## 9. Evaluation metrics

- **Average precision (AP)** is the primary metric. Precision is measured among flagged cases, so AP reflects the class imbalance. An uninformative score has AP equal to the prevalence (0.051).
- **ROC-AUC** is a secondary ranking metric. It is insensitive to imbalance, so on its own it hides how many false alarms a threshold produces.
- **Brier score and log loss** measure probability quality. Brier skill is measured against a constant equal to the training prevalence.
- **Precision, recall, F1, F2, and the confusion matrix** are reported at the frozen threshold and at 0.5.
- **Uncertainty:** 95% class-stratified bootstrap intervals (500 resamples) on test, conditional on the fitted model.

Why each metric matters and what it cannot show: **[reports/evaluation.md](reports/evaluation.md)**.

## 10. Results (held-out test, 18,000 rows, 919 defaults)

| Metric | Score | 95% bootstrap interval | Uninformative level |
| --- | ---: | --- | ---: |
| ROC-AUC | **0.7632** | 0.7491–0.7803 | 0.5 |
| Average precision | **0.1742** | 0.1575–0.1959 | 0.0511 |
| Trapezoidal PR-AUC | 0.1734 | — | — |
| Brier score (calibrated) | 0.0455 | skill 6.2% (5.2–7.1%) vs constant | 0.0485 |

AP is 3.4 times the prevalence baseline. Test performance is consistent with cross-validation (CV AP 0.177) and validation (AP 0.177, ROC-AUC 0.756).

![Held-out ROC, precision–recall, calibration, and confusion matrix](reports/reference/evaluation.png)

**Interpretation of features.** Permutation on validation reduced AP most for `annual_income` (−0.109) and `loan_amount` (−0.065). This describes how the fitted model behaves, not causal effects, and correlated features share importance. [Permutation importance](reports/reference/permutation_importance.csv) · [Logistic coefficients](reports/reference/logistic_coefficients.csv)

## 11. Calibration and threshold analysis

- **Calibration.** Balanced class weights inflate the raw scores (mean 0.40 against an observed rate of 0.051). Sigmoid calibration fitted on out-of-fold training scores brings the mean to 0.0516 on test, reduces the Brier score from 0.193 to 0.0455, and leaves the ranking unchanged. The high-score tail is sparse: in the 30–50% band, 65 test cases had an observed default rate of 49% against a mean score of 35%.
- **Threshold.** The threshold 0.0605 was chosen on validation to maximise F2, and was not tuned on test.

| Test, threshold 0.0605 | Precision | Recall | F1 | Flagged | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected on validation | 0.119 | 0.641 | 0.201 | 4,957 (27.5%) | 589 | 4,368 | 330 | 12,713 |
| 0.5 for comparison | 0 | 0 | 0 | 0 | 0 | 0 | 919 | 17,081 |

The selected threshold catches 64% of defaults, but precision is low: about 8.4 reviews per default found, and 330 defaults are still missed. Those misses are concentrated in high-income applicants; none of the 54 defaults in the top income quartile was flagged. For calibrated scores, this threshold behaves as if a missed default cost 15.5 times an unnecessary review. That ratio follows from the F2 choice, not from business data. Threshold trade-offs, subgroup errors, robustness tests, and the income investigation: [validation.md](reports/validation.md) · [income_study.md](reports/income_study.md)

## 12. Limitations

- **Provenance and label.** The data came from course materials, but its original creator, licence, default definition, and horizon are unknown or unverified. Scores are probabilities of the bundled label within this snapshot.
- **Leakage cannot be ruled out.** Application-time availability is unverified for all eight features. There are no timestamps, so temporal validation is impossible and the random holdout cannot detect drift.
- **No external validity.** The results have not been validated for any country, lender, or period, including Germany or the EU.
- **Modest ranking and low precision.** ROC-AUC is 0.76 and precision at the selected threshold is 12%. Model-family differences are within noise.
- **Fairness is unassessed.** Error rates differ sharply by income quartile. Demographic analysis was not performed because authorization and provenance are undocumented.
- **No decision analysis.** F2 is a research choice. There are no costs, review capacity, or intervention effects to justify an operating policy.

## 13. Reproducibility and evidence status

| Item | Status |
| --- | --- |
| Historical notebook experiments (removed) | **Flawed.** Preprocessing was fitted before splitting, test data was used for early stopping and model choice, and a label-derived feature was included. The best saved score (ROC-AUC 0.807) is not valid. |
| "ROC-AUC 0.87" in the original README | **Unverified.** No evidence was found, and the claim was removed ([audit](reports/audit.md#the-historical-roc-auc-claim)). |
| Corrected reference experiment | The protocol above. All published reports in `reports/` come from it. |
| Confirmed results | Re-run from a clean environment on 2026-12-18 (macOS x86_64, Python 3.12.10, pinned requirements). The model file hash and every published CSV and PNG in `reports/reference`, `reports/validation`, and `reports/income_study` were reproduced bit for bit, as were both diagnostic manifests. `reference/metrics.json` matched in every value; only the recorded OS patch version differed. |
| Not verified | The data's original creator, licence, redistribution permissions, and label definition; feature timing; any external or temporal validity; byte-identical results on other operating systems or CPU architectures. |

Every run records package versions, the configuration, and SHA-256 fingerprints of the four inputs. The validation step refuses to run unless the model reproduces the reference metrics (to 1e-10) and confusion matrices.

## 14. Installation

Python **3.12** is required: the pinned numpy 2.5 and scipy 1.18 need Python ≥ 3.12. Python 3.13 is untested. CPU only.

```bash
git clone https://github.com/BehruzMaxmudov1203/CreditScoringML.git
cd CreditScoringML
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # 69 tests, about 1 minute
```

`requirements.txt` pins the complete environment: four direct dependencies (numpy, pandas, scikit-learn, matplotlib), openpyxl for the Excel table, and their transitive requirements. Continuous integration runs the same test command on Ubuntu with Python 3.12 for every push and pull request ([workflow](.github/workflows/tests.yml)).

## 15. Training

`artifacts/` is not tracked by Git. **Train the reference model locally before running prediction or validation.**

```bash
python -m credit_scoring.audit                  # data inventory as JSON (compare with reports/data_audit.json)
python -m credit_scoring.train                  # about 3 minutes; writes artifacts/reference/
```

This writes `model.joblib` (preprocessing, model, calibration, and threshold), `metrics.json`, `cv_results.csv`, permutation importance, logistic coefficients, and the evaluation figures. Options: `--config experiment.toml`, `--data-dir data`, and `--output-dir artifacts/reference`. Existing outputs are never overwritten. To check byte-level reproduction, compare `shasum -a 256 artifacts/reference/model.joblib` with `model_sha256` in [reports/validation/manifest.json](reports/validation/manifest.json).

## 16. Validation and diagnostics

```bash
python -m credit_scoring.validate               # about 30 s; checks the model against reports/reference/metrics.json
python -m credit_scoring.income_study --validation-manifest artifacts/validation/manifest.json   # about 1 minute
```

`validate` writes calibration bins, threshold results, subgroup errors, distribution shift, robustness scenarios, a manifest, and two figures to `artifacts/validation/`. `income_study` writes the income-quartile analysis to `artifacts/income-study/`. The markdown reports in `reports/` were written from these outputs. If you run on a platform where the strict reproduction check fails, pass `--reference-metrics artifacts/reference/metrics.json` to both commands to validate your own run.

## 17. Batch prediction

```bash
python -m credit_scoring.predict --model artifacts/reference/model.joblib \
  --input examples/applications.csv --output predictions.csv
```

The input is a UTF-8 CSV with the eight feature columns in any order. Blank cells are imputed. Values are validated as in training, and an error names the offending column. The output keeps the input row order and has the columns `default_probability`, `flagged_for_review` (score ≥ threshold), and `threshold`. Load only model files you created: bundles are pickles, and they are checked for format version, scikit-learn version, feature schema, and class mapping. [Sample input (invented records)](examples/applications.csv)

## 18. Project structure

| Path | Purpose |
| --- | --- |
| `credit_scoring/data.py` | Source joins, the feature contract, cleaning and validation, and the split |
| `credit_scoring/models.py`, `train.py` | Pipelines, the candidate grid, CV selection, calibration, threshold, and the run record |
| `credit_scoring/evaluation.py`, `plots.py` | Metrics, operating points, bootstrap intervals, and figures |
| `credit_scoring/artifacts.py`, `predict.py` | Versioned model bundle, compatibility checks, and the batch scoring CLI |
| `credit_scoring/validate.py`, `validation_plots.py`, `income_study.py` | Second-stage diagnostics and the income investigation |
| `credit_scoring/audit.py` | Data inventory and the legacy leakage check |
| `tests/` | Unit, CLI, and end-to-end tests (synthetic data only) |
| `data/` | Four source tables, the legacy `merged.csv`, and the [datasheet](data/README.md) |
| `reports/` | Audit, evaluation notes, and published reference and diagnostic outputs |
| `notebooks/data_overview.ipynb` | Class balance and missingness via the training loader |
| `experiment.toml`, `requirements.txt` | Protocol settings and the pinned environment |

## 19. Licence and data-use notes

- **Code:** the repository does not yet include a licence file. Until the author adds one, default copyright applies.
- **Data:** the dataset was obtained from Data Science course materials (see [section 3](#3-dataset-and-provenance-limitations)). Its original creator, licence, and redistribution permissions have not been verified, and no right to reuse or redistribute it is implied. Whether the records describe real people is unknown. If they do, data-protection law (for example the GDPR) would govern any further processing.
- **Use:** the model and results are for research and education only and must not inform decisions about real applicants.
