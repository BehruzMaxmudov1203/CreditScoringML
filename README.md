# CreditScoringML

CreditScoringML is a reproducible binary-classification study of loan default on the data bundled with this repository. It compares four scikit-learn model families against a prevalence baseline, estimates default probabilities, and measures the trade-off between missed defaults and unnecessary reviews. [GitHub repository](https://github.com/BehruzMaxmudov1203/CreditScoringML)

## Problem and data

Given eight financial, employment, and loan attributes, estimate the probability that the bundled label `default` is 1. The benchmark joins 89,999 records, one per supplied customer key. There are 4,594 positive labels (5.10%). The repository is the verifiable source of the files. The upstream provider, whether the main data is real or synthetic, the sampling period, the dataset license, and the definition and observation window of default are undocumented.

| Bundled input | Use |
| --- | --- |
| `application_metadata (2).csv` | Customer reference and binary default label |
| `demographics.csv` | Annual income, employment length, and employment type |
| `financial_ratios.jsonl` | Existing monthly debt, credit utilization, and revolving balance |
| `loan_details.xlsx` | Loan amount and loan type |

The joins have complete one-to-one customer coverage and no duplicate predictor rows. Employment length is missing in 2,253 rows and revolving balance in 1,377. The historical `merged.csv` includes an account-status encoding built from full-dataset label averages. The benchmark excludes this file, customer identifiers, geographic and demographic attributes such as age, education, and marital status, and fields whose timing or derivation is especially unclear. See the [technical audit](reports/audit.md) and [data inventory](reports/data_audit.json).

## Methodology

1. Validate keys, labels, numeric ranges, and the feature schema. Normalize currency strings and known category aliases with fixed rules.
2. Make a seeded, stratified 60/20/20 split by customer. The reference experiment uses seed 42 and five stratified training folds.
3. Fit a `Pipeline` and `ColumnTransformer` inside each training fold. Impute numeric features with training medians, standardize them, and one-hot encode categories after filling blanks with a reserved value. The encoder supports previously unseen categories.
4. Choose model and hyperparameters by mean cross-validated average precision (AP). Report ROC-AUC as a second ranking metric. For each family, compare ordinary fitting with inverse-frequency class weights. Validation and test retain their original class proportions.
5. Fit sigmoid calibration from out-of-fold training scores and choose between raw and calibrated probabilities by validation Brier score. On validation, select the threshold that maximizes F2, which emphasizes recall. Break score ties in favor of the higher threshold. Freeze both decisions before test scoring.
6. Evaluate the fixed model on the test partition. Report AP and trapezoidal PR-AUC alongside Brier score and log loss. Report precision, recall, F1, and a confusion matrix at the chosen threshold and at 0.5. Stratified bootstrap intervals describe uncertainty conditional on this fitted model and the observed test class balance.

## Results

The split contains 53,999 training records (2,756 defaults), 18,000 validation records (919 defaults), and 18,000 test records (919 defaults).

### Training cross-validation

The table reports the best configuration within each family. Values are the mean ± standard deviation across five folds.

| Model | Average precision | ROC-AUC |
| --- | ---: | ---: |
| Histogram gradient boosting | **0.1770 ± 0.0095** | 0.7586 ± 0.0075 |
| Random forest | 0.1744 ± 0.0071 | 0.7550 ± 0.0058 |
| Logistic regression | 0.1706 ± 0.0113 | 0.7590 ± 0.0072 |
| Decision tree | 0.1486 ± 0.0052 | 0.7278 ± 0.0088 |
| Class-prior baseline | 0.0510 ± 0.00004 | 0.5000 ± 0.0000 |

Histogram gradient boosting with balanced class weights and seven maximum leaves was selected by mean AP. The fold scores are close for the leading models. [Full model comparison](reports/reference/cv_results.csv)

### Held-out test performance

| Metric | Score | 95% stratified bootstrap interval |
| --- | ---: | --- |
| ROC-AUC | **0.7632** | 0.7491–0.7803 |
| Average precision | **0.1742** | 0.1575–0.1959 |
| Trapezoidal PR-AUC | **0.1734** | — |

Sigmoid calibration reduced validation Brier score from 0.1920 to 0.0454. On test, it reduced Brier score from 0.1931 to 0.0455 and log loss from 0.5651 to 0.1781. Mean predicted default probability after calibration was 5.16%, compared with an observed 5.11%. ROC-AUC and AP were identical before and after calibration.

| Probability threshold | Precision | Recall | F1 | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.060486 (selected on validation) | 0.1188 | 0.6409 | 0.2005 | 12,713 | 4,368 | 330 | 589 |
| 0.5 | 0.0000 | 0.0000 | 0.0000 | 17,081 | 0 | 919 | 0 |

At the selected threshold, 4,957 of 18,000 cases (27.5%) would be flagged for review. It catches 589 of the 919 observed defaults while also flagging 4,368 nondefault cases. The 0.5 rule flags no cases, so precision is reported as zero. The historical 0.87 ROC-AUC claim lacked reproducible evidence. [Reference run metrics](reports/reference/metrics.json)

![Held-out ROC, precision–recall and calibration curves, and confusion matrix](reports/reference/evaluation.png)

### Model interpretation

Shuffling annual income reduced validation AP by 0.1091 on average. Shuffling loan amount reduced it by 0.0647. Other features had smaller measured contributions. The logistic regression baseline also associated a one-standard-deviation increase in annual income with a 1.49 decrease in log-odds, holding its other inputs fixed. Correlated features can share or distort measured importance. Both analyses describe fitted model behavior and provide no evidence of causal effects. [Permutation scores](reports/reference/permutation_importance.csv) · [Logistic regression coefficients](reports/reference/logistic_coefficients.csv)

![Validation permutation importance for the selected model](reports/reference/permutation_importance.png)

## Research validation

The second-stage report evaluates the saved reference model through calibration, threshold workload, subgroup errors, input stress tests, and feature provenance. It also documents the missing information that blocks chronological validation. [Second-stage validation report](reports/validation.md)

The income-quartile study verifies the missed defaults at the frozen threshold, measures sensitivity to income, and compares an income-excluded model on validation only. [Income-quartile study](reports/income_study.md)

## Reproduce the experiment

Use Python 3.12 and the pinned dependencies. The run reads the four bundled source files and uses CPU only.

```bash
git clone https://github.com/BehruzMaxmudov1203/CreditScoringML.git
cd CreditScoringML
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m credit_scoring.audit
python -m credit_scoring.train
python -m credit_scoring.predict --model artifacts/reference/model.joblib --input examples/applications.csv
```

Training writes a new directory at `artifacts/reference/` with the full fitted model bundle, metrics, fold summaries, and figures. Use `--output-dir artifacts/second-run` for another run. `--data-dir` and `--config` default to `data/` and `experiment.toml`. The metrics file records package versions and SHA-256 fingerprints of all four training inputs.

### Run the validation studies

Point both studies at the artifacts from the same local training run. The reports linked above show results from the published reference run.

```bash
python -m credit_scoring.validate --reference-metrics artifacts/reference/metrics.json
python -m credit_scoring.income_study \
  --reference-metrics artifacts/reference/metrics.json \
  --validation-manifest artifacts/validation/manifest.json
```

The income study checks the model and holdout fingerprints against the local validation manifest before running its separate development experiment. Each study writes to a new directory under `artifacts/`.

### Score applications

Prediction takes one UTF-8 CSV record per application, with the eight column names in the sample. Column order may vary. Blank cells invoke the fitted missing-value handling, and each row needs at least one observed value. Nonblank numeric values must be finite and nonnegative. Annual income and loan amount must be positive. Credit utilization uses a fraction from 0 to 1. Amounts use the same units as the training files. [Sample input with invented applications](examples/applications.csv)

The output preserves row order and gives `default_probability`, `flagged_for_review` (0 or 1), and `threshold`. Use `--output` to create a new output CSV. Load joblib bundles you produced or otherwise trust, using the pinned environment.

To explore the dataset interactively, open the data overview with a Python 3.12 Jupyter kernel that has the project dependencies installed. It uses the same loader as training to summarize class balance and missing values. [Data overview notebook](notebooks/data_overview.ipynb)

## Project structure

| Path | Purpose |
| --- | --- |
| `credit_scoring/` | Data joins and validation, model search, evaluation, plotting, persistence, and batch prediction |
| `experiment.toml`, `requirements.txt` | Experiment settings and pinned dependencies |
| `tests/`, `examples/` | Preprocessing and prediction tests, plus a sample application CSV |
| `data/` | Four benchmark source tables and the original merged file used to verify historical leakage |
| `notebooks/` | Dataset overview using the training data loader |
| `reports/` | Audit findings, data inventory, and verified reference metrics and plots |
| `artifacts/` | Generated runs and fitted model bundles |

## Limitations and future work

- This is a research benchmark for the bundled label. Unknown provenance and the missing outcome horizon limit interpretation of the scores as real-world probabilities of default. Historical experiments used the same snapshot. The current holdout measures performance within that snapshot, and performance over time, in Germany, or in any other lending population remains unknown.
- Application-time availability of the source fields is unverified. For example, loan amount and loan type may describe loans after an underwriting decision. An application-time schema, documented timestamps, and external or time-based validation are needed to assess leakage and transfer.
- Income and employment can proxy for socioeconomic group membership. The portfolio data does not support a validated fairness assessment or applicant-level explanations. Selection into the observed sample and missing credit balances can bias who is represented. Investigate subgroup calibration, error rates, and missingness on appropriately documented cohorts.
- F2 is a research objective chosen to examine recall. Assess review capacity, the costs of misses and unnecessary reviews, and probability drift before considering an operational threshold.
