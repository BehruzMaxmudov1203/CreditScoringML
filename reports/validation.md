# Second-stage research validation

## Methodology

This study evaluates the frozen histogram gradient boosting pipeline, its sigmoid calibration, and its validation-selected alert threshold of 0.0604858079. The validation command loads the saved bundle and reconstructs the original split from the recorded configuration and source hashes. The original partitions contain 53,999 training rows and 18,000 rows each for validation and test. The test partition contains 919 defaults. The command requires the nominal raw and calibrated metrics and the reference confusion matrices to reproduce before computing new diagnostics. The manifest records an ordered holdout-key fingerprint and the bundle fingerprint.

The eight threshold points were fixed for descriptive reporting. The only threshold used for subgroup and stress analyses was the original reference threshold. Simulated perturbations and repeatability checks used validation rows. Test rows supplied nominal calibration, operating-point, and subgroup estimates. The frozen reference model reproduced test ROC-AUC **0.7632** and average precision **0.1742**. All results are internal to this data snapshot. [Run manifest](validation/manifest.json) · [Original benchmark metrics](reference/metrics.json)

## Temporal validation and evidence

The four source schemas, the legacy merged schema, and the loan workbook metadata were examined. They contain no reliable row-level application date, feature snapshot date, labeled default date, or documented outcome horizon.

| Candidate evidence | Verified content | Implication for temporal validation |
| --- | --- | --- |
| `application_hour` and `application_day_of_week` | Integer values of 0–23 and 0–6, respectively | Time-of-day and weekday repeat across calendar weeks. They establish neither event order nor distance between events. |
| `account_open_year` | 14 values from 2010 through 2023 | The field describes an account-opening year. Its relationship to the scored loan's application and label dates is undocumented. |
| `application_id`, customer keys, and row order | Identifiers and file order, with no documented encoding of event time | They cannot establish a chronological cutoff. |
| `loan_term`, account ages, and legacy recency measures | Durations or lookbacks without a documented reference date | They cannot place rows on a calendar. A loan term does not specify how the default label was observed. |
| Loan workbook properties | A single data sheet with loan attributes. The file has creation and modification metadata. | Workbook dates describe the export file. The attribute rows carry no event timestamps. |
| `default` | Binary label | Definition, label ascertainment, follow-up, and censoring are unresolved. |

A chronological experiment, temporal performance change, and temporal degradation are therefore **unmeasured**. The random holdout mixes rows without knowledge of their order or label maturity. [Source table schemas](data_audit.json)

## Calibration

The constant benchmark assigns the training prevalence of 0.051038 to every row. Brier skill is `1 − Brier(model) / Brier(constant)`. For example, a skill score of 0.0616 corresponds to a 6.16% reduction in mean squared probability error against the constant. The same constant was used for both splits. Raw scores come from the fitted base pipeline inside the saved sigmoid bundle. They match the separately recorded scores from the original experiment.

| Split and score | Mean probability | Brier score | Brier skill | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Validation constant | 0.05104 | 0.04845 | 0.0000 | 0.20161 |
| Validation raw | 0.39622 | 0.19198 | −2.9625 | 0.56263 |
| Validation sigmoid | 0.05119 | 0.04543 | 0.0623 | 0.17905 |
| Test constant | 0.05104 | 0.04845 | 0.0000 | 0.20161 |
| Test raw | 0.39810 | 0.19307 | −2.9851 | 0.56513 |
| Test sigmoid | 0.05162 | 0.04547 | **0.0616** | **0.17808** |

The holdout's observed rate was 5.11%. Paired bootstrap resampling within each test class (500 repetitions) gave a **95% interval of 5.20%–7.12%** for calibrated Brier skill and **0.1451–0.1502** for the raw-minus-calibrated Brier difference. These intervals condition on the fitted model and the observed class counts. The calibration changes preserved the measured ranking metrics. [Calibration scores](validation/calibration_summary.csv) · [Intervals](validation/manifest.json)

Fixed probability bins are narrower near the operating point and wider in the tail. The second diagram uses score quantiles established on validation and applied to test. Pointwise Wilson intervals describe the observed default fraction in each occupied bin. Empty bins are retained in the table, and bins with fewer than 100 rows are marked as sparse. The calibrated test weighted absolute bin gap was **0.48 percentage points** with fixed bins and **0.36 points** with validation-defined quantile bins. These estimates depend on the binning scheme. [Reliability bin data](validation/calibration_bins.csv)

![Held-out reliability diagrams for raw and sigmoid scores](validation/calibration.png)

The fixed bins expose a tail concern that the coarser top quantile can hide.

| Calibrated test score band | Rows | Defaults | Mean score | Observed default rate (95% Wilson interval) |
| --- | ---: | ---: | ---: | ---: |
| 0–1% | 2,252 | 14 | 0.63% | 0.62% (0.37%–1.04%) |
| 6–8% | 1,487 | 91 | 6.90% | 6.12% (5.01%–7.45%) |
| 8–10% | 899 | 92 | 8.90% | 10.23% (8.42%–12.39%) |
| 15–20% | 708 | 108 | 17.09% | 15.25% (12.79%–18.09%) |
| 20–30% | 377 | 92 | 23.59% | 24.40% (20.34%–28.98%) |
| 30–50% | 65 | 32 | 34.50% | **49.23%** (37.46%–61.08%) |

The 30–50% bin underpredicted on this holdout by 14.73 percentage points. On validation the same bin had 78 rows, a mean score of 33.93%, and an observed rate of 33.33%. Sparse counts and the difference between the two splits leave high-tail reliability unresolved. The test set had zero calibrated scores at or above 0.50. The aggregate gain does not establish calibration in every risk band or a new population.

## Thresholds and review workload

An alert is a score at least as large as the threshold. A false positive is a nondefault flagged for review and a false negative is a default left unflagged. Alert counts describe a hypothetical queue. Precision is recorded as zero when a threshold produces an empty queue.

| Test threshold | Precision | Recall | F1 | F2 | FPR | Alerts | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.0696 | 0.9184 | 0.1294 | 0.2671 | 0.6605 | 12,126 | 844 | 11,282 | 75 |
| 0.04 | 0.0941 | 0.8074 | 0.1686 | 0.3210 | 0.4181 | 7,883 | 742 | 7,141 | 177 |
| **0.060486** | **0.1188** | **0.6409** | **0.2005** | **0.3411** | **0.2557** | **4,957** | **589** | **4,368** | **330** |
| 0.08 | 0.1427 | 0.5452 | 0.2262 | 0.3486 | 0.1762 | 3,510 | 501 | 3,009 | 418 |
| 0.10 | 0.1566 | 0.4450 | 0.2317 | 0.3253 | 0.1289 | 2,611 | 409 | 2,202 | 510 |
| 0.15 | 0.2017 | 0.2524 | 0.2243 | 0.2404 | 0.0537 | 1,150 | 232 | 918 | 687 |
| 0.20 | 0.2805 | 0.1349 | 0.1822 | 0.1506 | 0.0186 | 442 | 124 | 318 | 795 |
| 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 | 919 |

The reference threshold sends **27.5% of applications** to review, about **8.4 reviews per default identified**. Moving hypothetically to 0.08 would remove 1,447 reviews and miss 88 additional defaults. Moving to 0.04 would add 2,926 reviews and identify 153 additional defaults. The observed F2 at 0.08 is higher on test and lower on validation than the reference threshold. The grid describes workload and error trade-offs. The project has no documented review capacity, loss model, or intervention benefit, so economic optimality is unresolved. [Validation and test threshold results](validation/thresholds.csv)

![Review workload and classification counts by threshold](validation/thresholds.png)

## Subgroups and fairness assessment

The demographics file includes directly recorded age, education, marital status, and dependent count. The dataset's original source, status as personal or synthetic data, and authorization for demographic analysis are undocumented. Age-specific and other demographic outcome comparisons were therefore left unevaluated. The reported slices use model inputs only. Income cut points (28,200, 41,100, and 59,200 in source units) were taken from training; all slices use the reference threshold. The CSV includes counts, AP, ROC-AUC, Brier score, and pointwise 95% Wilson intervals for FPR and FNR. [Subgroup results](validation/subgroups.csv)

| Test group | Rows | Defaults | Alert rate | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Credit card | 4,362 | 132 | 10.34% | 9.62% | 66.67% |
| Mortgage | 6,201 | 395 | 39.14% | 36.45% | 21.27% |
| Personal loan | 7,437 | 392 | 27.95% | 26.19% | 40.31% |
| Lowest income quartile | 4,600 | 525 | 76.20% | 74.33% | 9.33% |
| Highest income quartile | 4,550 | 54 | 0.13% | 0.13% | 100.00% |
| Missing employment length | 453 | 19 | 27.37% | 26.50% | 52.63% |
| Missing revolving balance | 254 | 19 | 22.05% | 19.57% | 47.37% |

The common threshold concentrated reviews in the lower income range. In the highest quartile it flagged none of the 54 defaults, despite within-group ROC-AUC of 0.6490. The loan groups also faced different error trade-offs. Employment-group FPR ranged from 22.08% to 26.80%, while FNR ranged from 28.07% to 37.65%; the contract group had only 57 defaults. The two missingness groups each had 19 defaults, so the FNR estimates have wide intervals. These differences are descriptive. Group prevalence, score distributions, feature overlap, and sampling can affect them. Income and employment can proxy for socioeconomic status. These slices leave protected-group impact, causal mechanisms, and fairness conclusions unresolved.

For a German or EU study using personal data, GDPR purpose limitation, data minimization, and a documented lawful basis matter. German AGG §§19–20 provide civil-law nondiscrimination rules with scope and exceptions that depend on the circumstances. The EU AI Act lists natural-person creditworthiness and credit scoring among Annex III high-risk use cases, with an exception for fraud detection. Article 10(5) describes a narrow, safeguarded exception for some special-category processing for bias detection and correction. In *SCHUFA*, the CJEU addressed Article 22 where a third party relies strongly on an automatically generated credit score. The applicability of these provisions depends on the actual data, actors, and decision process. The benchmark supplies no legal basis or compliance determination. [GDPR](https://eur-lex.europa.eu/legal-content/EN/TXT/?qid=1618398943851&uri=CELEX%3A32016R0679) · [AGG §19](https://www.gesetze-im-internet.de/agg/__19.html) · [AGG §20](https://www.gesetze-im-internet.de/agg/__20.html) · [EU AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/?qid=1754526204438&uri=CELEX%3A32024R1689) · [CJEU, C‑634/21](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A62021CJ0634)

## Robustness and stability

**Observed distributions.** Train-to-test Jensen–Shannon distances ranged from 0.0071 to 0.0155 on the 0–1 scale, with the largest value for loan amount. Numeric bins came from training deciles with a dedicated missing bucket; categories used the union of observed levels. Employment length missingness was 2.48% in training and 2.52% on test. Revolving balance missingness was 1.59% and 1.41%. Both categorical inputs had zero unseen values on the nominal test partition. These are marginal comparisons between random splits of one snapshot. Calendar drift and joint-distribution stability remain unevaluated. [Distribution comparisons](validation/distributions.csv)

**Validation stress tests.** A seeded 20% row sample was shared across one-feature-at-a-time masking and novel-category cases. Rows already missing in that sample remained missing. Separately, three numeric inputs were perturbed across available values and rescored with the same labels. Percentage-point changes to utilization were capped at 100%. These scenarios measure sensitivity to changed inputs. They provide no causal estimate of how default outcomes would change.

| Validation scenario | ROC-AUC | AP | Alerts | Alert flip rate |
| --- | ---: | ---: | ---: | ---: |
| Unchanged inputs | 0.7561 | 0.1771 | 4,922 | 0.00% |
| Mask annual income for 20% | 0.7413 | 0.1712 | 4,577 | 4.74% |
| Mask loan amount for 20% | 0.7496 | 0.1728 | 4,803 | 1.91% |
| Novel employment type for 20% | 0.7564 | 0.1768 | 4,941 | 0.23% |
| Novel loan type for 20% | 0.7547 | 0.1760 | 4,850 | 1.01% |
| Reduce annual income by 10% | 0.7537 | 0.1784 | 5,903 | 5.66% |
| Increase revolving balance by 20% | 0.7559 | 0.1770 | 4,876 | 0.49% |
| Increase credit utilization by 10 points | 0.7550 | 0.1708 | 5,685 | 4.46% |

Income masking produced the largest ROC-AUC drop among the eight masking scenarios. A uniform 10% income decrease nearly preserved ranking while adding 981 net alerts. Novel categories scored successfully and produced the same aggregate results as masking the corresponding category, consistent with both reaching the fitted encoder's unknown-level handling in this model. The flip rates use all 18,000 validation rows as the denominator. Repeating the original input and reordering the batch produced zero score difference and zero alert changes. Thus identical input was stable in this environment, while modest changes to income or utilization could shift the review queue. [All 14 robustness scenarios](validation/robustness.csv) · [Stability check](validation/manifest.json)

## Feature availability and leakage

Descriptions below are based on field names and source placement. The repository supplies no point-in-time feature dictionary or documented event lineage for the eight active features. The verified legacy label-derived account-status encoding is outside the active schema.

| Feature and source | What it represents | Known at application time? | Possible post-default derivation and leakage risk |
| --- | --- | --- | --- |
| `annual_income` · demographics CSV | Annual income in the source's monetary units | Unverified. The source gives neither an as-of date nor how income was obtained. | A later income refresh could reflect changes after default. Direct target derivation has no evidence; temporal leakage is unresolved. |
| `employment_length` · demographics CSV | Length of employment; unit and reference date are undocumented | Unverified. A contemporaneous declaration could be available if timestamped. | A tenure measured at extraction can incorporate employment changes after application or default. Temporal lineage is unresolved. |
| `employment_type` · demographics CSV | Recorded employment arrangement | Unverified. The original observation date is absent. | On-file employment type could be updated later. Direct target derivation has no evidence; temporal lineage is unresolved. |
| `existing_monthly_debt` · financial ratios JSONL | Monthly debt amount recorded as existing | Unverified. The liability scope and measurement time are undocumented. | Later balances, restructuring, or account changes could alter the value. A later snapshot could expose outcome-related information. |
| `credit_utilization` · financial ratios JSONL | Fractional credit utilization, validated within 0–1 | Unverified. The underlying balance, limit, and measurement date are undocumented. | A later statement or a post-default limit change could affect utilization. The calculation's time inputs are unresolved. |
| `revolving_balance` · financial ratios JSONL | Outstanding balance on revolving credit, with missing values | Unverified. The balance statement date and source coverage are absent. | Collections, charge-offs, and later account activity could affect a subsequent balance or its availability. Temporal risk remains unresolved. |
| `loan_amount` · loan workbook | Recorded loan amount | Unverified. The workbook leaves requested, approved, and disbursed amounts indistinguishable. | A funded or modified amount could be recorded after application, even before default. A later extract could reflect modifications. Selection and decision leakage are plausible. |
| `loan_type` · loan workbook | Recorded product type | Unverified. The workbook leaves requested and booked products indistinguishable. | A booked or reclassified product could encode underwriting decisions or later events. Selection and temporal lineage are unresolved. |

A field recorded after underwriting can leak decision information even if it predates the default. The reported importance of income and loan amount makes the provenance of those fields a priority. The historical account-status encoding is the confirmed direct target leak in the legacy data; the active fields' timing risk remains open. [Historical leakage audit](audit.md)

## Limitations and next experiments

1. **Obtain dated, authorized data.** Require application and feature-availability timestamps, a default definition, an outcome horizon, and label ascertainment dates. Verify that each feature was captured by the application decision time, with separate fields for requested and booked terms. Identify whether rejected or withdrawn applications are absent.
2. **Design a chronological comparison.** When label timing is known, enforce application-time cutoffs and require full label maturity before each model or calibration decision. Use earlier applications for fitting, later matured applications for calibration and threshold selection, and a final later cohort for evaluation. Group repeat customers appropriately and purge label windows that cross decision boundaries. Compare rolling cohorts with confidence intervals, evaluating both performance and changes in label prevalence and workload.
3. **Validate provenance and tail behavior on independent data.** Predefine an application-time-only feature set and test ablations for loan amount and loan type. Estimate calibration at the high-score tail with a larger matured cohort before considering an alternative calibrator.
4. **Establish permission and governance for a demographic audit.** Use directly recorded, authorized group attributes and a documented analysis purpose. Predefine sample adequacy, disparity measures, uncertainty handling, and limits on disclosure. Use a separate cohort to test any revisions motivated by these diagnostics.
5. **Specify operations before setting a new rule.** Document exposures, review capacity, review costs, potential benefit, and the consequences of missed defaults and unnecessary reviews. Compare candidate policies on development data, with an independent evaluation before any lending use.

This benchmark has no external validation, outcome horizon, or evidence of suitability for real lending. The subgroup comparisons and stress scenarios provide hypotheses for further study.

## Reproduce

Run from the repository root in its pinned Python 3.12 environment. Use a trusted local reference bundle produced with the README's training command if it is absent.

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m credit_scoring.validate --output-dir artifacts/validation-check
```

The validator produces six aggregate CSVs, two figures, and one manifest. The reference execution used `python -m credit_scoring.validate` and the second execution used the explicit output path above. The two runs agreed on all numeric outputs. All 15 unit tests passed. The run used the existing saved model, recorded split configuration, and the four original source files.
