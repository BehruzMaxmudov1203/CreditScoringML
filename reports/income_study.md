# Income-quartile performance investigation

The frozen threshold of **6.0486%** flagged none of the **54 defaults** in the highest income quartile on the original holdout. The group's observed default rate was **1.187%** and its mean predicted probability was **1.191%**. The immediate explanation is that its default scores stayed below the common threshold. Validation experiments show that income materially affects the scores, while removing income recovered only one of 56 highest-quartile defaults at the same overall review capacity and reduced overall detection.

## Evaluation protocol

The study loaded the saved histogram gradient boosting bundle and its sigmoid calibrator. It verified the source and bundle fingerprints, the original ordered 18,000-record holdout fingerprint, the threshold, and the reference metrics against the earlier validation manifest. The original model was used for all holdout diagnostics. The perturbations and new model comparison used the 18,000 development-validation rows. The new comparator was fitted on the original 53,999 training rows.

Income boundaries come from training and use source monetary units. Q1 is below 28,200. Q2 is 28,200 to below 41,100. Q3 is 41,100 to below 59,200. Q4 is 59,200 and above. The upper group includes ties at each cutoff, so groups are near-quartiles by count. Every original alert uses the same inclusive rule, `probability >= 0.06048580787576914`. [Experiment manifest](income_study/manifest.json) · [Second-stage report](validation.md)

## Frozen holdout counts and uncertainty

The positive outcome is the bundled `default = 1` label. A true positive is a default flagged for review. A false positive is a nondefault flagged for review. True negatives and false negatives are the corresponding unflagged cases.

| Income group | Records | Defaults | Default rate (95% CI) | TP | FP | TN | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1, lowest | 4,600 | 525 | 11.41% (10.53–12.36%) | 476 | 3,029 | 1,046 | 49 |
| Q2 | 4,339 | 230 | 5.30% (4.67–6.01%) | 103 | 1,137 | 2,972 | 127 |
| Q3 | 4,511 | 110 | 2.44% (2.03–2.93%) | 10 | 196 | 4,205 | 100 |
| Q4, highest | 4,550 | 54 | 1.19% (0.91–1.55%) | 0 | 6 | 4,490 | 54 |

| Income group | FPR (95% CI) | FNR (95% CI) | Precision (95% CI) | Recall (95% CI) | Specificity (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | 74.33% (72.97–75.65%) | 9.33% (7.13–12.13%) | 13.58% (12.49–14.75%) | 90.67% (87.87–92.87%) | 25.67% (24.35–27.03%) |
| Q2 | 27.67% (26.32–29.06%) | 55.22% (48.76–61.51%) | 8.31% (6.90–9.97%) | 44.78% (38.49–51.24%) | 72.33% (70.94–73.68%) |
| Q3 | 4.45% (3.88–5.10%) | 90.91% (84.07–94.99%) | 4.85% (2.66–8.70%) | 9.09% (5.01–15.93%) | 95.55% (94.90–96.12%) |
| Q4 | 0.13% (0.06–0.29%) | 100.00% (93.36–100.00%) | 0.00% (0.00–39.03%) | 0.00% (0.00–6.64%) | 99.87% (99.71–99.94%) |

FPR is FP divided by actual nondefaults and specificity is TN divided by the same denominator. FNR is FN divided by actual defaults and recall is TP divided by the same denominator. Precision is TP divided by alerts. The quartile counts sum to the reference confusion matrix of 589 TP, 4,368 FP, 12,713 TN, and 330 FN. Q4 precision has only six alerts in its denominator, which explains its wide interval. [Full quartile metrics](income_study/quartiles.csv)

The pointwise intervals use Wilson scores. Comparing Q4 with Q1, the observed default rate was **10.23 percentage points lower** (95% CI for the reduction 9.27–11.22), FPR was **74.20 points lower** (72.82–75.52), and FNR was **90.67 points higher** (83.46–92.87). The differences use Newcombe intervals for independent proportions. They are exploratory contrasts motivated by the earlier finding. They condition on the study's labels, split, and fitted model, and do not address data provenance or multiple comparisons. [Contrast estimates](income_study/quartile_contrasts.csv) · [Newcombe, 1998](https://pubmed.ncbi.nlm.nih.gov/9595617/)

## Why Q4 defaults were missed

**Scores and threshold.** Q4 defaults had a median score of **1.40%**, compared with **1.06%** for Q4 nondefaults. The highest default score was **5.01%**, below the **6.05%** threshold. Six nondefaults crossed it. Q4 ROC-AUC was **0.6490** (95% stratified bootstrap CI **0.5781–0.7158**) and average precision was **0.0247** (95% CI **0.0163–0.0498**). The model retained some ability to rank Q4 defaults above nondefaults despite producing zero true positives at this operating point. [Score summaries](income_study/score_profiles.csv) · [Ranking intervals](income_study/quartiles.csv)

![Calibrated scores by income quartile and observed outcome, with the fixed threshold](income_study/score_profiles.png)

The plot shows medians, interquartile ranges, and 5th–95th percentiles. The full range and counts are in the score summaries.

**Group calibration.** Q4's mean score and observed default rate were close. The four bins below the threshold used score quartiles from validation plus the frozen threshold as their upper boundary. Their observed-minus-predicted gaps ranged from **−0.16 to +0.18 percentage points**, and each bin's mean score fell inside its pointwise Wilson interval. The six above-threshold cases are too sparse for a useful tail estimate. Against a constant equal to the training Q4 default rate, Q4 Brier skill was **0.42%** relative (Brier **0.011678** versus **0.011727**). These diagnostics give little evidence of across-the-board underprediction in Q4 and leave fine-grained and external calibration unresolved. [Q4 reliability bins](income_study/q4_reliability.csv)

**Other features and data quality.** Q4 defaults had a median loan amount of **24,000** versus **18,700** among Q4 nondefaults. Personal loans made up **63.0%** of Q4 defaults and **42.4%** of Q4 nondefaults. Q4 default cases had slightly higher median utilization (43.75% versus 42.2%) but considerable overlap. These features may help explain within-group ranking. The observations cannot isolate the cause of a missed review.

All 54 Q4 default labels matched the historical merged export by customer key, as did all 89,999 benchmark labels overall. The common source makes this a consistency check. The validated input had unique customer keys, valid binary labels, and zero duplicate feature rows. Q4 default cases had one missing revolving balance and no other missing model fields. This check found no join mismatch or widespread missingness among the missed cases. Outcome definition, dates, censoring, data-generation process, and real-world label accuracy remain unknown. [Feature profiles](income_study/feature_profiles.csv) · [Label checks](income_study/manifest.json)

## Feature contributions and sensitivity

### Observed distributions

Holdout medians show that income co-varies with other financial inputs. The full table includes the 10th and 90th percentiles, missing counts, and category shares of all eight features in each quartile.

| Feature | Q1 | Q2 | Q3 | Q4 |
| --- | ---: | ---: | ---: | ---: |
| Annual income | 21,300 | 34,300 | 48,900 | 75,600 |
| Employment length, source units | 4.6 | 5.2 | 5.5 | 5.4 |
| Existing monthly debt | 420.66 | 631.39 | 921.88 | 1,466.80 |
| Credit utilization | 45.7% | 43.0% | 43.1% | 42.3% |
| Revolving balance | 16,531.45 | 24,613.20 | 36,153.80 | 59,264.10 |
| Loan amount | 19,550 | 19,400 | 18,900 | 18,800 |
| Full-time employment share | 68.57% | 70.06% | 69.30% | 69.69% |
| Personal loan share | 41.85% | 40.42% | 40.28% | 42.66% |

Median debt and revolving balance rise across the quartiles. An income-excluded model can therefore still encounter correlated signals. The table describes associations in this snapshot. [Full feature distributions](income_study/feature_profiles.csv)

### Within-quartile permutation on validation

Each feature was shuffled **within** each original validation quartile 16 times. This probes local ranking reliance without transferring income values between bands. Permutation drops are conditional on the other inputs, their correlations, and each group's restricted ranges. Repeat standard deviations quantify variability across shuffles. [Permutation metrics for all features](income_study/permutation.csv) · [scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance)

| Validation quartile | Income AP drop | Loan amount AP drop | Income ROC-AUC drop | Loan amount ROC-AUC drop |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 0.0293 | 0.0985 | 0.0297 | 0.1094 |
| Q2 | 0.0028 | 0.0271 | −0.0019 | 0.0663 |
| Q3 | 0.0099 | 0.0068 | 0.0841 | 0.0285 |
| Q4 | 0.0040 | −0.0005 | 0.0876 | −0.0078 |

Income had the largest measured Q4 AP and ROC-AUC drops. Credit utilization and loan type also contributed to Q4 ROC-AUC, with drops of **0.0352** and **0.0204**. Loan amount mattered more in Q1 and Q2 and showed no consistent positive Q4 permutation contribution. Q4 validation contained only 56 positives. Its permutation standard deviation for the income ROC-AUC drop was 0.0301. These numbers demonstrate sensitivity of the saved model; they do not assign causal importance to individual missed cases.

### Masking income on validation

The masking experiment set income to missing for the entire validation split, applying the fitted training median of **41,100** and keeping original group membership. Every other input and the threshold stayed fixed. This is a stress test of the saved model. The replacement can produce combinations that are uncommon in the original data.

| Original validation quartile | Mean calibrated score, original → masked | Alerts, original → masked | Defaults flagged, original → masked |
| --- | ---: | ---: | ---: |
| Q1 | 11.09% → 4.63% | 3,404 → 852 | 451 → 200 |
| Q2 | 5.28% → 4.68% | 1,291 → 868 | 113 → 85 |
| Q3 | 2.95% → 4.78% | 220 → 933 | 13 → 39 |
| Q4 | 1.17% → 4.14% | 7 → 645 | 0 → 6 |

Q4 mean score rose by **2.97 percentage points** and false positives rose from **7 to 639**. Q4 AP fell from **0.0172 to 0.0138**. Income has a large effect on score placement. Simply substituting the median weakened within-group ranking and concentrated extra reviews on nondefaults in Q4. [Paired masking results](income_study/income_masking.csv)

### Interactions on validation

The saved trees were scored at the recorded inputs, a 10% income decrease, a change in another feature, and both changes together. The interaction is the change in the income-decrease effect after changing the other feature. It was evaluated on the **raw decision margin** so curvature of the sigmoid does not by itself create a nonzero contrast. The second feature was either loan amount increased by 10% or utilization increased by 10 percentage points and capped at 100%. All other inputs stayed fixed.

| Q4 pairing | Mean absolute interaction (margin units) | Rows with nonzero contrast |
| --- | ---: | ---: |
| Income × loan amount | 0.00177 | 3.56% |
| Income × credit utilization | 0.01119 | 13.87% |

For context, the mean Q4 margin change from the income decrease alone was **0.13710**. The measured local interactions were usually smaller, with larger nonadditivity for utilization than for loan amount at the tested shifts. Other perturbations could cross different tree splits. These are functional properties of one fitted model, with possible off-distribution combinations. [Interaction contrasts for every quartile](income_study/interactions.csv)

## Separate comparator without income

The seven-feature comparator inherited the histogram boosting architecture and reference hyperparameters. It was fitted on training rows with five-fold training-only sigmoid calibration. The seven model inputs exclude income, and changing income to missing left its predicted probabilities identical. Quartile membership still came from observed income for evaluation. The comparator was scored exclusively on validation. The original operating point already used validation during benchmark development, so these are exploratory comparisons.

Two operating points were evaluated for the comparator. The first used the frozen numeric threshold. The second placed a cutoff at the score rank corresponding to the reference review count, including all cutoff ties, without using outcomes to set it. The resulting queue matched the reference count exactly. No replacement model or threshold was selected.

| Validation model and rule | ROC-AUC | AP | Brier | Alerts | Defaults flagged | Q4 alerts | Q4 defaults flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved reference, 0.060486 | 0.7561 | 0.1771 | 0.04543 | 4,922 | 577 | 7 | 0 |
| Income excluded, same threshold | 0.7276 | 0.1509 | 0.04624 | 5,286 | 550 | 164 | 1 |
| Income excluded, matched queue | 0.7276 | 0.1509 | 0.04624 | 4,922 | 532 | 146 | 1 |

At matched capacity, the comparator flagged one additional Q4 default among 56, produced 138 additional Q4 false positives, and flagged **45 fewer defaults overall**. Q1 recall dropped from **90.2% to 79.2%**. Removing income narrowed some error-rate differences while worsening discrimination, Brier score, and overall detection. The available evidence does not justify replacing the frozen model or treating exclusion of income as a fairness remedy. [Full validation comparison by quartile](income_study/alternative.csv)

## Fairness interpretation

- **Predictive performance disparity** describes different error rates or ranking quality across groups. Here the same rule missed a much larger share of defaults in Q4 and flagged a much larger share of nondefaults in Q1.
- **Statistical disparity** quantifies those differences and their sampling uncertainty. The large Q1–Q4 gaps remain visible in the conditional confidence intervals. Differences in prevalence, score ranges, feature relationships, and data collection can contribute to the pattern.
- **Evidence of discrimination** requires a relevant legal and factual context, authorized evidence about the affected groups and decision process, and an analysis linking outcomes to that process. Income slices and model perturbations alone supply no such determination. The study used directly observed model inputs and did not infer protected attributes. [Prior research and legal context](validation.md#subgroups-and-fairness-assessment)

## Feature availability

The source files provide field names and values. Evidence of presence in an export does not establish what was available at the original loan application.

| Feature | Meaning | Source | Available at application time? | Evidence for availability | Potential leakage risk |
| --- | --- | --- | --- | --- | --- |
| `annual_income` | Annual income in source monetary units | `demographics.csv` | Unknown | Column is present. Collection method and as-of date are undocumented. | A later income refresh could reflect post-application or post-default changes. |
| `employment_length` | Recorded employment tenure, with source units undocumented | `demographics.csv` | Unknown | Column is present. Start date and observation date are absent. | Tenure at extract time could include information acquired after application. |
| `employment_type` | Recorded employment arrangement | `demographics.csv` | Unknown | Category column is present. Capture and update dates are absent. | A refreshed employment status could encode later events. |
| `existing_monthly_debt` | Existing monthly debt amount | `financial_ratios.jsonl` | Unknown | Export has the amount. Obligation scope and snapshot date are undocumented. | An expanded or later liability snapshot could include the new loan or subsequent restructuring. |
| `credit_utilization` | Credit utilization fraction | `financial_ratios.jsonl` | Unknown | Export has a fraction. Balance, limit, and observation timestamps are absent. | Later statements or limit changes following distress could reveal outcome-related information. |
| `revolving_balance` | Outstanding revolving credit balance | `financial_ratios.jsonl` | Unknown | Export has balances and missing values. Statement date and coverage are undocumented. | Later balances or missingness could reflect collections or charge-offs. |
| `loan_amount` | Recorded loan amount | `loan_details.xlsx` | Unknown | Workbook has a value. It does not distinguish requested, approved, or disbursed amounts. | Booked terms may encode underwriting decisions, and later terms may reflect modifications. |
| `loan_type` | Recorded product category | `loan_details.xlsx` | Unknown | Workbook has a category. Requested and booked products are undocumented. | A booked product can encode underwriting or subsequent reclassification. |

The historical target-encoded account-status field is a verified legacy leak outside this model's inputs. The active fields' point-in-time lineage remains unresolved. Given the masking and permutation results, income documentation is particularly important. [Source schemas](data_audit.json) · [Historical audit](audit.md)

## Remaining risks and recommendations

1. Obtain authorized data with application timestamps, feature availability logs, decision timing, a documented default definition, and follow-up windows. Recheck sample selection and independently adjudicate outcomes before interpreting the observed gap as a real lending phenomenon.
2. Confirm high-income ranking and calibration on a separate, matured cohort with more defaults. Predefine minimum group counts and intervals. Use this study to form hypotheses for that cohort.
3. Test an application-time-only feature set and further ablations of loan terms or debt measures on development data. Consider decision policies only with documented review capacity, intervention costs, and benefits. Test any chosen rule on independent observations.
4. Investigate score and error differences using authorized group data and a documented analysis purpose. Keep comparisons of protected-group outcomes and investigation of causal mechanisms distinct from the income findings here.

This is a research study of the bundled label and frozen sample. The evidence does not establish suitability for lending decisions.

## Reproduce

Use the saved reference bundle and the pinned environment from the repository root.

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m credit_scoring.income_study --output-dir artifacts/income-study-check
```

The CLI produces aggregate CSVs, the score-distribution figure, and a run manifest. The reference study also ran with the default output directory `artifacts/income-study`. Both runs produced byte-identical results. All 19 unit tests passed.
