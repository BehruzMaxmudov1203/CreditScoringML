# Interpreting the reference results

This note explains what the reference metrics do and do not show. All figures come from the published run ([metrics](reference/metrics.json), [CV results](reference/cv_results.csv), [diagnostics](validation.md)), which was re-run on 2026-12-18 and reproduced bit for bit. A few derived quantities (lift over prevalence, Wilson intervals for precision and recall, and the implied cost ratio) are calculated directly from the published counts. No number here was used to change the model or the threshold.

Test partition: 18,000 applications, 919 of them defaults (prevalence 5.11%).

## 1. Ranking quality: why ROC-AUC alone is not enough

| Metric | Test value | 95% interval | Uninformative score |
| --- | ---: | --- | ---: |
| ROC-AUC | 0.7632 | 0.7491–0.7803 | 0.5 |
| Average precision (AP) | 0.1742 | 0.1575–0.1959 | 0.0511 (the prevalence) |

ROC-AUC is the probability that a randomly chosen default scores higher than a randomly chosen nondefault. It is computed from the true and false positive *rates*, each normalised within its own class, so it is insensitive to class imbalance. That is useful for comparing rankings across samples, but it hides what an alert queue looks like. A false positive rate of 25.6% sounds moderate. Applied to 17,081 nondefaults, it produces 4,368 false alarms against 589 detected defaults.

Average precision summarises the precision–recall curve. Precision is computed among *flagged* cases, so it falls directly when nondefaults swamp the queue. AP is the metric this benchmark uses to select models.

**The AP baseline is the prevalence.** A score that carries no information has precision equal to the default rate at every recall level, so its expected AP is about 0.051 here. The class-prior baseline confirms this, with a cross-validated AP of 0.0510. The model's test AP of 0.174 is therefore **3.4 times** the uninformative level, but far from 1. Typical precision along the curve is below 20%. AP values from datasets with different prevalence are not comparable, which is a further reason to always report the prevalence alongside them.

The trapezoidal PR-AUC (0.1734) is reported only as a cross-check. Linear interpolation between precision–recall points can be optimistic, so AP (a step-wise sum) is the primary figure.

## 2. Model selection and how decisive it was

| Family (best configuration) | CV AP, mean ± SD over 5 folds | CV ROC-AUC |
| --- | ---: | ---: |
| Histogram gradient boosting (selected) | 0.1770 ± 0.0095 | 0.7586 |
| Random forest | 0.1744 ± 0.0071 | 0.7550 |
| Logistic regression | 0.1706 ± 0.0113 | 0.7590 |
| Decision tree | 0.1486 ± 0.0052 | 0.7278 |
| Class prior | 0.0510 | 0.5000 |

The selection rule (highest mean CV AP) was fixed in advance and applied correctly. The margins between the top three families (0.0026 and 0.0064 AP) are smaller than one fold standard deviation, and logistic regression has a marginally higher CV ROC-AUC. The data therefore do not establish that boosting is genuinely better than a linear model here. A paired comparison across the same folds would be the appropriate test, but per-fold scores are not stored. Given this, logistic regression would be a defensible and more interpretable alternative. The protocol was not changed after the fact.

## 3. Calibration

| Test scores | Mean probability | Brier score | Log loss |
| --- | ---: | ---: | ---: |
| Constant at training prevalence (0.0510) | 0.0510 | 0.04845 | 0.2016 |
| Raw model (balanced class weights) | 0.3981 | 0.19307 | 0.5651 |
| Sigmoid-calibrated (selected) | 0.0516 | 0.04547 | 0.1781 |

- **Why the raw scores are far too high.** The selected model was trained with balanced class weights, which up-weight each default about 19 times relative to a nondefault. This helps ranking but deliberately distorts probabilities: the mean raw score is 0.40 when the observed default rate is 0.05. Sigmoid (Platt) calibration was fitted on out-of-fold *training* scores and chosen over raw scores on validation. It restores the average level (5.16% predicted versus 5.11% observed) and leaves the ranking unchanged.
- **How much the probabilities improve.** Brier skill against the constant is 6.2% (95% interval 5.2–7.1%), and log loss falls 11.7%. Most of the achievable Brier score is already captured by the base rate. With moderate discrimination, the model can only move individual probabilities modestly away from 5%.
- **Calibration error.** The weighted absolute gap between predicted and observed rates is 0.48 percentage points with fixed bins and 0.36 points with validation-defined quantile bins. The estimate depends on the binning.
- **Limitations.** The high-score tail is sparse. In the 30–50% bin, 65 test cases had a mean score of 34.5% but an observed default rate of 49.2% (Wilson interval 37.5–61.1%). On validation, the same bin was well calibrated (78 cases, 33.9% predicted versus 33.3% observed). No test score reached 0.5. Calibration was also measured only on a random split of the same snapshot, so it says nothing about drift over time or in another population.

Reliability diagrams: [validation/calibration.png](validation/calibration.png).

## 4. Threshold, precision, recall, and errors

The threshold 0.0605 was chosen on validation by maximising F2, then frozen. F2 weights recall more heavily than precision (β² = 4). It is a research choice to study a recall-oriented review queue, not a cost-based decision.

| On the test split, threshold 0.0605 | Value | 95% Wilson interval |
| --- | ---: | --- |
| Precision (defaults among flagged cases) | 11.9% (589 of 4,957) | 11.0–12.8% |
| Recall (defaults caught) | 64.1% (589 of 919) | 60.9–67.1% |
| False positive rate | 25.6% (4,368 of 17,081) | 24.9–26.2% |
| Share of applications flagged | 27.5% | — |

- **False positives dominate.** About 7.4 nondefaults are flagged for each default caught, so a reviewer would examine about 8.4 cases per detected default. Precision is 2.3 times the 5.1% achieved by flagging at random, but it is still low in absolute terms.
- **False negatives are substantial.** 330 defaults (35.9%) score below the threshold. They are concentrated in the higher-income groups. In the top income quartile, none of the 54 defaults was flagged ([income study](income_study.md)).
- **The usual 0.5 threshold is not meaningful here.** No test case reaches it, so it flags nobody. With calibrated probabilities near a 5% base rate, sensible thresholds are small numbers.
- **What the threshold implies.** For calibrated probabilities, flagging a case minimises expected cost when p ≥ C_FP / (C_FP + C_FN), where C_FP is the cost of an unnecessary review and C_FN the cost of a missed default. A threshold of 0.0605 therefore behaves as if a missed default cost about **15.5 times** an unnecessary review. That ratio was not derived from any business data. It is a consequence of choosing F2.

The test-set results at other thresholds (0.02 to 0.5) are listed in [validation.md](validation.md#thresholds-and-review-workload) to describe the trade-off. They were not used to pick a threshold, and choosing one from them now would turn the test split into a validation set.

## 5. Uncertainty: what the intervals cover

- The AP and ROC-AUC intervals come from 500 bootstrap resamples of the test rows, drawn separately within each class. They capture **sampling noise of the evaluation set for this one fitted model**. They do not include variability from retraining on a different sample, from the random split, or from hyperparameter selection.
- Training-sample variability is visible in the cross-validation standard deviations of about 0.01 AP. That is comparable to the gaps between model families.
- The precision and recall intervals above are pointwise Wilson intervals from the published counts. They treat the threshold as fixed and ignore its own estimation noise.
- All intervals are conditional on this data snapshot and its unverified original source. They are not prediction intervals for another lending population.

## 6. Ranking quality versus real-world utility

Good ranking metrics are necessary but not sufficient for a useful decision system. Utility would also require information this project does not have:

1. **Costs and benefits.** These include the cost of a review, the loss avoided when a flagged default is handled differently, and the revenue lost when a good applicant is delayed or declined. Without them, no threshold can be called optimal.
2. **Capacity.** A queue of 27.5% of all applications may be infeasible in practice. A capacity-based rule would fix the queue size instead.
3. **Intervention effect.** Flagging is valuable only if review changes outcomes. The data contain no information about what happens after a flag.
4. **Validity of the label and features.** The default definition, horizon, and feature timing are undocumented (see [data/README.md](../data/README.md)). A ranking learned on possibly post-decision fields may not be reproducible at application time.
5. **Stability and fairness.** Performance differs strongly across income groups, and drift over time is unmeasured.

**Bottom line.** The model ranks defaults moderately well within this snapshot (ROC-AUC 0.76, AP 3.4 times prevalence), and its calibrated probabilities are accurate on average. At the recall-oriented threshold it produces a large, low-precision queue. These results support a reproducible methodological benchmark. They do not support use in lending decisions.
