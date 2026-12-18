# Dataset documentation

This datasheet describes the files in `data/` as they are bundled with the repository. Every number below was computed from these files (SHA-256 fingerprints at the end) with the project loader or with pandas. Statements are labelled as **verified** (checked against the files), **reported** (stated by the repository author, not checkable from the files), **assumption** (adopted by the benchmark but not verifiable here), or **unknown**.

## Provenance and licence

| Question | Status |
| --- | --- |
| Immediate source | **Reported.** The dataset was obtained from the course materials of Anvar Narzullaev's Data Science course and used for learning and project development. The files themselves record no source or citation. |
| Original creator or publisher | **Unknown; not independently verified.** The course materials are how the data reached this project. They do not establish who created or first published the dataset. |
| Licence and redistribution permissions | **Unknown; not independently verified.** No licence accompanies the data. Receiving data as course material does not by itself grant a right to reuse or redistribute it. |
| Real people, or synthetic records | **Unknown.** No claim is made that the data represent real or production banking records. See the observations below. |
| Country, currency, lender, and collection period | **Unknown.** Monetary columns carry `$` signs in some rows, but no currency or country is documented. Nothing in the data establishes a German, EU, or other population. |
| Definition of `default` | **Unknown.** The days-past-due rule, observation window, and how the label was ascertained are not documented. |
| Sampling | **Unknown.** Whether rejected or withdrawn applications are excluded, and how rows were selected, is not documented. |

**Observations consistent with constructed or deliberately altered data (verified facts, not proof of synthetic origin):**

- The application table contains a column named `random_noise_1`. Its values have mean 0.0001 and standard deviation 0.997, and all 89,999 values are distinct, which matches standard normal noise.
- Category spellings are spread almost evenly across variants. For example, five spellings of "full time" each occur 12,419 to 12,716 times, and the four spellings of "personal" each occur 9,024 to 9,097 times.
- Currency formatting is mixed within columns. About 60% of `annual_income` values contain `$` and about 60% contain thousands separators, in varying combinations. Every income is a multiple of 100.
- Customer keys form the contiguous range 10000–99998 in all four tables.
- `revolving_balance` is missing in 1,377 rows, but `credit_usage_amount` in the same table is complete and equals `revolving_balance` in every row where both are observed.

These patterns are typical of teaching or benchmark datasets with injected formatting noise. They are consistent with the data's use as course material, but they do not establish who created it. The dataset is used for educational and experimental purposes. Until its original source is documented, treat results as a methodological benchmark on this snapshot, not as evidence about any real lending population.

## Files and relationships

| File | Format | Rows × columns | Customer key | Role in the benchmark |
| --- | --- | --- | --- | --- |
| `application_metadata (2).csv` | CSV | 89,999 × 14 | `customer_ref` | Join key and the `default` label only |
| `demographics.csv` | CSV | 89,999 × 8 | `cust_id` | Three features |
| `financial_ratios.jsonl` | JSON Lines | 89,999 × 16 | `cust_num` | Three features |
| `loan_details.xlsx` | Excel, first sheet | 89,999 × 10 | `customer_id` | Two features |
| `merged.csv` | CSV | 89,999 × 90 | `id` | Legacy export. **Excluded.** Kept only as evidence for the historical leakage audit. |

**Verified:** each of the four source tables has exactly one row per customer, with no missing or duplicate keys, and all four contain the same 89,999 keys. The relationship is therefore one-to-one-to-one-to-one. `credit_scoring.data.load_dataset` re-checks this on every run and refuses to train if keys are missing, duplicated, or mismatched. After the join there are no duplicate predictor rows.

```
application_metadata.customer_ref ─1:1─ demographics.cust_id
                                  ─1:1─ financial_ratios.cust_num
                                  ─1:1─ loan_details.customer_id
```

**Assumption:** each customer key identifies one loan application, and the label in the application table refers to the loan described in `loan_details.xlsx`. The files do not document this link.

## Target

| Property | Value |
| --- | --- |
| Column | `default` in `application_metadata (2).csv` |
| Values | Integer 0 or 1. No missing or other values (verified) |
| Counts | 85,405 zeros and 4,594 ones, a prevalence of 5.10% (verified) |
| Meaning | **Unknown** beyond "1 = the bundled default label". The model estimates the probability of this label, not a regulatory probability of default over a defined horizon. |

## Benchmark features

The benchmark uses eight features through an explicit allow-list (`credit_scoring/data.py`). Ranges are after parsing, over all 89,999 rows.

| Feature | Source column | Raw storage | Parsed type and observed range | Missing | Known ambiguity |
| --- | --- | --- | --- | --- | --- |
| `annual_income` | `demographics.csv` | Text with mixed formats (`$61800`, `28,600`, `$20,700`) | float; 20,000 to 487,200, median 41,100 | 0 | Currency, gross or net, and as-of date undocumented |
| `employment_length` | `demographics.csv` | Number | float; 0 to 23.9, median 5.2 | 2,253 (2.50%) | Unit undocumented. The values are consistent with years, but this is not verified. |
| `employment_type` | `demographics.csv` | Text, 16 spellings | 4 levels: full time 63,017; self employed 13,436; part time 9,007; contract 4,539 | 0 | Date recorded and update policy undocumented |
| `existing_monthly_debt` | `financial_ratios.jsonl` | Text with mixed currency formats | float; 83.36 to 9,229.85, median 706.15 | 0 | Whether it includes the new loan's payment is undocumented |
| `credit_utilization` | `financial_ratios.jsonl` | Number | float fraction; 0.013 to 1.0, median 0.434; 140 rows exactly 1.0 | 0 | Equals `credit_usage_amount / (credit_usage_amount + available_credit)` in every row (verified to 0.001). Statement date undocumented. |
| `revolving_balance` | `financial_ratios.jsonl` | Text with mixed currency formats | float; 804.3 to 442,616.2, median 29,294.7 | 1,377 (1.53%) | Duplicates `credit_usage_amount` where observed. The cause of the missing values is unknown. |
| `loan_amount` | `loan_details.xlsx` | Text with mixed currency formats | float; 500 to 841,300, median 19,200 | 0 | Requested, approved, or disbursed amount: undocumented |
| `loan_type` | `loan_details.xlsx` | Text, 12 spellings | 3 levels: personal 36,232; mortgage 31,429; credit card 22,338 | 0 | Requested or booked product: undocumented |

The default rate is similar whether or not a value is missing: 4.93% among rows with missing `employment_length` versus 5.11% otherwise, and 5.30% among rows with missing `revolving_balance` versus 5.10% otherwise. This is descriptive and was not formally tested.

### Cleaning and preprocessing

Cleaning uses fixed rules and learns no statistics from the data. It runs identically at training and scoring time (`validate_features`):

- Currency text is parsed only for the four monetary columns. `$` and correctly grouped thousands separators are removed. Malformed numbers such as `1,2` or `12 000`, and text such as `nan` or `inf`, are rejected rather than coerced.
- Range checks: all numbers must be finite and nonnegative, income and loan amount must be positive, and utilization must lie between 0 and 1. A violation stops the run with the column name and row positions.
- Categories are lower-cased, separators (`_`, `-`, spaces) are collapsed, and a fixed alias map is applied (`ft` → full time, `home loan` → mortgage, `cc` → credit card, and so on). Every spelling in the bundled files maps to the levels above, which is checked by a unit test.
- Blank cells become missing values. A row with no observed values is rejected.

Learned preprocessing happens inside the scikit-learn pipeline and is refitted on each training fold. Numeric columns get median imputation and standardization. Categories are filled with a reserved `__missing__` level and one-hot encoded. Categories not seen during fitting, including `__missing__` when no blanks were present in training, are encoded as all zeros. The bundled categorical columns have no missing values, so a blank category and an unknown category receive the same encoding.

## Columns not used

The legacy README states the exclusion criteria: identifiers, geographic and demographic attributes, and fields whose timing or derivation is especially unclear. The table groups the remaining columns under those criteria and adds verified facts where they help.

| Source | Columns | Reason for exclusion and verified facts |
| --- | --- | --- |
| Application metadata | `customer_ref`, `application_id` | Identifiers |
| Application metadata | `application_hour`, `application_day_of_week`, `account_open_year` | Timing fields that cannot order applications in calendar time. See the temporal evidence table in [validation.md](../reports/validation.md#temporal-validation-and-evidence). |
| Application metadata | `account_status_code` | Five codes (`ACT-1`, `ACTIVE`, `A01`, `ACT-2`, `ACT-3`). Its target encoding in `merged.csv` is the confirmed historical leak. Default rates by code range from 4.87% to 5.27%. |
| Application metadata | `random_noise_1` | Name and distribution indicate noise |
| Application metadata | `preferred_contact`, `referral_code`, `num_login_sessions`, `num_customer_service_calls`, `has_mobile_app`, `paperless_billing` | Servicing and behavioural fields whose timing relative to the application is undocumented. They may describe the customer after the loan. |
| Demographics | `age`, `education`, `marital_status`, `num_dependents` | Demographic attributes. Excluded by design, and authorization for demographic analysis is undocumented. |
| Financial ratios | `monthly_income`, `monthly_payment`, `debt_to_income_ratio`, `debt_service_ratio`, `payment_to_income_ratio`, `credit_usage_amount`, `available_credit`, `total_monthly_debt_payment`, `annual_debt_payment`, `loan_to_annual_income`, `total_debt_amount`, `monthly_free_cash_flow` | Derived or redundant fields, some of which involve the loan itself. For example, `loan_to_annual_income` equals `loan_amount / annual_income` in every row, and `credit_usage_amount` duplicates `revolving_balance`. `monthly_free_cash_flow` is negative in some rows. |
| Loan details | `loan_term`, `interest_rate`, `loan_purpose`, `loan_to_value_ratio` | Loan terms that may be set during underwriting. `loan_term` is 0 in exactly the 22,338 credit-card rows, `loan_purpose` is "Revolving Credit" in exactly those rows, and `loan_to_value_ratio` is positive only for mortgages. |
| Loan details | `origination_channel`, `loan_officer_id`, `marketing_campaign` | Process fields that could encode lender decisions or staff assignment |
| `merged.csv` | All 90 columns | Contains `account_status_code_te`, which equals the full-data default rate of each status code in all 89,999 rows (a target leak). Also includes three all-empty columns, three duplicated columns, and credit-bureau variables whose source table is not bundled. See the [technical audit](../reports/audit.md). |

## Availability at application time

**Not verified for any feature.** The files contain no application date, feature snapshot date, decision date, or label date. It is therefore unknown whether each of the eight features was known when a lending decision would have been made. The plausible risks are documented per feature in [validation.md](../reports/validation.md#feature-availability-and-leakage). `loan_amount` and `loan_type` may describe the booked loan rather than the request, and balances and utilization may come from a later snapshot. Permutation importance ranks `annual_income` and `loan_amount` highest, so their timing matters most.

Verifying availability would require, for each field, a capture timestamp compared against the application decision time.

## Facts, assumptions, and unknowns

| Verified facts | Assumptions made by the benchmark | Unknown |
| --- | --- | --- |
| Row counts, keys, one-to-one joins, label counts, missingness, ranges, formats, and category spellings listed above | Each key is one independent application, and the label refers to that application's loan | Original creator, licence, redistribution permissions, and whether the records describe real people |
| The derived-field identities listed above | All monetary columns share one currency and unit | Country, currency, and collection period |
| The `merged.csv` target leak | A random stratified split is a meaningful holdout for this snapshot | Default definition, horizon, and censoring |
| SHA-256 fingerprints below | Missing values are handled adequately by median imputation | Feature timing, and requested versus booked loan terms |

## Fingerprints

Training and validation record these hashes and refuse to run if a source file changes.

| File | SHA-256 |
| --- | --- |
| `application_metadata (2).csv` | `78e78a47444d52da99a237beefd4aa7378d17663e70f00fd6e4730a6a16c4439` |
| `demographics.csv` | `00f8dd91e1844e2f4cb31fe4c4a9f117900b69a713fb5ddce7fcdb2c9545f0a0` |
| `financial_ratios.jsonl` | `f78c1fa23967a0c5e9e41fd3093a40bab79c83a92f67b5e3f55a08a21a342ae9` |
| `loan_details.xlsx` | `aba7ed4a3b4e4b805e703b739efa5cab036cec709fed7c0a2710b4668e8ac94a` |
| `merged.csv` (legacy, unused) | `45bf1179a08820e5fb15c36dcc242f393411111ba4b3cb0fcd1b9467bb35c2bc` |

Regenerate the table-level inventory with `python -m credit_scoring.audit` (output as in [`reports/data_audit.json`](../reports/data_audit.json)).
