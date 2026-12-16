# Model card: FraudShield AI

Portfolio project. Not validated for, or used in, any real payment flow.

## Model
LightGBM classifier (default hyperparameters, `random_state=42`) on engineered features.
Output: probability that a transaction is fraud. Decision threshold 0.006, chosen on a
validation split to minimize a business cost (see below); configurable via `FRAUD_THRESHOLD`.

## Data
IEEE-CIS Fraud Detection (Vesta, via Kaggle): 590,540 transactions with identity data, about
3.5% fraud, spanning roughly six months. Many columns are anonymized (`V1`-`V339`, `id_*`), so
features cannot be audited against real-world meaning. The data is not included in this
repository; download it from Kaggle.

## Evaluation
Temporal split (train 64% / validation 16% / test 20%, in time order). Test: 118,108
transactions, 3.44% fraud.

| Metric | Value |
|---|---|
| PR-AUC (test) | 0.479 (random = 0.034) |
| ROC-AUC (test) | 0.892 |
| Cost at threshold 0.006 vs flag-everything vs approve-everything | $311,557 / $395,733 / $2,689,810 |

PR-AUC is the headline metric because of the class imbalance. The model in `models/` was trained
on the first 80% (test PR-AUC 0.523 on the same last 20%), so its test number is not directly
comparable to the protocol model above; both are in `results/metrics.json`.
Cost assumptions (USD 3.47 per false positive, 4.41 x amount per false negative) are industry
estimates, not measured on this data.

## Limits
* One six-month window, one merchant ecosystem; no evidence it holds in other periods or markets.
* Fraud patterns change (concept drift). A single time split cannot measure that; rolling-window
  backtests were not done.
* Probabilities are not calibrated.
* The cost-optimal threshold flags about 63% of transactions, which is operationally unrealistic.
  A real team would cap review capacity and pick a threshold under that constraint.
* Several important features (anonymous `V*` columns, `card1`-based statistics) could encode
  identifiers; a card seen in training gets a better feature than an unseen one.
* The Isolation Forest side-signal is weak and is not part of the decision.

## Bias and fairness
No protected attributes are in the data, but proxies are likely: email domain, device, browser,
address and country-like fields. No fairness audit (error rates by group) was run. False
positives fall on customers using less common devices, email providers or regions.

## Not intended for
Automated blocking of real customers, credit or identity decisions, any use on data from other
domains, or any deployment without retraining, calibration, drift monitoring and a fairness review.
Do not send real personal data to the demo API.

## Reproduce
`make train`, `make evaluate` (needs the Kaggle data in `data/raw/`). Library versions are pinned
because the `.pkl` files are only guaranteed to load with those versions.
