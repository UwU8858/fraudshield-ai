# Model card: FraudShield AI

Portfolio project. Not validated for, or used in, any real payment flow.

## Model
LightGBM classifier (default hyperparameters, `random_state=42`) on engineered features.
Output: probability that a transaction is fraud (not calibrated). Decision threshold 0.006,
chosen on a validation split to minimize a business cost (see below); configurable via
`FRAUD_THRESHOLD`. At or above the threshold the API answers `revisar` (send to manual review),
which is not a fraud verdict.

## Data
IEEE-CIS Fraud Detection (Vesta, via Kaggle): 590,540 transactions, about 24% of them with
identity data, about 3.5% fraud, spanning roughly six months. Many columns are anonymized (`V1`-`V339`, `id_*`), so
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
| Same, for the model shipped in `models/` | $330,085 / $395,733 / $2,689,810 |

PR-AUC is the headline metric because of the class imbalance. The model in `models/` was trained
on the first 80% (test PR-AUC 0.523 on the same last 20%), so its test number is not directly
comparable to the protocol model above; both are in `results/metrics.json`.

**The test set was used for decisions.** The model family was chosen by comparing XGBoost,
LightGBM and CatBoost on this same last 20%, and hyperparameter tuning was dropped after looking
at test PR-AUC. Only the threshold was selected strictly on validation. The test metrics are
therefore somewhat optimistic, by an amount that was not measured.

Cost assumptions (USD 3.47 per false positive, a Signifyd figure; 4.41 x amount per false
negative, from the LexisNexis True Cost of Fraud study surveyed in 2023) are published vendor
figures, not measured on this data. A detected fraud is assumed to cost nothing: its review is
not charged and is assumed to always stop it. Charging that review raises the first row to
$325,176 / $409,835 / $2,689,810.

## Limits
* One six-month window, one merchant ecosystem; no evidence it holds in other periods or markets.
* Fraud patterns change (concept drift). A single time split cannot measure that; rolling-window
  backtests were not done.
* Probabilities are not calibrated.
* The cost-optimal threshold flags about 63% of transactions (precision about 5%), which is
  operationally unrealistic. A real team would cap review capacity and pick a threshold under
  that constraint.
* `card1` is an anonymized attribute shared by many cards, not a card identifier. Features built
  on it describe a group of cards; a group seen in training gets a better feature than an unseen
  one. Anonymous `V*` columns cannot be audited at all.
* The 15 blocks of `V*` columns were defined from null patterns over the full dataset, test
  period included (no labels involved).
* The Isolation Forest in `src/anomaly_detection.py` is a separate experiment with a weak signal.
  The API and the dashboard do not use it.

## Bias and fairness
No protected attributes are in the data, but proxies are likely: email domain, device, browser,
address and country-like fields. No fairness audit (error rates by group) was run. False
positives fall on customers using less common devices, email providers or regions.

## Not intended for
Automated blocking of real customers, credit or identity decisions, any use on data from other
domains, or any deployment without retraining, calibration, drift monitoring and a fairness review.
Do not send real or personal data to the demo API: it has no authentication.

## Reproduce
`make train`, `make evaluate` (needs the Kaggle data in `data/raw/`). Library versions are pinned
because the `.pkl` files are only guaranteed to load with those versions. `make test` runs the
whole suite on synthetic data.

## License of the artifacts
The code is MIT. The files in `models/` were trained on the IEEE-CIS competition data, which has
its own terms; check the competition rules before using them for anything other than study and
research.
