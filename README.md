# FraudShield AI

[![CI](https://github.com/UwU8858/fraudshield-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/UwU8858/fraudshield-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

*Versión en español: [README.es.md](README.es.md)*

**Fraud detection on card transactions, tuned for business cost instead of accuracy.**
A portfolio project (not a production system): LightGBM trained on the public
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data, a time-based
evaluation, a FastAPI service, a Streamlit dashboard with SHAP explanations and a Docker image.
Aimed at data-science readers who want to see an end-to-end, honestly evaluated fraud model.

## Results

Everything is split **by time** (IEEE-CIS is temporal): train = first 64%, validation = next 16%,
test = last 20% (118,108 transactions, 3.44% fraud). Feature statistics and the model are fit on
train only; the cost threshold is chosen on validation only. Reproduce with `make evaluate`
(a few minutes on a laptop; numbers are in [`results/metrics.json`](results/metrics.json)).

| Metric (test) | Value |
|---|---|
| PR-AUC (random baseline = 0.034) | **0.479** |
| ROC-AUC | 0.892 |
| PR-AUC of the model shipped in `models/` (trained on the first 80%) | 0.523 |

**The test period was not untouched.** Earlier stages of the project compared XGBoost, LightGBM
and CatBoost on this same last 20% ([`docs/06`](docs/06_model_comparison.md)) and decided to keep
the default hyperparameters after looking at the test PR-AUC of two tuning rounds
([`docs/07`](docs/07_hyperparameter_tuning.md)). Only the threshold is chosen strictly on
validation. The test numbers above are therefore somewhat optimistic; the size of that effect
was not measured (a clean estimate needs a period nobody has looked at).

Business cost on the test set, using fixed assumptions (false positive = USD 3.47 review fee,
false negative = amount x 4.41; see [cost assumptions](#cost-assumptions)):

| Decision rule | Total cost | Same, also charging the review of detected fraud |
|---|---|---|
| Approve everything (no model) | $2,689,810 | $2,689,810 |
| Threshold 0.5 (default) | $2,144,326 | $2,148,789 |
| Flag everything for review | $395,733 | $409,835 |
| **Threshold 0.006 (chosen on validation)** | **$311,557** | $325,176 |
| Threshold 0.006 with the model shipped in `models/` (what the API serves) | $330,085 | $343,726 |

![Precision-recall curve](results/pr_curve.png)
![Cost vs threshold](results/cost_vs_threshold.png)

**Read this before quoting the numbers.** With these cost assumptions the cheapest policy is to
flag about 63% of transactions for review (precision about 5%), which no real team could do. The
protocol model only beats "flag everything" by about 21%, and the model the API actually serves
by about 17%. The 0.5 threshold looks fine by accuracy but is nearly as costly as having no
model. The point of the project is the method (time split, threshold chosen without seeing
test, explicit cost function), not the dollar figure. See the [model card](docs/model_card.md)
for limits and biases.

### Cost assumptions

* **False positive = USD 3.47**: the average cost of one manual review according to Signifyd, an
  e-commerce fraud vendor ([blog post, 2025](https://www.signifyd.com/blog/manual-fraud-review/);
  the vendor's own figure, no methodology published).
* **False negative = amount x 4.41**: the "true cost of fraud" multiplier for North American
  financial institutions in the LexisNexis Risk Solutions study surveyed in 2023
  ([press release, April 2024](https://risk.lexisnexis.com/about-us/press-room/press-release/20240424-tcof-financial-services-lending)).
  Later editions report higher multipliers.
* **A detected fraud costs nothing**: its review is not charged and is assumed to always stop
  the fraud. Both are optimistic. The right-hand column of the table charges that review; the
  ranking of the rules does not change.

None of these was measured on this dataset, and they come from different sectors. They are
inputs to show the method, not facts about this data.

## Quick start

Python 3.11. The pickled model needs the exact library versions pinned in `requirements-api.txt`.

```bash
git clone https://github.com/UwU8858/fraudshield-ai.git
cd fraudshield-ai
python3.11 -m venv venv && source venv/bin/activate
make install-dev      # pinned dependencies (API, dashboard, tests)
make test             # whole suite on synthetic data; no Kaggle data needed (a couple of minutes)
make api              # http://localhost:8000/docs  (uses the model included in models/)
```

Try it:

```bash
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d @ejemplo_transaccion.json
```

```json
{"probabilidad_fraude": 0.0298, "decision": "revisar", "umbral": 0.006,
 "campos_omitidos": [], "campos_ignorados": 0, "nota": "..."}
```

The API and the dashboard are in Spanish. `decision` is `revisar` (send to manual review) or
`aprobar` (approve). A 3% score is sent to review because the threshold is 0.6%: that is the
cost-optimal threshold discussed above, not a verdict that the transaction is fraud, and the
probabilities are not calibrated.

What the API accepts:

* `GET /esquema` lists the 433 raw fields. Only `TransactionDT`, `TransactionAmt`, `ProductCD`
  and `card1` are required. A field that is not sent is treated exactly like `null` (it becomes
  NaN, as at training time) and is listed in `campos_omitidos`; unknown keys are ignored.
* Wrong types, non-finite numbers and non-positive amounts are rejected with 422 and the list of
  invalid fields. Bodies over 256 KB get 413; more than `RATE_LIMIT_PER_MINUTE` requests per
  client per minute (default 120, 0 disables) get 429.
* The decision threshold comes from `FRAUD_THRESHOLD`, else `models/threshold.json`, else 0.5,
  and must be a number between 0 and 1. The dashboard uses the same rule.
* It is a demo without authentication: **do not send real or personal data**.
  [`ejemplo_transaccion.json`](ejemplo_transaccion.json) is synthetic.

### Reproduce training, evaluation and dashboard (needs the Kaggle data)

The current tree contains no Kaggle rows (the competition rules do not allow redistributing
them): the API example is synthetic and the notebooks are stored without outputs. Accept the
rules and download the data yourself, for example with the Kaggle CLI:

```bash
kaggle competitions download -c ieee-fraud-detection -p data/raw && unzip data/raw/*.zip -d data/raw
make train            # feature engineering + LightGBM on the first 80% -> models/, data/processed/
make evaluate         # time-based train/val/test protocol -> results/, models/threshold.json
make dashboard        # Streamlit + SHAP on the test split
make anomalies        # optional, separate experiment: Isolation Forest -> models/modelo_anomalias.pkl (93 MB, not in git)
```

`make train` needs roughly 8 GB of RAM. Docker: `make docker` builds the API image
(it copies only the files the API needs and runs as an unprivileged user).

## How it works

```
raw CSV -> src/feature_engineering.py (fit on train, transform anywhere)
        -> LightGBM (models/modelo_final.pkl)
        -> api.py (FastAPI)   app.py (Streamlit + SHAP)
```

* `src/feature_engineering.py`: missing-value flags per block of anonymous `V*` columns, median
  imputation, top-N grouping of high-cardinality categories, amount relative to the median of its
  `card1` group. Training and the API call the same functions.
* `src/esquema.py`: the raw input schema and the validation the API applies to every request.
* `src/costs.py`: the cost function and threshold sweep.
* `src/evaluate.py`: the evaluation protocol that produces every number above.
* `src/tablero.py`: the dashboard's helpers (labels and the text version of the SHAP chart).
* `src/anomaly_detection.py`: a separate Isolation Forest experiment (weak signal; see
  [`docs/09`](docs/09_anomaly_detection.md)). The API, the dashboard and the decision do not use it.
* Logging: the API writes one line per prediction to `logs/predicciones.log` (rotated).

## Method notes (what was checked)

* **Split:** temporal in all scripts (no shuffling). `tests/test_split_y_fuga.py` asserts that
  train, validation and test are ordered in time and that both scripts hold out the same last 20%.
* **Leakage in feature engineering:** every statistic (medians, top categories, median amount per
  `card1` group) is computed on train only, and a test checks that changing validation or test
  rows does not change them. One exception, stated for completeness: the 15 blocks of `V*`
  columns (`GRUPOS_V`) were defined from null patterns over all 590,540 rows, test period
  included. Labels were not involved.
* **Training vs serving:** `tests/test_paridad.py` checks that the API, row by row, reproduces the
  predictions of the batch pipeline.
* **Threshold selection:** the original notebook picked the cost-optimal threshold (0.0058)
  directly on the test set. That is test-set tuning. It is fixed here: the threshold is picked on
  validation (0.006) and only then evaluated on test. The result was the same in this case, but
  the old procedure could not have shown a problem.
* **Model and hyperparameter selection looked at test** (see Results). Hyperparameter tuning was
  dropped because it showed no gain on test (`docs/07`), which is itself a decision made on test.
* **`card1` is not a card number.** It is an anonymized attribute shared by many cards (one value
  has more than 3,000 test transactions, and hundreds of values mix card networks or types). The
  feature built on it is "amount relative to the median of its `card1` group".
* **Which PR-AUC is which:** 0.479 is the protocol model (trained on 64%, `make evaluate`); 0.523
  is the shipped model (trained on 80%, same test rows); 0.480 in `docs/07` is the notebook run of
  the protocol setup; 0.514 in `docs/06` is a notebook run at that stage (80% train) that no
  script reproduces.
* **Not done:** no calibration, no drift monitoring (designed in `docs/14`, not implemented; only
  the prediction log exists), no fairness audit, no rolling-window backtest.

The stage-by-stage documents in `docs/` are the project log as it was written; where a figure or
a claim there is out of date, a note at the top says so and this README and
`results/metrics.json` are the reference.

## Repository layout

`src/` code, `tests/` pytest suite (synthetic data only), `api.py` and `app.py` services, `models/` trained artifacts,
`results/` generated metrics and figures, `docs/` the 15 stage-by-stage write-ups (Spanish) and
[`docs/model_card.md`](docs/model_card.md), `notebooks/` exploration.

## License

MIT for the code, see [LICENSE](LICENSE). The IEEE-CIS data belongs to Vesta/Kaggle and has its
own terms. The trained artifacts in `models/` were derived from that data, so check the
competition rules before using them for anything other than study and research.
