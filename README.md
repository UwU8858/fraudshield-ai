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
(about 2 minutes on a laptop; numbers are in [`results/metrics.json`](results/metrics.json)).

| Metric (test) | Value |
|---|---|
| PR-AUC (random baseline = 0.034) | **0.479** |
| ROC-AUC | 0.892 |
| PR-AUC of the model shipped in `models/` (trained on the first 80%) | 0.523 |

Business cost on the test set, using fixed assumptions (false positive = USD 3.47 review fee,
false negative = amount x 4.41; both are published industry estimates, not measured here):

| Decision rule | Total cost |
|---|---|
| Approve everything (no model) | $2,689,810 |
| Threshold 0.5 (default) | $2,144,326 |
| Flag everything as fraud | $395,733 |
| **Threshold 0.006 (chosen on validation)** | **$311,557** |

![Precision-recall curve](results/pr_curve.png)
![Cost vs threshold](results/cost_vs_threshold.png)

**Read this before quoting the numbers.** With these cost assumptions the cheapest policy is to
flag about 63% of transactions for review, which no real team could do. The model only beats
"flag everything" by about 21%. The 0.5 threshold looks fine by accuracy but is nearly as costly
as having no model. The point of the project is the method (time split, threshold chosen
without seeing test, explicit cost function), not the dollar figure. See the
[model card](docs/model_card.md) for limits and biases.

## Quick start

Python 3.11. The pickled model needs the exact library versions pinned in `requirements.txt`.

```bash
git clone https://github.com/UwU8858/fraudshield-ai.git
cd fraudshield-ai
python3.11 -m venv venv && source venv/bin/activate
make install-dev      # pinned dependencies (API, dashboard, tests)
make test             # 13 tests, no Kaggle data needed
make api              # http://localhost:8000/docs  (uses the model included in models/)
```

Try it:

```bash
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d @ejemplo_transaccion.json
```

### Reproduce training, evaluation and dashboard (needs the Kaggle data)

The Kaggle data is **not redistributed** here (Kaggle competition rules). Accept the rules and
download it yourself, for example with the Kaggle CLI:

```bash
kaggle competitions download -c ieee-fraud-detection -p data/raw && unzip data/raw/*.zip -d data/raw
make train            # feature engineering + LightGBM on the first 80% -> models/, data/processed/
make anomalies        # optional Isolation Forest -> models/modelo_anomalias.pkl (not tracked in git, 93 MB; API/dashboard work without it)
make evaluate         # time-based train/val/test protocol -> results/, models/threshold.json
make dashboard        # Streamlit + SHAP on the test split
```

`make train` needs roughly 8 GB of RAM. Docker: `make docker` builds the API image
(it copies only the files the API needs).

## How it works

```
raw CSV -> src/feature_engineering.py (fit on train, transform anywhere)
        -> LightGBM (models/modelo_final.pkl)
        -> api.py (FastAPI)   app.py (Streamlit + SHAP)
```

* `src/feature_engineering.py`: missing-value flags per block of anonymous `V*` columns, median
  imputation, top-N grouping of high-cardinality categories, amount relative to the card's median.
* `src/costs.py`: the cost function and threshold sweep.
* `src/evaluate.py`: the evaluation protocol that produces every number above.
* `src/anomaly_detection.py`: optional Isolation Forest side-signal (weak; see `docs/09`).
* The API reads the decision threshold from `FRAUD_THRESHOLD`, else `models/threshold.json`, else 0.5.

## Method notes (what was checked)

* **Split:** temporal in all scripts (no shuffling); the tests assert train < val < test in time.
* **Leakage in feature engineering:** none found; every statistic is computed on train only.
* **Threshold selection:** the original notebook picked the cost-optimal threshold (0.0058)
  directly on the test set. That is test-set tuning. It is fixed here: the threshold is picked on
  validation (0.006) and only then evaluated on test. The result was the same in this case, but
  the old procedure could not have shown a problem.
* **Not done:** hyperparameter tuning showed no gain on test and was dropped (see `docs/07`);
  no calibration, no drift monitoring (designed in `docs/14`, not implemented).

## Repository layout

`src/` code, `tests/` pytest suite, `api.py` and `app.py` services, `models/` trained artifacts,
`results/` generated metrics and figures, `docs/` the 15 stage-by-stage write-ups (Spanish) and
[`docs/model_card.md`](docs/model_card.md), `notebooks/` exploration.

## License

MIT, see [LICENSE](LICENSE). The IEEE-CIS data belongs to Vesta/Kaggle and has its own terms.
