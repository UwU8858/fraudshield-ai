PY ?= python
.PHONY: install install-dev train anomalies evaluate api dashboard test coverage lint docker

install:            ## API + training deps (the Docker image uses requirements-api.txt only)
	$(PY) -m pip install -r requirements.txt

install-dev:        ## runtime + tests + lint + dashboard
	$(PY) -m pip install -r requirements-dev.txt -r requirements-dashboard.txt

train:              ## FE + LightGBM on the first 80% (needs data/raw/*.csv); writes models/ and data/processed/
	$(PY) src/train.py

anomalies:          ## optional Isolation Forest -> models/modelo_anomalias.pkl (needs data/processed/, so run `make train` first)
	$(PY) src/anomaly_detection.py

evaluate:           ## honest train/val/test protocol; writes results/ and models/threshold.json
	$(PY) src/evaluate.py

api:                ## http://localhost:8000/docs  (uses the model shipped in models/)
	$(PY) -m uvicorn api:app --host 0.0.0.0 --port 8000

dashboard:          ## needs data/processed/ (run `make train` first)
	$(PY) -m streamlit run app.py

test:               ## whole suite on synthetic data (no Kaggle data needed), about a minute
	$(PY) -m pytest -q

coverage:           ## same, with the coverage report and the minimum enforced in CI
	$(PY) -m pytest -q --cov --cov-report=term-missing

lint:
	$(PY) -m ruff check .

docker:
	docker build -t fraudshield-api . && docker run --rm -p 8000:8000 fraudshield-api
