import json
import os

import pytest
from fastapi.testclient import TestClient

import api

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:   # `with` runs the lifespan (loads the model)
        yield c


def test_root(client):
    assert client.get("/").status_code == 200


def test_predict_example(client):
    with open(os.path.join(RAIZ, "ejemplo_transaccion.json")) as f:
        payload = json.load(f)
    r = client.post("/predecir", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probabilidad_fraude"] <= 1.0
    assert body["prediccion"] in {"fraude", "legitima"}
    assert body["umbral"] == api.umbral


def test_threshold_decides_label(client, monkeypatch):
    with open(os.path.join(RAIZ, "ejemplo_transaccion.json")) as f:
        payload = json.load(f)
    monkeypatch.setattr(api, "umbral", 0.0)
    assert client.post("/predecir", json=payload).json()["prediccion"] == "fraude"
    monkeypatch.setattr(api, "umbral", 1.1)
    assert client.post("/predecir", json=payload).json()["prediccion"] == "legitima"


def test_missing_fields_is_an_error_not_a_crash(client):
    r = client.post("/predecir", json={"datos": {"TransactionID": 1}})
    assert r.status_code in (400, 500)


def test_bad_body_is_422(client):
    assert client.post("/predecir", json={}).status_code == 422


def test_api_works_without_anomaly_model(tmp_path, monkeypatch):
    """models/modelo_anomalias.pkl is optional: missing file -> None, API still serves."""
    assert api._cargar_detector_anomalias(str(tmp_path / "no_existe.pkl")) is None
    monkeypatch.setattr(api, "_cargar_detector_anomalias", lambda ruta=None: None)
    with open(os.path.join(RAIZ, "ejemplo_transaccion.json")) as f:
        payload = json.load(f)
    with TestClient(api.app) as c:
        assert c.get("/").json()["detector_anomalias"] is False
        assert c.post("/predecir", json=payload).status_code == 200
