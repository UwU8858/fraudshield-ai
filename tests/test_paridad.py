"""Serving and training must build the same features: the API path, row by row,
has to reproduce the batch pipeline of src/train.py."""
import numpy as np
import pytest
from lightgbm import LGBMClassifier
from sinteticos import fila_a_json, transacciones_crudas

import api
from feature_engineering import GRUPOS_V, fit_feature_engineering, hora_del_dia, limpiar_nombre_columna
from train import aplicar_fe_multiple, hacer_split_temporal

EXCLUIR = ['isFraud', 'TransactionID', 'TransactionDT']


@pytest.fixture(scope="module")
def entrenado():
    crudo = transacciones_crudas(360, semilla=21)
    crudo['hour_of_day'] = hora_del_dia(crudo['TransactionDT'])
    train, test = hacer_split_temporal(crudo)
    stats = fit_feature_engineering(train, GRUPOS_V)
    tr, te = aplicar_fe_multiple(train, [test], stats)
    feature_cols = [c for c in tr.columns if c not in EXCLUIR]

    def X(d):
        m = d[feature_cols].copy()
        m.columns = [limpiar_nombre_columna(c) for c in m.columns]
        return m
    modelo = LGBMClassifier(n_estimators=25, min_child_samples=5, random_state=42, verbose=-1)
    modelo.fit(X(tr), tr['isFraud'])
    return modelo, stats, feature_cols, test, modelo.predict_proba(X(te))[:, 1]


def test_api_reproduces_batch_predictions(client, entrenado, monkeypatch):
    modelo, stats, feature_cols, test, p_batch = entrenado
    monkeypatch.setattr(api, "modelo", modelo)
    monkeypatch.setattr(api, "stats", stats)
    monkeypatch.setattr(api, "feature_cols", feature_cols)
    crudo = test.drop(columns=['isFraud', 'hour_of_day'])
    assert len(set(np.round(p_batch, 4))) > 5            # the toy model is not constant
    for (_, fila), esperado in zip(crudo.iterrows(), p_batch):
        datos = fila_a_json(fila)
        r = client.post("/predecir", json={"datos": datos})
        assert r.status_code == 200, r.text
        assert r.json()["probabilidad_fraude"] == pytest.approx(esperado, abs=5e-5)
        # the same row the way most JSON clients send it: without the null keys
        sin_nulos = {k: v for k, v in datos.items() if v is not None}
        r2 = client.post("/predecir", json={"datos": sin_nulos})
        assert r2.json()["probabilidad_fraude"] == r.json()["probabilidad_fraude"]
