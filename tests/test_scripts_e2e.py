"""`make train` and `make evaluate` from start to finish, on synthetic CSV files in a temp folder."""
import json

import joblib
import pandas as pd
import pytest
from sinteticos import transacciones_crudas

import evaluate
import train

COLS_IDENTIDAD = [f'id_{i:02d}' for i in range(1, 39)] + ['DeviceType', 'DeviceInfo']


@pytest.fixture(scope="module")
def proyecto(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("proyecto")
    (raiz / "data" / "raw").mkdir(parents=True)
    crudo = transacciones_crudas(600, semilla=31)
    de_identidad = [c for c in crudo.columns if c in COLS_IDENTIDAD]
    crudo.drop(columns=de_identidad).to_csv(raiz / "data/raw/train_transaction.csv", index=False)
    # like the real data, only part of the transactions have an identity row
    crudo.loc[crudo.index % 3 == 0, ['TransactionID'] + de_identidad].to_csv(
        raiz / "data/raw/train_identity.csv", index=False)
    return raiz


def test_train_then_evaluate(proyecto, monkeypatch, capsys):
    monkeypatch.chdir(proyecto)
    train.main()
    feature_cols = joblib.load("models/feature_cols.pkl")
    assert not {'isFraud', 'TransactionID', 'TransactionDT'} & set(feature_cols)
    test = pd.read_parquet("data/processed/test_encoded_final.parquet")
    entrenamiento = pd.read_parquet("data/processed/train_encoded_final.parquet")
    assert (len(entrenamiento), len(test)) == (480, 120)
    assert entrenamiento['TransactionDT'].max() <= test['TransactionDT'].min()

    evaluate.main()
    with open("results/metrics.json") as f:
        m = json.load(f)
    assert (m['n_train'], m['n_val'], m['n_test']) == (384, 96, 120)
    assert 0 <= m['pr_auc_test'] <= 1 and 0 <= m['roc_auc_test'] <= 1
    assert 0 < m['umbral_elegido_en_validacion'] < 1
    with open("models/threshold.json") as f:
        assert json.load(f)['umbral'] == m['umbral_elegido_en_validacion']

    # the leaky "oracle" threshold can only match or beat the honest one on test
    honesto = m['costo_test_umbral_validacion']['costo_total']
    assert m['costo_test_umbral_oraculo_(con_fuga)']['costo_total'] <= honesto

    # charging the review of detected frauds only ever adds cost, at most one fee per fraud
    s = m['sensibilidad_revision_cobrada_a_fraudes_detectados']
    assert honesto <= s['umbral_validacion'] <= honesto + 3.47 * m['n_fraudes_test'] + 1e-6
    assert s['marcar_todo'] == pytest.approx(m['costo_test_marcar_todo'] + 3.47 * m['n_fraudes_test'])
    assert s['sin_modelo'] == m['costo_test_sin_modelo']

    # the model saved by train.py is evaluated on the same held-out rows
    assert m['modelo_incluido_(80%_train)']['n_test'] == 120
    for figura in ["results/pr_curve.png", "results/cost_vs_threshold.png"]:
        assert (proyecto / figura).stat().st_size > 5000
