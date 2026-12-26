"""Honest evaluation protocol for FraudShield.

IEEE-CIS is temporal, so everything is split by time (no shuffling):

    train (first 64%)  ->  validation (next 16%)  ->  test (last 20%)

* Feature-engineering statistics and the model are fit on `train` only.
* The business-cost threshold is chosen on `validation` only.
* `test` is only scored at the end, to report PR-AUC / ROC-AUC and the cost at
  the threshold that was already chosen. Nothing in this script is tuned on it.

Caveat: the project did look at this same last 20% before this script existed.
The model family (docs/06) and the decision to keep the default hyperparameters
(docs/07) were taken with test scores in view, so the test numbers are not a
fully untouched estimate. The README says so next to the results.

For comparison it also reports what the (leaky) shortcut would have given:
choosing the threshold directly on test.

Outputs: results/metrics.json, results/pr_curve.png,
results/cost_vs_threshold.png and models/threshold.json.

Usage: python src/evaluate.py
"""

import json
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.append(os.path.dirname(__file__))
from costs import COSTO_FP, barrer_umbrales, calcular_costo_total, mejor_umbral  # noqa: E402
from feature_engineering import GRUPOS_V, fit_feature_engineering, limpiar_nombre_columna  # noqa: E402
from train import aplicar_fe_multiple, cargar_y_unir_datos  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UMBRALES = np.unique(np.concatenate([np.arange(0.001, 0.05, 0.001), np.arange(0.05, 1.0, 0.01)]))


def split_temporal_3(df, p_train=0.64, p_val=0.16):
    df = df.sort_values('TransactionDT').reset_index(drop=True)
    n = len(df)
    a, b = int(n * p_train), int(n * (p_train + p_val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def preparar_X(encoded):
    X = encoded.drop(columns=['isFraud', 'TransactionID', 'TransactionDT'])
    X.columns = [limpiar_nombre_columna(c) for c in X.columns]
    return X


def main():
    os.makedirs('results', exist_ok=True)
    df = cargar_y_unir_datos("data/raw/train_transaction.csv", "data/raw/train_identity.csv")
    train, val, test = split_temporal_3(df)
    del df
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    # <= and not <: two transactions can share the same second at a boundary
    assert train.TransactionDT.max() <= val.TransactionDT.min()
    assert val.TransactionDT.max() <= test.TransactionDT.min()

    stats = fit_feature_engineering(train, GRUPOS_V)
    tr_e, va_e, te_e = aplicar_fe_multiple(train, [val, test], stats)

    modelo = LGBMClassifier(random_state=42, verbose=-1)
    modelo.fit(preparar_X(tr_e), tr_e['isFraud'])

    p_val = modelo.predict_proba(preparar_X(va_e))[:, 1]
    p_test = modelo.predict_proba(preparar_X(te_e))[:, 1]
    y_val, y_test = va_e['isFraud'].values, te_e['isFraud'].values
    m_val, m_test = va_e['TransactionAmt'].values, te_e['TransactionAmt'].values

    filas_val = barrer_umbrales(y_val, p_val, m_val, UMBRALES)
    filas_test = barrer_umbrales(y_test, p_test, m_test, UMBRALES)
    u_val = mejor_umbral(filas_val)['umbral']          # honest choice
    u_oracle = mejor_umbral(filas_test)['umbral']      # leaky choice (for comparison)

    def costo_en_test(u):
        r = calcular_costo_total(y_test, p_test >= u, m_test)
        r['umbral'] = float(u)
        return r

    sin_modelo = calcular_costo_total(y_test, np.zeros(len(y_test)), m_test)['costo_total']
    todo_fraude = calcular_costo_total(y_test, np.ones(len(y_test)), m_test)['costo_total']

    def con_revision_cobrada(y, pred, montos):
        """Same cost, but the review of each detected fraud is charged too."""
        return calcular_costo_total(y, pred, montos, costo_revision_vp=COSTO_FP)['costo_total']

    metrics = {
        'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
        'fraud_rate_test': float(y_test.mean()),
        'pr_auc_val': float(average_precision_score(y_val, p_val)),
        'pr_auc_test': float(average_precision_score(y_test, p_test)),
        'roc_auc_test': float(roc_auc_score(y_test, p_test)),
        'umbral_elegido_en_validacion': u_val,
        'costo_test_umbral_validacion': costo_en_test(u_val),
        'costo_test_umbral_0_5': costo_en_test(0.5),
        'umbral_oraculo_test_(con_fuga)': u_oracle,
        'costo_test_umbral_oraculo_(con_fuga)': costo_en_test(u_oracle),
        'costo_test_sin_modelo': sin_modelo,
        'costo_test_marcar_todo': todo_fraude,
        'costo_test_por_umbral': {f"{r['umbral']:.3f}": round(r['costo_total'], 2)
                                  for r in filas_test if round(r['umbral'], 3) in
                                  (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)},
        'n_fraudes_test': int(y_test.sum()),
        'fraccion_marcada_test_umbral_validacion': float((p_test >= u_val).mean()),
        # Sensitivity of the cost assumption "a detected fraud costs nothing".
        'sensibilidad_revision_cobrada_a_fraudes_detectados': {
            'umbral_validacion': con_revision_cobrada(y_test, p_test >= u_val, m_test),
            'umbral_0_5': con_revision_cobrada(y_test, p_test >= 0.5, m_test),
            'marcar_todo': con_revision_cobrada(y_test, np.ones(len(y_test)), m_test),
            'sin_modelo': sin_modelo,
        },
    }
    # Shipped model (trained on the first 80% by src/train.py), same test rows.
    ruta_test = 'data/processed/test_encoded_final.parquet'
    if os.path.exists('models/modelo_final.pkl') and os.path.exists(ruta_test):
        enviado = joblib.load('models/modelo_final.pkl')
        cols = joblib.load('models/feature_cols.pkl')
        t = pd.read_parquet(ruta_test)
        Xt = t[cols].copy()
        Xt.columns = [limpiar_nombre_columna(c) for c in Xt.columns]
        pe = enviado.predict_proba(Xt)[:, 1]
        r = calcular_costo_total(t['isFraud'].values, pe >= u_val, t['TransactionAmt'].values)
        metrics['modelo_incluido_(80%_train)'] = {
            'n_test': len(t),
            'pr_auc_test': float(average_precision_score(t['isFraud'], pe)),
            'roc_auc_test': float(roc_auc_score(t['isFraud'], pe)),
            'costo_test_umbral_validacion': r,
            'fraccion_marcada_test_umbral_validacion': float((pe >= u_val).mean()),
            'costo_test_umbral_validacion_con_revision_cobrada': con_revision_cobrada(
                t['isFraud'].values, pe >= u_val, t['TransactionAmt'].values),
        }

    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open('models/threshold.json', 'w') as f:
        json.dump({'umbral': u_val,
                   'nota': 'Elegido en validacion (ver src/evaluate.py); el test no se uso para elegirlo.'},
                  f, indent=2)

    # Figure 1: PR curve (test)
    prec, rec, _ = precision_recall_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(rec, prec, lw=2, label=f"LightGBM (PR-AUC = {metrics['pr_auc_test']:.3f})")
    ax.axhline(y_test.mean(), color='gray', ls='--', label=f"Random ({y_test.mean():.3f})")
    ax.set(xlabel='Recall', ylabel='Precision', title='Precision-Recall, temporal hold-out (last 20%)')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig('results/pr_curve.png', dpi=130)
    plt.close(fig)

    # Figure 2: cost vs threshold (validation vs test)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([r['umbral'] for r in filas_val], [r['costo_total'] / len(y_val) for r in filas_val],
            label='Validation (threshold chosen here)')
    ax.plot([r['umbral'] for r in filas_test], [r['costo_total'] / len(y_test) for r in filas_test],
            label='Test (only reported)')
    ax.axvline(u_val, color='k', ls=':', label=f'Chosen threshold = {u_val:.3f}')
    ax.set_xscale('log')
    ax.set(xlabel='Decision threshold', ylabel='Business cost per transaction (USD)',
           title='Cost vs threshold')
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig('results/cost_vs_threshold.png', dpi=130)
    plt.close(fig)

    print(json.dumps({k: v for k, v in metrics.items() if k != 'costo_test_por_umbral'},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
