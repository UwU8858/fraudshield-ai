"""Synthetic raw transactions for tests. Invented values, same columns and types as IEEE-CIS."""
import numpy as np
import pandas as pd

from esquema import CATEGORICAS, NUMERICAS

OPCIONES = {
    'ProductCD': ['W', 'C', 'H', 'R', 'S'], 'card4': ['visa', 'mastercard', 'discover'],
    'card6': ['debit', 'credit'], 'P_emaildomain': ['gmail.com', 'yahoo.com', 'raro.example'],
    'R_emaildomain': ['gmail.com', 'hotmail.com'], 'DeviceType': ['desktop', 'mobile'],
    'DeviceInfo': ['Windows', 'iOS Device', 'SM-A515F Build/RP1A'], 'id_23': ['IP_PROXY:TRANSPARENT'],
    'id_30': ['Windows 10', 'Android 9'], 'id_31': ['chrome 70.0', 'safari 12.0'],
    'id_33': ['1920x1080', '1366x768'], 'id_34': ['match_status:2', 'match_status:-1'],
    'id_15': ['New', 'Found', 'Unknown'],
}
SIEMPRE_PRESENTES = ['TransactionAmt', 'card1', 'ProductCD']


def transacciones_crudas(n, semilla=0, con_etiqueta=True):
    """n raw rows in random time order, with nulls everywhere a real row can have them."""
    rng = np.random.default_rng(semilla)
    datos = {'TransactionID': np.arange(1, n + 1) + 9_000_000,
             'TransactionDT': rng.integers(86_400, 86_400 * 180, n).astype(float)}
    for col in NUMERICAS:
        if col == 'TransactionAmt':
            valores = np.round(rng.gamma(2.0, 60.0, n) + 1.0, 2)
        elif col == 'card1':
            valores = rng.choice([1001, 1002, 1003, 1004, 1005, 1006], n).astype(float)
        else:
            valores = rng.integers(0, 4, n).astype(float)
            valores[rng.random(n) < 0.3] = np.nan
        datos[col] = valores
    for col in CATEGORICAS:
        opciones = OPCIONES.get(col, ['T', 'F'] if col.startswith(('M', 'id_3')) else ['Found', 'NotFound'])
        valores = rng.choice(np.array(opciones, dtype=object), n)
        if col not in SIEMPRE_PRESENTES:
            valores[rng.random(n) < 0.3] = None
        datos[col] = valores
    df = pd.DataFrame(datos)
    if con_etiqueta:
        riesgo = (df['TransactionAmt'] > 150) | (df['C1'].fillna(0) > 2)
        df['isFraud'] = (riesgo & (rng.random(n) < 0.7)).astype(int)
    return df


def fila_a_json(fila):
    """One DataFrame row -> the dict a JSON client would send (NaN/None -> null)."""
    return {k: (None if pd.isna(v) else (v.item() if hasattr(v, 'item') else v)) for k, v in fila.items()}


def datos_codificados(n, stats, feature_cols, semilla=0):
    """Synthetic stand-in for data/processed/test_encoded_final.parquet (what the dashboard reads)."""
    from feature_engineering import GRUPOS_V, codificar, hora_del_dia, transform_feature_engineering
    crudo = transacciones_crudas(n, semilla)
    crudo.loc[0, ['card4', 'card6']] = None             # first row: unknown card network and type
    crudo['hour_of_day'] = hora_del_dia(crudo['TransactionDT'])
    codificado = codificar(transform_feature_engineering(crudo, stats, GRUPOS_V))
    return codificado.reindex(
        columns=list(feature_cols) + ['isFraud', 'TransactionID', 'TransactionDT'], fill_value=0)
