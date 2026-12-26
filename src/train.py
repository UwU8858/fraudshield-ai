"""
Script de entrenamiento de FraudShield.
Ejecuta el pipeline completo: carga → split temporal → feature engineering →
entrenamiento del modelo final → guardado a disco.

Uso: python src/train.py
"""

import os

import joblib
import pandas as pd
from lightgbm import LGBMClassifier

from feature_engineering import (
    COLS_REEMPLAZADAS,
    GRUPOS_V,
    codificar,
    fit_feature_engineering,
    hora_del_dia,
    limpiar_nombre_columna,
    transform_feature_engineering,
)


def cargar_y_unir_datos(ruta_transaction, ruta_identity):
    """Carga los CSV originales y hace el merge (LEFT JOIN)."""
    train_transaction = pd.read_csv(ruta_transaction)
    train_identity = pd.read_csv(ruta_identity)
    df = train_transaction.merge(train_identity, on='TransactionID', how='left')
    # concat instead of df['hour_of_day'] = ...: inserting into a ~430-column frame fragments it
    return pd.concat([df, hora_del_dia(df['TransactionDT']).rename('hour_of_day')], axis=1)


def hacer_split_temporal(df, proporcion_train=0.8):
    """Split temporal 80/20, respetando el orden cronológico."""
    df_sorted = df.sort_values('TransactionDT').reset_index(drop=True)
    split_point = int(len(df_sorted) * proporcion_train)
    train = df_sorted.iloc[:split_point]
    test = df_sorted.iloc[split_point:]
    return train, test


def aplicar_feature_engineering_completo(train_df, test_df, stats):
    """Aplica transform_feature_engineering + One-Hot Encoding a train y test."""
    train_encoded, test_encoded = aplicar_fe_multiple(train_df, [test_df], stats)
    return train_encoded, test_encoded


def aplicar_fe_multiple(train_df, otros, stats):
    """FE + One-Hot: columnas definidas por train; cada df de `otros` se alinea a ellas.

    Devuelve [train_encoded, otro1_encoded, ...].
    """
    train_encoded = codificar(transform_feature_engineering(train_df, stats, GRUPOS_V))
    resultado = [train_encoded]
    for df in otros:
        enc = codificar(transform_feature_engineering(df, stats, GRUPOS_V))
        resultado.append(enc.reindex(columns=train_encoded.columns, fill_value=0))
    return [d.drop(columns=[c for c in COLS_REEMPLAZADAS if c in d.columns]) for d in resultado]


def main():
    print("1. Cargando datos...")
    df = cargar_y_unir_datos(
        "data/raw/train_transaction.csv",
        "data/raw/train_identity.csv"
    )

    print("2. Haciendo split temporal...")
    train, test = hacer_split_temporal(df)

    print("3. Calculando estadísticas de Feature Engineering (fit)...")
    stats = fit_feature_engineering(train, GRUPOS_V)

    print("4. Aplicando Feature Engineering (transform)...")
    train_encoded, test_encoded = aplicar_feature_engineering_completo(train, test, stats)

    cols_excluir = ['isFraud', 'TransactionID', 'TransactionDT']
    feature_cols = [col for col in train_encoded.columns if col not in cols_excluir]

    X_train = train_encoded[feature_cols].copy()
    y_train = train_encoded['isFraud']
    X_test = test_encoded[feature_cols].copy()

    X_train.columns = [limpiar_nombre_columna(col) for col in X_train.columns]
    X_test.columns = [limpiar_nombre_columna(col) for col in X_test.columns]

    print("5. Entrenando modelo LightGBM (configuración default)...")
    modelo = LGBMClassifier(random_state=42)
    modelo.fit(X_train, y_train)

    print("6. Guardando modelo y estadísticas a disco...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(modelo, 'models/modelo_final.pkl')
    joblib.dump(stats, 'models/feature_engineering_stats.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')

    print("Entrenamiento completo. Modelo guardado en models/modelo_final.pkl")

    print("Guardando datasets procesados para reutilización...")
    os.makedirs('data/processed', exist_ok=True)
    train_encoded.to_parquet('data/processed/train_encoded_final.parquet')
    test_encoded.to_parquet('data/processed/test_encoded_final.parquet')


if __name__ == "__main__":
    main()
