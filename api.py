"""
API de FraudShield AI — FastAPI
Expone el modelo entrenado como un servicio HTTP. Recibe los datos crudos
de una transacción, aplica el mismo pipeline de Feature Engineering usado
en entrenamiento, y devuelve la predicción de fraude.

Uso: uvicorn api:app --reload
Documentación interactiva: http://localhost:8000/docs
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, 'logs'), exist_ok=True)
logging.basicConfig(
    filename=os.path.join(BASE_DIR, 'logs', 'predicciones.log'),
    level=logging.INFO,
    format='%(asctime)s | %(message)s'
)

sys.path.append(os.path.join(BASE_DIR, 'src'))
from feature_engineering import GRUPOS_V, limpiar_nombre_columna, transform_feature_engineering  # noqa: E402

modelo = None
stats = None
feature_cols = None
umbral = 0.5
detector_anomalias = None  # opcional: models/modelo_anomalias.pkl (make anomalies)


def _cargar_detector_anomalias(ruta=None):
    """Optional Isolation Forest. If the file is missing, warn and return None."""
    ruta = ruta or os.path.join(BASE_DIR, 'models', 'modelo_anomalias.pkl')
    if not os.path.exists(ruta):
        logging.warning("modelo_anomalias.pkl no existe; se omite la capa de anomalias "
                        "(genera con `make anomalies`).")
        return None
    return joblib.load(ruta)


def _cargar_umbral():
    """Threshold: env FRAUD_THRESHOLD > models/threshold.json (chosen on validation) > 0.5."""
    if os.environ.get('FRAUD_THRESHOLD'):
        return float(os.environ['FRAUD_THRESHOLD'])
    ruta = os.path.join(BASE_DIR, 'models', 'threshold.json')
    if os.path.exists(ruta):
        with open(ruta) as f:
            return float(json.load(f)['umbral'])
    return 0.5


@asynccontextmanager
async def lifespan(app):
    """Load the model and feature-engineering statistics once at startup."""
    global modelo, stats, feature_cols, umbral, detector_anomalias
    modelo = joblib.load(os.path.join(BASE_DIR, 'models', 'modelo_final.pkl'))
    stats = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_engineering_stats.pkl'))
    feature_cols = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_cols.pkl'))
    umbral = _cargar_umbral()
    detector_anomalias = _cargar_detector_anomalias()
    yield


app = FastAPI(title="FraudShield AI API", version="1.0", lifespan=lifespan)


class TransaccionInput(BaseModel):
    """Datos crudos de una transacción, como campos flexibles clave-valor."""
    datos: Dict[str, Any]


@app.get("/")
def raiz():
    return {"mensaje": "FraudShield AI API activa. Ve a /docs para la documentación interactiva.",
            "detector_anomalias": detector_anomalias is not None}


@app.post("/predecir")
def predecir(transaccion: TransaccionInput):
    """
    Recibe los datos crudos de una transacción y devuelve la probabilidad
    de fraude según el modelo entrenado.
    """
    try:
        df_input = pd.DataFrame([transaccion.datos])

        # Forzamos conversión numérica en columnas que puedan serlo, sin
        # romper columnas genuinamente de texto (ProductCD, card4, etc.).
        # errors='ignore' fue removido en pandas 3.0, así que replicamos
        # su comportamiento manualmente con errors='coerce' + verificación.
        for col in df_input.columns:
            convertido = pd.to_numeric(df_input[col], errors='coerce')
            if convertido.notna().sum() > 0 or df_input[col].isna().all():
                df_input[col] = convertido

        df_input['hour_of_day'] = (df_input['TransactionDT'] // 3600) % 24

        df_procesado = transform_feature_engineering(df_input, stats, GRUPOS_V)

        cols_categoricas = ['ProductCD', 'card4', 'card6', 'P_emaildomain_grouped',
                             'R_emaildomain_grouped', 'DeviceInfo_grouped', 'id_30_grouped',
                             'id_31_grouped', 'id_33_grouped', 'M1', 'M2', 'M3', 'M4', 'M5',
                             'M6', 'M7', 'M8', 'M9', 'id_12', 'id_15', 'id_16', 'id_23',
                             'id_27', 'id_28', 'id_29', 'id_34', 'id_35', 'id_36', 'id_37',
                             'id_38', 'DeviceType']
        cols_presentes = [c for c in cols_categoricas if c in df_procesado.columns]
        df_encoded = pd.get_dummies(df_procesado, columns=cols_presentes, dummy_na=True)

        df_encoded = df_encoded.reindex(columns=feature_cols, fill_value=0)
        df_encoded.columns = [limpiar_nombre_columna(c) for c in df_encoded.columns]

        probabilidad = modelo.predict_proba(df_encoded)[0, 1]

        logging.info(
            f"TransactionID={transaccion.datos.get('TransactionID', 'N/A')} | "
            f"probabilidad={round(float(probabilidad), 4)} | "
            f"prediccion={'fraude' if probabilidad >= umbral else 'legitima'}"
        )

        return {
            "probabilidad_fraude": round(float(probabilidad), 4),
            "prediccion": "fraude" if probabilidad >= umbral else "legitima",
            "umbral": umbral
        }

    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Falta el campo requerido: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando la transacción: {e}")
