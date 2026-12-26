"""
API de FraudShield AI — FastAPI
Expone el modelo entrenado como un servicio HTTP. Recibe los datos crudos
de una transacción, los valida contra el esquema (src/esquema.py), aplica el
mismo pipeline de Feature Engineering usado en entrenamiento y devuelve la
probabilidad de fraude y la decisión (revisar o aprobar).

Uso: uvicorn api:app --reload
Documentación interactiva: http://localhost:8000/docs
"""

import logging
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))
from esquema import (  # noqa: E402
    CATEGORICAS,
    NUMERICAS,
    OBLIGATORIOS,
    TransaccionInvalida,
    validar_transaccion,
)
from feature_engineering import transformar_para_modelo  # noqa: E402
from umbral import cargar_umbral  # noqa: E402

MAX_CUERPO_BYTES = 256 * 1024     # the full example is about 10 KB
MAX_CLAVES = 1000                 # the schema has 433 fields
MAX_ERRORES_EN_RESPUESTA = 50

NOTA_DECISION = (
    "'revisar' significa enviar la transacción a revisión manual; no es un veredicto de fraude. "
    "El umbral se eligió para minimizar un costo supuesto (revisar es barato, dejar pasar un "
    "fraude es caro), por eso es bajo. La probabilidad no está calibrada."
)

DESCRIPCION = (
    "Demo de portafolio: puntúa una transacción con el modelo LightGBM entrenado sobre IEEE-CIS.\n\n"
    "**No es un servicio de producción y no tiene autenticación. No envíes datos reales ni "
    "datos personales**: usa `ejemplo_transaccion.json` (sintético).\n\n"
    "`GET /esquema` lista los campos. Solo cuatro son obligatorios; un campo que no se envía "
    "equivale a enviarlo como `null`."
)


def _crear_logger():
    """One line per prediction in logs/predicciones.log, rotated so it cannot grow forever."""
    logger = logging.getLogger('fraudshield')
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        os.makedirs(os.path.join(BASE_DIR, 'logs'), exist_ok=True)
        handler = RotatingFileHandler(os.path.join(BASE_DIR, 'logs', 'predicciones.log'),
                                      maxBytes=5_000_000, backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
        logger.addHandler(handler)
    return logger


logger = _crear_logger()


class LimitadorPorCliente:
    """At most `max_por_minuto` requests per client in any 60-second window (0 = no limit).

    In memory and per process: enough to stop one client from keeping the CPU busy in a
    demo. A real deployment would enforce this at the gateway.
    """

    VENTANA = 60.0
    MAX_CLIENTES = 10_000

    def __init__(self, max_por_minuto):
        self.max_por_minuto = max_por_minuto
        self._llegadas = {}
        self._candado = threading.Lock()

    def permitir(self, cliente, ahora=None):
        if self.max_por_minuto <= 0:
            return True
        ahora = time.monotonic() if ahora is None else ahora
        with self._candado:
            if len(self._llegadas) > self.MAX_CLIENTES:
                self._llegadas.clear()
            llegadas = self._llegadas.setdefault(cliente, deque())
            while llegadas and ahora - llegadas[0] >= self.VENTANA:
                llegadas.popleft()
            if len(llegadas) >= self.max_por_minuto:
                return False
            llegadas.append(ahora)
            return True


def _limite_por_minuto():
    crudo = os.environ.get('RATE_LIMIT_PER_MINUTE', '120')
    try:
        return max(0, int(crudo))
    except ValueError:
        raise ValueError(f"RATE_LIMIT_PER_MINUTE debe ser un entero, recibido: {crudo!r}") from None


modelo = None
stats = None
feature_cols = None
umbral = 0.5
limitador = LimitadorPorCliente(_limite_por_minuto())


@asynccontextmanager
async def lifespan(app):
    """Load the model and feature-engineering statistics once at startup."""
    global modelo, stats, feature_cols, umbral
    umbral = cargar_umbral(BASE_DIR)          # fails here, with a clear message, if it is invalid
    modelo = joblib.load(os.path.join(BASE_DIR, 'models', 'modelo_final.pkl'))
    stats = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_engineering_stats.pkl'))
    feature_cols = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_cols.pkl'))
    yield


app = FastAPI(title="FraudShield AI API", version="2.0", description=DESCRIPCION, lifespan=lifespan)


class LimiteDeCuerpo:
    """Reject request bodies larger than `max_bytes` with 413, declared or streamed."""

    def __init__(self, app, max_bytes):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        declarado = dict(scope['headers']).get(b'content-length', b'')
        if declarado.isdigit() and int(declarado) > self.max_bytes:
            await self._rechazar(send)
            return

        recibidos = 0

        async def recibir():
            nonlocal recibidos
            mensaje = await receive()
            if mensaje['type'] == 'http.request':
                recibidos += len(mensaje.get('body', b''))
                if recibidos > self.max_bytes:
                    raise HTTPException(status_code=413, detail=self._detalle())
            return mensaje

        await self.app(scope, recibir, send)

    def _detalle(self):
        return f"El cuerpo de la petición supera el máximo de {self.max_bytes} bytes."

    async def _rechazar(self, send):
        cuerpo = ('{"detail":"' + self._detalle() + '"}').encode('utf-8')
        await send({'type': 'http.response.start', 'status': 413,
                    'headers': [(b'content-type', b'application/json'),
                                (b'content-length', str(len(cuerpo)).encode())]})
        await send({'type': 'http.response.body', 'body': cuerpo})


app.add_middleware(LimiteDeCuerpo, max_bytes=MAX_CUERPO_BYTES)


class TransaccionInput(BaseModel):
    """Datos crudos de una transacción: los campos de `GET /esquema`, por nombre."""
    datos: Dict[str, Any] = Field(
        ...,
        description="Campos crudos de la transacción. Obligatorios: TransactionDT, TransactionAmt, "
                    "ProductCD y card1. Los demás pueden omitirse o ir como null.",
        examples=[{"TransactionID": 3100001, "TransactionDT": 3506400, "TransactionAmt": 59.5,
                   "ProductCD": "W", "card1": 12345, "card4": "visa", "card6": "debit"}],
    )

    @field_validator('datos')
    @classmethod
    def _no_demasiadas_claves(cls, datos):
        if len(datos) > MAX_CLAVES:
            raise ValueError(f"demasiados campos ({len(datos)}); el máximo es {MAX_CLAVES}")
        return datos


@app.get("/")
def raiz():
    return {"mensaje": "FraudShield AI API activa (demo de portafolio; no envíes datos reales). "
                       "Ve a /docs para la documentación interactiva y a /esquema para los campos."}


@app.get("/esquema")
def esquema():
    """Campos crudos que acepta `POST /predecir`."""
    return {
        "obligatorios": OBLIGATORIOS,
        "opcionales_que_no_son_variables": ["TransactionID"],
        "numericos": NUMERICAS,
        "categoricos": CATEGORICAS,
        "nota": "Un campo ausente equivale a null. Las claves que no están en el esquema se ignoran.",
    }


@app.post("/predecir")
def predecir(transaccion: TransaccionInput, request: Request):
    """
    Recibe los datos crudos de una transacción y devuelve la probabilidad de
    fraude y la decisión con el umbral vigente: `revisar` (revisión manual) o `aprobar`.

    Respuestas de error: 422 con la lista de campos inválidos, 413 si el cuerpo es
    demasiado grande, 429 si un cliente supera el límite de peticiones por minuto.
    """
    cliente = request.client.host if request.client else 'desconocido'
    if not limitador.permitir(cliente):
        raise HTTPException(status_code=429, detail="Demasiadas peticiones; intenta de nuevo en un minuto.")

    try:
        fila, transaction_id, omitidos, ignorados = validar_transaccion(transaccion.datos)
    except TransaccionInvalida as e:
        raise HTTPException(status_code=422, detail={
            "mensaje": "La transacción tiene campos inválidos; no se puntuó.",
            "total_errores": len(e.errores),
            "errores": e.errores[:MAX_ERRORES_EN_RESPUESTA],
        }) from None

    try:
        numericas = ['TransactionDT'] + NUMERICAS
        df_input = pd.concat([
            pd.DataFrame([[fila[c] for c in numericas]], columns=numericas, dtype='float64'),
            pd.DataFrame([[fila[c] for c in CATEGORICAS]], columns=CATEGORICAS, dtype=object),
        ], axis=1)
        X = transformar_para_modelo(df_input, stats, feature_cols)
        probabilidad = float(modelo.predict_proba(X)[0, 1])
    except Exception:
        logger.exception("Error interno al puntuar TransactionID=%s", transaction_id)
        raise HTTPException(status_code=500,
                            detail="Error interno al procesar la transacción.") from None

    decision = "revisar" if probabilidad >= umbral else "aprobar"
    logger.info("TransactionID=%s | probabilidad=%.4f | decision=%s",
                'N/A' if transaction_id is None else transaction_id, probabilidad, decision)

    return {
        "probabilidad_fraude": round(probabilidad, 4),
        "decision": decision,
        "umbral": umbral,
        "campos_omitidos": omitidos,
        "campos_ignorados": ignorados,
        "nota": NOTA_DECISION,
    }
