"""Decision threshold shared by the API and the dashboard.

Order: env FRAUD_THRESHOLD > models/threshold.json (chosen on validation) > 0.5.
A value that is not a number between 0 and 1 stops the start-up with a clear message.
"""

import json
import math
import os

UMBRAL_POR_DEFECTO = 0.5


def _validar(valor, origen):
    try:
        umbral = float(valor)
    except (TypeError, ValueError):
        umbral = float('nan')
    if not math.isfinite(umbral) or not 0.0 <= umbral <= 1.0:
        raise ValueError(
            f"Umbral inválido en {origen}: {valor!r}. Debe ser un número entre 0 y 1 "
            "con punto decimal, por ejemplo 0.006."
        )
    return umbral


def cargar_umbral(base_dir, entorno=None):
    entorno = os.environ if entorno is None else entorno
    crudo = entorno.get('FRAUD_THRESHOLD')
    if crudo is not None and crudo.strip() != '':
        return _validar(crudo.strip(), 'FRAUD_THRESHOLD')
    ruta = os.path.join(base_dir, 'models', 'threshold.json')
    if os.path.exists(ruta):
        with open(ruta) as f:
            return _validar(json.load(f).get('umbral'), 'models/threshold.json')
    return UMBRAL_POR_DEFECTO
