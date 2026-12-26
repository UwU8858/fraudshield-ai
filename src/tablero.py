"""Pure helpers of the Streamlit dashboard (no Streamlit import, so they are unit-tested)."""

import re

import numpy as np
import pandas as pd

DESCONOCIDO = "Desconocido"

REDES = {'visa': 'Visa', 'mastercard': 'Mastercard', 'american express': 'American Express',
         'discover': 'Discover'}
TIPOS = {'debit': 'Débito', 'credit': 'Crédito', 'debit or credit': 'Débito o crédito',
         'charge card': 'Tarjeta de cargo'}


def categoria_activa(fila, prefijo, etiquetas=None):
    """Value of a one-hot group in a one-row frame, e.g. prefix 'card4_' -> 'Visa'.

    Missing values (the `<prefijo>nan` column) and rows with no active column are
    shown as 'Desconocido', never as the text 'nan'.
    """
    for col in fila.columns:
        if col.startswith(prefijo) and bool(fila[col].iloc[0]):
            valor = col[len(prefijo):]
            if valor.lower() == 'nan':
                return DESCONOCIDO
            return (etiquetas or {}).get(valor, valor)
    return DESCONOCIDO


_DESCRIPCIONES = [
    (r'^TransactionAmt$', "Monto de la transacción (USD)"),
    (r'^amt_relative_to_card$', "Monto dividido entre la mediana de su grupo card1 en entrenamiento"),
    (r'^hour_of_day$', "Hora del día (0 a 23)"),
    (r'^v_grp(\d+)_is_missing$', "Indica si falta el bloque {0} de variables V"),
    (r'^card[1235]$', "Atributo anonimizado de la tarjeta (no la identifica)"),
    (r'^card4_', "Red de la tarjeta"),
    (r'^card6_', "Tipo de tarjeta"),
    (r'^ProductCD_', "Código de producto"),
    (r'^addr[12]$', "Zona de la dirección (anonimizada)"),
    (r'^dist[12]$', "Distancia (anonimizada)"),
    (r'^[PR]_emaildomain_grouped_', "Dominio de correo (agrupado)"),
    (r'^C\d+$', "Conteo anonimizado"),
    (r'^D\d+$', "Días entre eventos (anonimizado)"),
    (r'^M\d_', "Coincidencia de datos (anonimizada)"),
    (r'^V\d+$', "Variable anonimizada del proveedor"),
    (r'^Device', "Dispositivo"),
    (r'^id_', "Dato de identidad o red (anonimizado)"),
]


def describir_variable(nombre):
    """Short plain-language description of a model feature."""
    for patron, texto in _DESCRIPCIONES:
        m = re.match(patron, nombre)
        if m:
            return texto.format(*m.groups())
    return "Variable del modelo"


def _formatear_valor(valor):
    if isinstance(valor, (bool, np.bool_)):
        return "Sí" if valor else "No"
    if pd.isna(valor):
        return "Sin dato"
    return f"{float(valor):,.4g}"


def tabla_contribuciones(valores_shap, valores_fila, nombres, n=10):
    """The n largest SHAP contributions of one prediction as a table (text twin of the chart)."""
    valores_shap = np.asarray(valores_shap, dtype=float)
    orden = np.argsort(-np.abs(valores_shap))[:n]
    filas = []
    for i in orden:
        contribucion = float(valores_shap[i])
        filas.append({
            'Variable': nombres[i],
            'Qué es': describir_variable(nombres[i]),
            'Valor en esta transacción': _formatear_valor(valores_fila[i]),
            'Contribución (log-odds)': round(contribucion, 3),
            'Efecto': "Sube el riesgo" if contribucion > 0 else "Baja el riesgo",
        })
    return pd.DataFrame(filas)


def resumen_grupo(transacciones, probabilidades, umbral):
    """Table of the transactions that share a card1 value, in time order."""
    resumen = pd.DataFrame({
        'TransactionID': transacciones['TransactionID'].to_numpy(),
        'Monto (USD)': np.round(transacciones['TransactionAmt'].to_numpy(dtype=float), 2),
        'Probabilidad estimada (%)': np.round(np.asarray(probabilidades) * 100, 2),
        'Decisión': np.where(np.asarray(probabilidades) >= umbral, "Revisar", "Aprobar"),
        'Fraude real': np.where(transacciones['isFraud'].to_numpy() == 1, "Sí", "No"),
    })
    orden = 'TransactionDT' if 'TransactionDT' in transacciones.columns else 'TransactionID'
    return resumen.iloc[np.argsort(transacciones[orden].to_numpy(), kind='stable')].reset_index(drop=True)
