"""
Dashboard de FraudShield AI — Streamlit
Permite elegir una transacción del periodo de prueba y ver la probabilidad
que le da el modelo, la decisión con el umbral vigente y su explicación SHAP
(en gráfica y en tabla), además de las demás transacciones que comparten su
valor de `card1` (un atributo anonimizado, no un número de tarjeta).

Uso: streamlit run app.py
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))
from feature_engineering import limpiar_nombre_columna  # noqa: E402
from tablero import REDES, TIPOS, categoria_activa, resumen_grupo, tabla_contribuciones  # noqa: E402
from umbral import cargar_umbral  # noqa: E402

RUTA_TEST = os.environ.get(
    'FRAUDSHIELD_TEST_PARQUET',
    os.path.join(BASE_DIR, 'data', 'processed', 'test_encoded_final.parquet'))
MAX_BARRAS = 300
COLOR_FRAUDE = '#c0392b'
COLOR_LEGITIMA = '#4878a8'

st.set_page_config(page_title="FraudShield AI", layout="wide")

st.title("FraudShield AI")
st.markdown(
    "Demo de portafolio: cómo puntúa el modelo las transacciones del periodo de prueba "
    "(datos públicos y anonimizados de IEEE-CIS). No es un sistema en producción."
)


@st.cache_resource
def cargar_modelo_y_datos(ruta_test):
    """Carga el modelo, las columnas, los datos de test y el explicador una sola vez."""
    modelo = joblib.load(os.path.join(BASE_DIR, 'models', 'modelo_final.pkl'))
    feature_cols = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_cols.pkl'))
    if not os.path.exists(ruta_test):
        return modelo, feature_cols, None, None
    test_encoded = pd.read_parquet(ruta_test)
    explainer = shap.TreeExplainer(modelo)
    return modelo, feature_cols, test_encoded, explainer


def matriz_modelo(filas, feature_cols):
    X = filas[feature_cols].copy()
    X.columns = [limpiar_nombre_columna(c) for c in X.columns]
    return X


UMBRAL = cargar_umbral(BASE_DIR)
modelo, feature_cols, test_encoded, explainer = cargar_modelo_y_datos(RUTA_TEST)

if test_encoded is None:
    st.error(
        "Faltan los datos de prueba (`data/processed/test_encoded_final.parquet`). "
        "Los datos de Kaggle no se incluyen en el repositorio: descárgalos (ver README) "
        "y ejecuta `make train`."
    )
    st.stop()

with st.expander("Cómo leer esta página"):
    st.markdown(
        f"""
- **Probabilidad estimada de fraude**: la salida del modelo para esa transacción. No está
  calibrada, así que sirve para ordenar transacciones, no como porcentaje exacto.
- **Decisión**: la transacción se envía a revisión manual si su probabilidad es igual o mayor
  que el umbral ({UMBRAL:.1%}). El umbral es bajo a propósito: con los costos supuestos, revisar
  una transacción cuesta 3.47 USD y dejar pasar un fraude cuesta 4.41 veces su monto.
  «Revisar» no significa que sea fraude.
- **Etiqueta real**: lo que pasó de verdad según el dataset. Solo se conoce porque son datos
  históricos.
- **Nombres como V258, C13, D2 o id_02**: columnas que el proveedor de los datos anonimizó; su
  significado exacto no es público. La tabla de la explicación dice de qué tipo es cada una.
"""
    )

# ---------------------------------------------------------------------
# Sección 1: una transacción
# ---------------------------------------------------------------------

st.sidebar.header("Transacción")
id_seleccionado = st.sidebar.selectbox(
    "ID de la transacción (TransactionID)",
    options=test_encoded['TransactionID'].tolist(),
    help="Transacciones del último 20% del periodo, que el modelo no vio al entrenar.",
)

fila = test_encoded[test_encoded['TransactionID'] == id_seleccionado]
X_fila = matriz_modelo(fila, feature_cols)
probabilidad = float(modelo.predict_proba(X_fila)[0, 1])
a_revision = probabilidad >= UMBRAL
es_fraude_real = int(fila['isFraud'].iloc[0]) == 1

st.header(f"Transacción {id_seleccionado}")

col_prob, col_umbral, col_decision = st.columns([1, 1, 2])
with col_prob:
    st.metric("Probabilidad estimada de fraude", f"{probabilidad:.1%}")
with col_umbral:
    st.metric("Umbral de revisión", f"{UMBRAL:.1%}",
              help="Elegido en el periodo de validación para minimizar el costo supuesto.")
with col_decision:
    if a_revision:
        st.warning("**Decisión: enviar a revisión manual.** La probabilidad alcanza el umbral; "
                   "no significa que sea fraude.")
    else:
        st.success("**Decisión: aprobar.** La probabilidad queda por debajo del umbral.")
    st.caption(f"Etiqueta real en el dataset: {'fraude' if es_fraude_real else 'no fraude'}.")

st.subheader("Detalles de la transacción")

card1_actual = int(fila['card1'].iloc[0])
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Monto (USD)", f"${fila['TransactionAmt'].iloc[0]:,.2f}")
with col2:
    st.metric("Código de producto", categoria_activa(fila, 'ProductCD_'),
              help="Categoría de producto anonimizada del dataset (W, C, H, R o S).")
with col3:
    st.metric("Red de la tarjeta", categoria_activa(fila, 'card4_', REDES))
with col4:
    st.metric("Tipo de tarjeta", categoria_activa(fila, 'card6_', TIPOS))
with col5:
    st.metric("Grupo anónimo card1", f"{card1_actual}",
              help="Atributo anonimizado de la tarjeta. Lo comparten muchas tarjetas distintas: "
                   "no es un número de tarjeta ni identifica a una persona.")

st.subheader("Por qué el modelo dio esta probabilidad (SHAP)")
st.markdown(
    "Cada barra es una variable. Las **rojas** empujan hacia fraude y las **azules** hacia "
    "legítima; el largo indica cuánto. La escala es log-odds, la unidad interna del modelo, no "
    "puntos porcentuales: `E[f(X)]` es el punto de partida promedio y `f(x)` el resultado de "
    "esta transacción. Debajo está la misma información en una tabla."
)

valores_shap = explainer.shap_values(X_fila)[0]

fig, _ = plt.subplots(figsize=(7, 4))
shap.plots.waterfall(
    shap.Explanation(
        values=valores_shap,
        base_values=explainer.expected_value,
        data=X_fila.iloc[0],
        feature_names=list(feature_cols),
    ),
    show=False,
)
st.pyplot(plt.gcf())
plt.close('all')

st.markdown("**Las 10 variables que más pesaron en esta predicción**")
st.dataframe(
    tabla_contribuciones(valores_shap, X_fila.iloc[0].tolist(), list(feature_cols)),
    width='stretch', hide_index=True,
)

# ---------------------------------------------------------------------
# Sección 2: transacciones con el mismo valor de card1
# ---------------------------------------------------------------------

st.header(f"Otras transacciones del grupo card1 = {card1_actual}")

del_grupo = test_encoded[test_encoded['card1'] == card1_actual]
st.markdown(
    f"`card1` es un atributo anonimizado que comparten muchas tarjetas, así que esto **no es el "
    f"historial de una tarjeta**: son las {len(del_grupo):,} transacciones del periodo de prueba "
    f"con el mismo valor, en orden cronológico."
)

resumen = resumen_grupo(del_grupo, modelo.predict_proba(matriz_modelo(del_grupo, feature_cols))[:, 1],
                        UMBRAL)
st.dataframe(resumen, width='stretch', hide_index=True)

recientes = resumen.tail(MAX_BARRAS)
fig2, ax2 = plt.subplots(figsize=(10, 4.4))
colores = [COLOR_FRAUDE if f == "Sí" else COLOR_LEGITIMA for f in recientes['Fraude real']]
ax2.bar(range(len(recientes)), recientes['Probabilidad estimada (%)'] / 100, color=colores)
ax2.axhline(y=UMBRAL, color='#444444', linestyle='--', linewidth=1)
ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax2.set_xlabel("Transacción (orden cronológico)")
ax2.set_ylabel("Probabilidad estimada")
ax2.set_title(f"Probabilidad estimada por transacción, grupo card1 = {card1_actual}")
ax2.spines[['top', 'right']].set_visible(False)
ax2.legend(handles=[
    Patch(color=COLOR_FRAUDE, label="Fraude real"),
    Patch(color=COLOR_LEGITIMA, label="No fraude"),
    plt.Line2D([0], [0], color='#444444', linestyle='--', linewidth=1,
               label=f"Umbral de revisión ({UMBRAL:.1%})"),
], frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)   # below the plot, off the bars
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

if len(resumen) > MAX_BARRAS:
    st.caption(f"La gráfica muestra las {MAX_BARRAS} transacciones más recientes; la tabla las "
               f"incluye todas.")
st.caption("Rojo: la transacción fue fraude según el dataset. Azul: no lo fue. "
           "La tabla de arriba tiene los mismos datos en texto.")
