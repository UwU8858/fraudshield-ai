# Dashboard (Streamlit) — FraudShield AI

> **Nota de revisión (diciembre de 2026).** Este documento es la bitácora de la etapa tal como se escribió. La descripción de abajo está actualizada al dashboard vigente. Cambios respecto a la primera versión: `card1` ya no se presenta como número de tarjeta, la explicación SHAP tiene también una tabla en texto, la decisión se muestra como «revisar» o «aprobar» junto al umbral, y hay pruebas automáticas (`tests/test_dashboard.py`).

## Objetivo

Construir una interfaz visual e interactiva para que un usuario (analista
de fraude, o para fines de demo) pueda evaluar transacciones individuales
del modelo entrenado, con su explicación SHAP, y ver las demás transacciones
que comparten su valor de `card1` (un atributo anonimizado; no es el
historial de una tarjeta).

## Por qué Streamlit

Se eligió Streamlit sobre construir un frontend completo desde cero por
ser la herramienta estándar de la industria para prototipos rápidos de
dashboards de ML — permite iterar sobre la funcionalidad sin invertir en
ingeniería de frontend, reutilizando directamente los artefactos ya
guardados en la Etapa 10 (`modelo_final.pkl`, `feature_cols.pkl`,
`test_encoded_final.parquet`).

## Estructura del dashboard (`app.py`, raíz del proyecto)

### Sección 1: análisis individual de una transacción

- Selector de `TransactionID` en la barra lateral.
- Probabilidad estimada por el modelo, el umbral vigente y la decisión
  («enviar a revisión manual» o «aprobar»), junto a la etiqueta real
  (`isFraud`) para contexto durante la demo. «Revisar» no es un veredicto
  de fraude: con el umbral de costo (0.6%) se envía a revisión cerca del
  64% de las transacciones.
- **Detalles de la transacción:** monto, código de producto, red y tipo de
  tarjeta, y el grupo anónimo `card1` — reconstruidos a partir de las
  columnas dummy de One-Hot Encoding con `categoria_activa`
  (`src/tablero.py`), que muestra «Desconocido» cuando el dato falta.
- **Explicación SHAP** de la predicción: el waterfall plot y, debajo, una
  tabla con las 10 variables que más pesaron (qué es cada una, su valor,
  su contribución y si sube o baja el riesgo), para que la explicación
  pueda leerse sin la imagen. Un texto corto explica cómo leer la gráfica.
- Un bloque desplegable «Cómo leer esta página» explica la probabilidad,
  el umbral y los nombres anonimizados.

### Sección 2: otras transacciones del mismo grupo `card1`

Muestra todas las transacciones de test con el mismo valor de `card1` que
la transacción seleccionada. `card1` es un atributo anonimizado que
comparten muchas tarjetas distintas, así que **no es el historial de una
tarjeta** (la primera versión del dashboard lo presentaba así, y era
incorrecto). Incluye una tabla (TransactionID, monto, probabilidad en
porcentaje, decisión, etiqueta real) y un gráfico de barras en orden
cronológico donde el color indica la etiqueta real (rojo = fraude, azul =
no fraude) y la altura la probabilidad estimada, con la línea del umbral.
Si el grupo es muy grande, la gráfica muestra las 300 transacciones más
recientes y la tabla las incluye todas.

## Decisiones de diseño e iteración

- Se descartó una versión con búsqueda manual de tarjeta vía
  `session_state`, tras encontrar un comportamiento no obvio de Streamlit
  (un widget con `key` prioriza el valor guardado en `session_state` sobre
  el parámetro `value=` en ejecuciones posteriores, impidiendo la
  actualización automática esperada). Se simplificó a que el grupo `card1`
  se calcule siempre a partir de la transacción activa — más
  simple, sin necesidad de sincronización manual de estado, y con mejor
  experiencia de usuario (un flujo, sin pasos adicionales).
- La limpieza de nombres de columna usa la misma función que el
  entrenamiento y la API (`limpiar_nombre_columna`), y el umbral se carga
  con la misma regla que la API (`src/umbral.py`), para que ambos decidan
  igual.
- `@st.cache_resource` evita recargar el modelo y los datos en cada
  interacción del usuario, cargándolos una sola vez por sesión.

## Próximo paso

Etapa 12: crear la API (FastAPI), para exponer el modelo como un servicio
programático, más allá de la interfaz visual de este dashboard.
