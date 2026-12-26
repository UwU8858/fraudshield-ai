# API (FastAPI) — FraudShield AI

> **Nota de revisión (diciembre de 2026).** Este documento es la bitácora de la etapa tal como se escribió. Las secciones de diseño y estructura están actualizadas a la API vigente (versión 2.0); el contrato cambió respecto a la primera versión (`prediccion: fraude/legitima` pasó a `decision: revisar/aprobar`).

## Objetivo

Exponer el modelo entrenado como un servicio HTTP programático, permitiendo
que otros sistemas (no solo humanos vía dashboard) consulten una predicción
de fraude, coherente con la arquitectura en cascada definida en la Etapa 1.

## Decisión de diseño: entrada con datos crudos y esquema validado

La API recibe los **datos crudos** de una transacción (los campos
originales del dataset, antes de Feature Engineering) en vez de requerir
que el consumidor mande el vector de 581 columnas procesadas — mucho más
realista para un sistema externo.

La primera versión aceptaba un diccionario libre sin validar. Eso tenía
tres problemas, corregidos en la versión vigente (`src/esquema.py`):

- **Un campo omitido se rellenaba con 0** y cambiaba la probabilidad sin
  avisar (en entrenamiento, un dato ausente es NaN, no 0). Ahora un campo
  que no se envía equivale exactamente a enviarlo como `null`, y la
  respuesta lista los `campos_omitidos`.
- **Tipos erróneos y valores imposibles** (monto negativo, texto en un
  campo numérico, infinito) daban un error 500 con texto interno o, peor,
  una predicción. Ahora dan 422 con la lista de campos inválidos.
- **Claves desconocidas** se procesaban una por una y una petición pequeña
  podía ocupar la CPU decenas de segundos. Ahora se descartan antes de
  cualquier trabajo; además hay un límite de tamaño del cuerpo (413) y de
  peticiones por minuto y cliente (429).

Solo cuatro campos son obligatorios, porque nunca son nulos en los datos de
entrenamiento: `TransactionDT`, `TransactionAmt`, `ProductCD` y `card1`.
`GET /esquema` devuelve la lista completa (433 campos).

## Estructura (`api.py`, raíz del proyecto)

- **Carga de artefactos al arrancar (`lifespan`):** el modelo, las
  estadísticas de Feature Engineering (`stats`), la lista de columnas
  finales y el umbral se cargan **una sola vez** al iniciar el servidor, no
  en cada solicitud. Un umbral inválido (`FRAUD_THRESHOLD` o
  `models/threshold.json` fuera de 0 a 1) impide el arranque con un mensaje
  claro.
- **Endpoint `POST /predecir`:** valida la transacción y llama a
  `transformar_para_modelo` de `src/feature_engineering.py`, que aplica el
  mismo pipeline usado en entrenamiento (Feature Engineering, One-Hot
  Encoding y alineación de columnas contra `feature_cols.pkl`). Una prueba
  (`tests/test_paridad.py`) comprueba que la API reproduce, fila por fila,
  las predicciones del pipeline por lotes.
- **Respuesta:** `probabilidad_fraude`, `decision` (`revisar` o `aprobar`),
  `umbral`, `campos_omitidos`, `campos_ignorados` y una `nota`. Se dice
  «revisar» y no «fraude» porque el umbral de costo es muy bajo (0.6%): una
  transacción con 3% de probabilidad se envía a revisión manual, lo que no
  es un veredicto de fraude.
- **Errores:** 422 (campos inválidos, con su nombre), 413 (cuerpo
  demasiado grande), 429 (demasiadas peticiones) y 500 genérico para lo
  inesperado; el detalle técnico va al log, no a la respuesta.
- **Registro:** una línea por predicción en `logs/predicciones.log`, con
  rotación. `TransactionID` debe ser un entero, de modo que no se pueden
  inyectar líneas falsas.
- **Documentación automática:** `/docs` (Swagger UI), con el aviso de que
  es una demo sin autenticación a la que no deben enviarse datos reales.

## Incidencia técnica de la primera versión: `pd.to_numeric(errors='ignore')`

Al recibir datos vía JSON, los valores nulos llegan como `None` de Python
(no como `NaN` de pandas), y pandas infiere esas columnas como tipo
`object` — LightGBM las rechaza. La primera versión lo resolvía
convirtiendo columna por columna con `errors='coerce'` (el parámetro
`errors='ignore'` se eliminó en pandas 3.0). La versión vigente ya no
necesita ese truco: el esquema dice qué campos son numéricos y cuáles son
texto, y la fila se construye directamente con el tipo correcto.

## Verificación de extremo a extremo

En la primera versión se probó con una fila real del dataset. Hoy el
repositorio incluye un ejemplo **sintético** (`ejemplo_transaccion.json`,
generado por `generar_ejemplo.py` con valores inventados), porque las
reglas del concurso no permiten redistribuir los datos. Con el modelo
incluido, la API responde `probabilidad_fraude: 0.0298` y
`decision: "revisar"` para ese ejemplo.

## Próximo paso

Etapa 13: Dockerizar — empaquetar la API (y opcionalmente el dashboard) en
un contenedor para despliegue consistente en cualquier entorno.
