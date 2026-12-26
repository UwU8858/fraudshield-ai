# FraudShield AI

*English version: [README.md](README.md)*

> Las cifras actualizadas, el inicio rápido (`make ...`) y las notas de método están en el [README en inglés](README.md). Este archivo conserva la descripción original en español.

Sistema de detección de fraude financiero con Machine Learning — proyecto de portafolio que cubre el ciclo completo de un producto de ciencia de datos: desde la definición del problema de negocio hasta una API y un dashboard listos para ejecutarse (proyecto de portafolio, no un sistema en producción), con explicabilidad (SHAP), un registro básico de predicciones y una interfaz interactiva. El monitoreo de deriva solo está diseñado ([docs/14](docs/14_monitoring.md)), no implementado.

## Tabla de contenido

- [Resumen del proyecto](#resumen-del-proyecto)
- [Arquitectura](#arquitectura)
- [Dataset](#dataset)
- [Resultados principales](#resultados-principales)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Cómo correr el proyecto](#cómo-correr-el-proyecto)
- [Documentación por etapa](#documentación-por-etapa)

## Resumen del proyecto

FraudShield AI busca minimizar la **pérdida neta del negocio** — la suma del costo por fraude no detectado más el costo por fricción de falsos positivos — en lugar de simplemente maximizar la detección de fraude a cualquier costo. El proyecto está pensado conceptualmente como un sistema de **detección en cascada** de dos etapas (filtro rápido en tiempo real + análisis profundo asíncrono), un diseño habitual en la literatura sobre prevención de fraude; no se afirma que ningún proveedor concreto funcione así. Esta implementación se enfoca en la **Etapa 2** de esa arquitectura: el modelo de análisis profundo con feature engineering avanzado y explicabilidad.

## Arquitectura

```
Datos crudos (Kaggle IEEE-CIS)
        │
        ▼
  Feature Engineering (src/feature_engineering.py)
        │
        ▼
  Modelo LightGBM (models/modelo_final.pkl)
        │
        ├──► API REST (api.py, FastAPI)
        └──► Dashboard interactivo (app.py, Streamlit)

Experimento aparte, que no usan ni la API ni el dashboard:
  src/anomaly_detection.py (Isolation Forest, señal débil; ver docs/09)
```

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle, datos de Vesta Corporation, anonimizados): ~590,000 transacciones (solo ~24% con datos de identidad), ~434 columnas originales, con un desbalance de clases de 96.5% legítimas / 3.5% fraude.

Se eligió sobre el dataset clásico de tarjetas de crédito (ULB) porque este último viene con features ya transformadas por PCA (anónimas), lo que elimina la posibilidad de hacer feature engineering real — una de las habilidades centrales que este proyecto busca demostrar.

## Resultados principales

- **Modelo final:** LightGBM (configuración por defecto). Se comparó contra XGBoost, CatBoost y una regresión logística baseline. LightGBM se eligió por su balance entre calidad (PR-AUC ≈ 0.48 en test con el protocolo temporal 64/16/20) y velocidad de entrenamiento. Esa comparación se hizo sobre el mismo último 20% que hoy se reporta como test.
- **Feature Engineering:** 15 features de nulidad por bloque en las columnas anónimas `V*` (detectadas automáticamente por correlación de nulidad), imputación con mediana, agrupación de variables categóricas de alta cardinalidad, y una feature derivada: el monto relativo a la mediana de su grupo `card1` (un atributo anonimizado que comparten muchas tarjetas; no es un número de tarjeta).
- **Optimización de hiperparámetros:** se probó en dos rondas; las mejoras vistas en validación no se sostuvieron en test y se conservó la configuración por defecto. Esa decisión se tomó mirando el test, así que las métricas de test no son una estimación intocada (ver las notas de método del README en inglés).
- **Explicabilidad (SHAP):** confirma que las variables más importantes coinciden con los hallazgos del análisis exploratorio (tipo de tarjeta, tipo de producto), y revela que columnas nunca analizadas individualmente en el EDA (bloques `V`, `C`, `D`) también son relevantes para el modelo.
- **Función de costo de negocio:** usa cifras publicadas por proveedores del sector, no medidas en estos datos (revisión manual ≈ $3.47 USD según Signifyd; costo total del fraude ≈ 4.41 veces el monto según el estudio de LexisNexis de 2023 para instituciones financieras de Norteamérica; enlaces en el README en inglés), y supone que un fraude detectado no cuesta nada. Con ella se encontró que el umbral que minimiza el costo (0.006, ahora elegido en validación y no en test) es mucho más bajo que 0.5. Con esos supuestos de costo conviene revisar ~63% de las transacciones, así que la cifra en dólares no es un resultado operativo realista.

## Estructura del repositorio

```
├── docs/               # Documentación detallada de cada una de las 15 etapas del proyecto
├── models/             # Modelo entrenado y artefactos de Feature Engineering (.pkl)
├── notebooks/          # Notebooks de exploración, EDA y bitácora del proyecto
├── src/
│   ├── feature_engineering.py   # Funciones fit/transform (las usan el entrenamiento y la API)
│   ├── esquema.py               # Esquema de entrada y validación de la API
│   ├── train.py                 # Pipeline de entrenamiento del modelo principal
│   ├── evaluate.py              # Protocolo de evaluación temporal (train/validación/test)
│   ├── costs.py                 # Función de costo y barrido de umbrales
│   ├── tablero.py               # Funciones de apoyo del dashboard
│   └── anomaly_detection.py     # Experimento aparte (Isolation Forest)
├── tests/              # Pruebas con datos sintéticos (no necesitan los datos de Kaggle)
├── results/            # Métricas y figuras que genera `make evaluate`
├── api.py              # API REST (FastAPI)
├── app.py              # Dashboard interactivo (Streamlit)
├── Dockerfile          # Contenedor de la API
└── requirements*.txt   # Dependencias fijadas (API, entrenamiento, dashboard, pruebas)
```

## Cómo correr el proyecto

### 1. Clonar el repositorio y preparar el entorno

```bash
git clone https://github.com/UwU8858/fraudshield-ai.git
cd fraudshield-ai
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt -r requirements-dashboard.txt
```

### 2. Descargar el dataset

Este repositorio no incluye los datos (las reglas del concurso no permiten redistribuirlos). Acepta las reglas y descarga el dataset [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) de Kaggle y coloca los archivos CSV en `data/raw/`.

### 3. Entrenar el modelo

```bash
make train      # o: python src/train.py
```

Esto genera `models/modelo_final.pkl` y los datasets procesados en `data/processed/`.

Opcional: `make anomalies` regenera `models/modelo_anomalias.pkl` (Isolation Forest, 93 MB; no está en git). Es un experimento aparte: la API y el dashboard no lo usan.

### 4. Correr la API

```bash
make api        # o: uvicorn api:app --reload
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d @ejemplo_transaccion.json
```

Documentación interactiva en `http://localhost:8000/docs`; `GET /esquema` lista los campos. Solo cuatro son obligatorios (`TransactionDT`, `TransactionAmt`, `ProductCD`, `card1`) y un campo que no se envía equivale a `null`. La respuesta trae la probabilidad y la decisión: `revisar` (enviar a revisión manual, no un veredicto de fraude) o `aprobar`. Es una demo sin autenticación: no envíes datos reales ni personales; `ejemplo_transaccion.json` es sintético.

### 5. Correr el dashboard

```bash
make dashboard  # o: streamlit run app.py
```

Necesita `data/processed/` (lo genera `make train`).

### Pruebas

```bash
make test       # datos sintéticos; no necesita los datos de Kaggle
```

### 6. Correr con Docker (alternativa a los pasos 4-5 para la API)

```bash
docker build -t fraudshield-api .
docker run -d -p 8000:8000 --name fraudshield-container fraudshield-api
```

## Documentación por etapa

El proyecto se desarrolló en 15 etapas, cada una documentada en detalle en `docs/`:

1. [Definición del problema de negocio](docs/01_problem_definition.md)
2. [Comprensión del dataset](docs/02_dataset_overview.md)
3. [Análisis exploratorio de datos](docs/03_eda.md)
4. [Modelo base (baseline)](docs/04_baseline_model.md)
5. [Feature Engineering](docs/05_feature_engineering.md)
6. [Comparación de modelos](docs/06_model_comparison.md)
7. [Optimización de hiperparámetros](docs/07_hyperparameter_tuning.md)
8. [Explicabilidad (SHAP)](docs/08_explainability.md)
9. [Detección de anomalías](docs/09_anomaly_detection.md)
10. [Pipeline reproducible](docs/10_pipeline.md)
11. [Dashboard](docs/11_dashboard.md)
12. [API](docs/12_api.md)
13. [Dockerización](docs/13_docker.md)
14. [Monitoreo](docs/14_monitoring.md)
15. [Despliegue](docs/15_deployment.md)

Estos documentos son la bitácora de cada etapa tal como se escribió. Donde una cifra o una afirmación quedó desactualizada, una nota al inicio lo dice; la referencia vigente es el README en inglés y `results/metrics.json`. La ficha del modelo está en [docs/model_card.md](docs/model_card.md).
