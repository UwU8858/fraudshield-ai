# Monitoreo — FraudShield AI

> **Nota de revisión (diciembre de 2026).** Este documento es la bitácora de la etapa tal como se escribió. La función de costo y la tabla de umbrales están actualizadas a las cifras vigentes; la primera versión elegía el umbral sobre test y se conserva solo como referencia histórica, señalada abajo.

## Objetivo

Diseñar una capa de monitoreo para un modelo en producción (este proyecto
no está en producción; solo el registro de predicciones está
implementado), cerrando una
tarea pendiente desde la Etapa 4/7: definir una función de costo de
negocio real (no solo métricas técnicas como PR-AUC o F1), y usarla para
determinar el umbral de decisión óptimo.

## Función de costo de negocio, con cifras publicadas por proveedores del sector

En vez de estimaciones arbitrarias se usaron dos cifras publicadas. No se
midieron en este dataset y vienen de sectores distintos, así que son
supuestos para mostrar el método, no hechos sobre estos datos:

- **Costo de Falso Positivo = $3.47 USD**: costo promedio de una revisión
  manual según Signifyd, un proveedor de prevención de fraude para comercio
  electrónico ([artículo de su blog, 2025](https://www.signifyd.com/blog/manual-fraud-review/);
  es un dato propio del proveedor, sin metodología publicada).
- **Costo de Falso Negativo = monto de la transacción × 4.41**: el
  multiplicador del estudio *True Cost of Fraud* de LexisNexis Risk
  Solutions para instituciones financieras de Norteamérica, con encuesta
  de 2023 ([comunicado de abril de 2024](https://risk.lexisnexis.com/about-us/press-room/press-release/20240424-tcof-financial-services-lending)).
  Incluye multas, comisiones y esfuerzo de investigación, no solo el monto
  perdido. Las ediciones posteriores reportan multiplicadores más altos.
- **Un fraude detectado cuesta 0**: no se cobra su revisión y se supone que
  revisar siempre detiene el fraude. Ambas cosas son optimistas;
  `calcular_costo_total` acepta `costo_revision_vp` para cobrar esa
  revisión y `results/metrics.json` reporta cuánto cambian los totales.

La versión vigente de la función está en `src/costs.py`. La versión de
esta etapa era:

```python
def calcular_costo_total(y_true, y_pred, montos, costo_fp=3.47, multiplicador_fn=4.41):
    """
    Costo de Falso Positivo: $3.47 USD (Signifyd, revisión manual)
    Costo de Falso Negativo: monto de la transacción x 4.41 (multiplicador
    'True Cost of Fraud' de LexisNexis)
    """
    falsos_positivos = (y_true == 0) & (y_pred == 1)
    falsos_negativos = (y_true == 1) & (y_pred == 0)
    costo_fp_total = falsos_positivos.sum() * costo_fp
    costo_fn_total = (montos[falsos_negativos] * multiplicador_fn).sum()
    return costo_fp_total + costo_fn_total
```

## Hallazgo: el umbral óptimo de negocio es mucho más bajo que el óptimo estadístico

Cifras vigentes (protocolo temporal de `src/evaluate.py`: el umbral se
elige en **validación** y el costo se reporta en test; todas están en
`results/metrics.json`):

| Regla de decisión | Costo total en test |
|---|---|
| Aprobar todo (sin modelo) | $2,689,810 |
| Umbral 0.5 (default) | $2,144,326 |
| Umbral 0.05 | $910,494 |
| Marcar todo para revisión | $395,733 |
| **Umbral 0.006 (elegido en validación)** | **$311,557** |

El umbral que minimiza el costo (0.006) es drásticamente más bajo que
cualquier umbral estadístico usado antes en el proyecto. No es un artefacto
del rango de búsqueda: marcar todo como sospechoso cuesta más ($395,733)
que el óptimo ($311,557).

**Corrección respecto a la primera versión de esta etapa.** El notebook
original buscó el umbral directamente sobre el conjunto de test (obtuvo
0.0058, con $313,817, y $2,033,121 para el umbral 0.5) y lo presentó como
«mínimo genuino». Elegir el umbral en test es ajustar sobre el conjunto de
evaluación: el costo reportado queda sesgado a favor del modelo. Esas
cifras ya no se usan. Al repetirlo bien (umbral elegido en validación) el
resultado fue casi el mismo, pero el procedimiento anterior no habría
podido mostrar un problema si lo hubiera.

**Límite del resultado.** Con estos supuestos de costo, el umbral 0.006
envía a revisión cerca del 63% de las transacciones, con una precisión de
alrededor del 5%. Ningún equipo real revisa eso: la cifra en dólares
ilustra el método, no una operación viable.

**Interpretación:** dado que un fraude no detectado puede costar cientos
de dólares (monto × 4.41) mientras una falsa alarma cuesta solo $3.47, el
modelo necesita operar de forma mucho más "alarmista" de lo que sugerían
las métricas puramente estadísticas (F1, PR-AUC) para minimizar el costo
real de negocio — confirmando cuantitativamente la asimetría de costos
identificada cualitativamente desde la Etapa 1.

## Logging de predicciones — implementado

A diferencia del resto de esta sección (diseñada pero no implementada por
alcance del proyecto), el logging básico de predicciones **sí se
implementó y verificó funcionando**, tanto en ejecución directa como
dentro del contenedor Docker (Etapa 13). Se usó el módulo estándar
`logging` de Python en `api.py`:

```python
import logging

logging.basicConfig(
    filename='logs/predicciones.log',
    level=logging.INFO,
    format='%(asctime)s | %(message)s'
)
```

Cada predicción exitosa registra `TransactionID`, probabilidad y
decisión, con timestamp automático. En la versión vigente el registro rota
al llegar a 5 MB y `TransactionID` debe ser un entero, para que no se
puedan inyectar líneas falsas en el log. Esto es el ingrediente mínimo real
para cualquier análisis futuro de drift, auditoría, o cálculo de costo
real acumulado en producción.

**Incidencia resuelta:** al reconstruir la imagen de Docker tras agregar
el logging, el contenedor arrancaba y se detenía inmediatamente
(`FileNotFoundError: '/app/logs/predicciones.log'`) — la carpeta `logs/`
no existía dentro de la imagen, ya que el `Dockerfile` solo copiaba
`api.py`, `src/` y `models/`. Se resolvió agregando `RUN mkdir -p logs` en
el `Dockerfile`, antes del `CMD` final, para crear la carpeta durante la
construcción de la imagen. Se verificó el log accediendo al contenedor en
ejecución con `docker exec fraudshield-container cat logs/predicciones.log`.

## Diseño de monitoreo (piezas no implementadas, documentadas para producción futura)

Las siguientes piezas se documentan como diseño, sin implementación de
código: requieren infraestructura que corre de forma continua en el
tiempo (servidor persistente, base de datos de logs, scheduler para jobs
periódicos), fuera del alcance razonable de este proyecto de portafolio.

1. **Detección de data drift:** comparar periódicamente las estadísticas
   de las transacciones entrantes en producción contra las de `train`
   original (por ejemplo, con pruebas estadísticas como Kolmogorov-Smirnov
   sobre las variables más importantes de SHAP), para detectar cambios en
   el comportamiento de los datos que puedan indicar necesidad de
   reentrenamiento.
2. **Monitoreo de costo de negocio real:** en producción, la métrica más
   relevante no es PR-AUC sino el costo total calculado con la función de
   esta etapa — un aumento sostenido en el costo por transacción podría
   indicar degradación del modelo o cambio en los patrones de fraude.
3. **Reentrenamiento periódico:** dado que el fraude evoluciona (motivo
   original de explorar detección de anomalías en la Etapa 9), se
   recomienda reentrenar el modelo con datos recientes de forma periódica
   (por ejemplo, mensual), y no depender de un modelo estático
   indefinidamente.

## Próximo paso

Etapa 15: despliegue.
