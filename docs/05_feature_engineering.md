# Feature Engineering — FraudShield AI

> **Nota de revisión (diciembre de 2026).** Este documento es la bitácora de la etapa tal como se escribió. Dos correcciones posteriores están marcadas en el texto: `card1` no identifica una tarjeta (es un atributo anonimizado que comparten muchas) y el número de columnas cambió después de esta etapa. Además, los 15 bloques de columnas `V` se definieron con los patrones de nulidad de las 590,540 filas, incluido el periodo de test (sin usar la etiqueta).

## Objetivo

Transformar el dataset crudo (post-EDA) en un conjunto de variables listo
para modelar, resolviendo formalmente la nulidad, la codificación de
categóricas y agregando al menos una variable derivada con hipótesis de
negocio explícita.

## Principio transversal: evitar data leakage

Toda estadística usada para transformar los datos (medianas, categorías
frecuentes, medianas por grupo) se calculó **únicamente con `train`**, y se
aplicó igual a `test` sin recalcular nada — simulando las condiciones
reales de producción, donde el modelo nunca tiene acceso a datos futuros al
momento de definir sus reglas de transformación.

## 1. Nulidad de columnas V — features `is_missing` por bloque

A partir de los 15 bloques funcionales identificados en la Etapa 3
(columnas que faltan siempre en las mismas filas, correlación de nulidad =
1.0), se crearon **15 columnas binarias** (`v_grp1_is_missing` ...
`v_grp15_is_missing`), una por bloque — no una por columna individual.

**Justificación:** la nulidad es una propiedad compartida por todo el
bloque (correlación de nulidad = 1.0), mientras que el poder predictivo del
valor numérico varía columna por columna dentro del mismo bloque (ej. en
el bloque V217-V278, la correlación con `isFraud` va de 0.38 a ~0). Son dos
propiedades distintas: se separan en dos decisiones distintas.

## 2. Imputación de columnas V — mediana calculada solo en train

Las 339 columnas V numéricas se imputaron con la **mediana** (no la media,
por ser más robusta a outliers) calculada exclusivamente sobre `train`, y
aplicada igual a `test`. Verificado: 0 nulos restantes en ambos conjuntos.

## 3. Cardinalidad media — agrupación de dominios de email

`P_emaildomain` y `R_emaildomain` (~60 valores únicos cada una) se
agruparon en categorías manejables mediante análisis de cobertura marginal:

- **P_emaildomain**: top 5 dominios (gmail, yahoo, hotmail, anonymous, aol)
  cubren 88.6% de los casos con dominio conocido. Se eligió 5 en vez de 6+
  porque el análisis de cobertura marginal mostró un "codo" claro (+5.7 pts
  al pasar de 4→5 categorías, solo +1.6 pts al pasar de 5→6).
- **R_emaildomain**: mismo proceso, análisis de cobertura marginal
  calculado de forma independiente (no se reutilizó la lista de
  P_emaildomain). Nulidad de ~76% (vs ~15.6% en P_emaildomain) — hipótesis:
  R_emaildomain (destinatario) probablemente solo se llena en envíos a
  terceros, a diferencia de P_emaildomain (comprador), casi siempre
  presente.

En ambos casos, los nulos se etiquetaron como categoría propia
(`sin_dato` en el código actual; en esta etapa se llamaba `sin_dominio`),
separada de `otros` (dominios poco frecuentes pero
existentes) — para no perder la posible señal MNAR de ausencia de email.

## 4. One-Hot Encoding

Se aplicó a las 14 columnas categóricas del dataset (`ProductCD`, `card4`,
`card6`, `P_emaildomain_grouped`, `R_emaildomain_grouped`, `M1`-`M9`) con
`dummy_na=True`, para preservar la distinción entre "nulo" (no sabemos el
valor) y "valor negativo explícito" (ej. M1 = 'F'), que de otra forma
quedarían representados igual (todo ceros).

Se verificó alineación de columnas entre train y test con
`reindex(columns=train.columns, fill_value=0)`. Resultado de esta etapa: 483
columnas en ambos conjuntos. El modelo final usa 581 variables, porque en la
Etapa 6 se codificaron además las columnas categóricas de identidad.

## 5. Feature derivada: monto relativo a su grupo `card1`

```
amt_relative_to_card = TransactionAmt / mediana de TransactionAmt en train para ese valor de card1
```

La mediana se calculó agrupando por `card1` **solo con datos de train**.
`card1` es un atributo anonimizado de la tarjeta, no un número de tarjeta:
muchas tarjetas distintas comparten el mismo valor (en test, un solo valor
reúne más de 3,000 transacciones y cientos de valores mezclan redes o tipos
de tarjeta). Por eso la variable mide si el monto es típico para ese
**grupo** de tarjetas, no para una tarjeta concreta: 1.0 es un monto típico
del grupo y valores muy distintos de 1.0 son montos atípicos dentro de él.
El nombre `amt_relative_to_card` se conserva por compatibilidad con el
modelo entrenado.

**Manejo de grupos nuevos en test:** debido al split temporal, 1,293
transacciones de test tienen un valor de `card1` que no aparece en
train. Se imputaron con el valor neutral **1.0** ("monto típico"), en lugar
de dejar `NaN` o usar la media general, por no tener evidencia para asumir
un sesgo hacia arriba o abajo en esos casos.

## Próximo paso

Etapa 6: comparación empírica de XGBoost, LightGBM y CatBoost usando este
dataset ya transformado, seleccionando el modelo final con base en
evidencia (no en preferencia de portafolio).
