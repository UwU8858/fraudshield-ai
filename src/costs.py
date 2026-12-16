"""Business cost function used to pick the decision threshold.

Assumptions (industry estimates, not measured on this dataset):
- A false positive costs a fixed manual-review fee (USD 3.47, Signifyd estimate).
- A false negative costs transaction amount x 4.41 ("true cost of fraud",
  LexisNexis estimate, which adds chargeback fees, investigation and so on).
"""

import numpy as np

COSTO_FP = 3.47
MULTIPLICADOR_FN = 4.41


def calcular_costo_total(y_true, y_pred, montos, costo_fp=COSTO_FP,
                         multiplicador_fn=MULTIPLICADOR_FN):
    """Total business cost of a set of binary predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    montos = np.asarray(montos, dtype=float)

    fp = (y_true == 0) & (y_pred == 1)
    fn = (y_true == 1) & (y_pred == 0)

    costo_fp_total = float(fp.sum() * costo_fp)
    costo_fn_total = float((montos[fn] * multiplicador_fn).sum())

    return {
        'costo_total': costo_fp_total + costo_fn_total,
        'costo_falsos_positivos': costo_fp_total,
        'costo_falsos_negativos': costo_fn_total,
        'num_falsos_positivos': int(fp.sum()),
        'num_falsos_negativos': int(fn.sum()),
    }


def barrer_umbrales(y_true, proba, montos, umbrales):
    """Cost at each threshold. Returns a list of dicts (umbral + cost fields)."""
    filas = []
    for u in umbrales:
        r = calcular_costo_total(y_true, proba >= u, montos)
        r['umbral'] = float(u)
        filas.append(r)
    return filas


def mejor_umbral(filas):
    """Row with the lowest total cost."""
    return min(filas, key=lambda r: r['costo_total'])
