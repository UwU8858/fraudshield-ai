"""Business cost function used to pick the decision threshold.

Assumptions (industry estimates quoted from vendor material, not measured on this dataset):
- A false positive costs a fixed manual-review fee (USD 3.47, a Signifyd figure).
- A false negative costs transaction amount x 4.41 ("true cost of fraud" multiplier
  from a LexisNexis study, which adds chargeback fees, investigation and so on).
- A true positive costs nothing: the review of a flagged fraud is not charged and is
  assumed to always stop it. Both are optimistic. `costo_revision_vp` charges that
  review; the published numbers use 0 (see the README for the size of the effect).
"""

import numpy as np

COSTO_FP = 3.47
MULTIPLICADOR_FN = 4.41


def calcular_costo_total(y_true, y_pred, montos, costo_fp=COSTO_FP,
                         multiplicador_fn=MULTIPLICADOR_FN, costo_revision_vp=0.0):
    """Total business cost of a set of binary predictions.

    `costo_revision_vp`: review fee charged for each detected fraud (true positive).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    montos = np.asarray(montos, dtype=float)

    fp = (y_true == 0) & (y_pred == 1)
    fn = (y_true == 1) & (y_pred == 0)
    vp = (y_true == 1) & (y_pred == 1)

    costo_fp_total = float(fp.sum() * costo_fp)
    costo_fn_total = float((montos[fn] * multiplicador_fn).sum())
    costo_vp_total = float(vp.sum() * costo_revision_vp)

    resultado = {
        'costo_total': costo_fp_total + costo_fn_total + costo_vp_total,
        'costo_falsos_positivos': costo_fp_total,
        'costo_falsos_negativos': costo_fn_total,
        'num_falsos_positivos': int(fp.sum()),
        'num_falsos_negativos': int(fn.sum()),
    }
    if costo_revision_vp:
        resultado['costo_revision_fraudes_detectados'] = costo_vp_total
    return resultado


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
