import numpy as np
import pytest

from costs import barrer_umbrales, calcular_costo_total, mejor_umbral


def test_cost_known_values():
    y_true = [0, 0, 1, 1]
    y_pred = [1, 0, 0, 1]          # 1 FP, 1 FN
    montos = [10, 20, 100, 50]
    r = calcular_costo_total(y_true, y_pred, montos)
    assert r['num_falsos_positivos'] == 1
    assert r['num_falsos_negativos'] == 1
    assert r['costo_falsos_positivos'] == pytest.approx(3.47)
    assert r['costo_falsos_negativos'] == pytest.approx(100 * 4.41)
    assert r['costo_total'] == pytest.approx(3.47 + 441.0)


def test_perfect_predictions_cost_zero():
    y = [0, 1, 0, 1]
    assert calcular_costo_total(y, y, [1, 2, 3, 4])['costo_total'] == 0


def test_best_threshold_is_minimum():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    m = np.array([10, 10, 10, 500, 500])
    filas = barrer_umbrales(y, p, m, [0.05, 0.5, 0.8, 0.95])
    assert mejor_umbral(filas)['umbral'] == 0.5


def test_detected_fraud_is_free_unless_its_review_is_charged():
    """Published assumption: reviewing a detected fraud costs nothing and always stops it."""
    assert calcular_costo_total([1], [1], [100])['costo_total'] == 0
    r = calcular_costo_total([1, 1, 0], [1, 0, 1], [100, 10, 5], costo_revision_vp=3.47)
    assert r['costo_revision_fraudes_detectados'] == pytest.approx(3.47)
    assert r['costo_total'] == pytest.approx(3.47 + 3.47 + 10 * 4.41)


def test_flag_everything_and_approve_everything():
    y = np.array([0, 0, 1])
    m = np.array([10.0, 20.0, 100.0])
    assert calcular_costo_total(y, np.ones(3), m)['costo_total'] == pytest.approx(2 * 3.47)
    assert calcular_costo_total(y, np.zeros(3), m)['costo_total'] == pytest.approx(441.0)
