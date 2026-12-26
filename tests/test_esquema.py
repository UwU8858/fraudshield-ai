import joblib
import pytest

from esquema import CAMPOS, CATEGORICAS, NUMERICAS, OBLIGATORIOS, TransaccionInvalida, validar_transaccion
from feature_engineering import COLS_ONE_HOT, COLS_REEMPLAZADAS, es_columna_dummy

DERIVADAS = {'hour_of_day', 'amt_relative_to_card'} | {f'v_grp{i}_is_missing' for i in range(1, 16)}


def test_schema_matches_the_example(ejemplo_base):
    assert set(CAMPOS) == set(ejemplo_base["datos"])
    assert len(CAMPOS) == len(set(CAMPOS)) == 433


def test_schema_covers_every_feature_of_the_shipped_model():
    """Each model feature is a raw numeric field, a derived feature or a one-hot column."""
    feature_cols = joblib.load("models/feature_cols.pkl")
    for col in feature_cols:
        assert col in NUMERICAS or col in DERIVADAS or es_columna_dummy(col), col
    assert set(NUMERICAS) <= set(feature_cols)
    fuentes = {c.removesuffix('_grouped') for c in COLS_ONE_HOT}
    assert fuentes == set(CATEGORICAS)
    assert set(COLS_REEMPLAZADAS) <= set(CATEGORICAS)


def test_valid_row_reports_omitted_and_ignored():
    datos = {"TransactionDT": 0, "TransactionAmt": 1, "ProductCD": " W ", "card1": 1,
             "card4": "NaN", "otra": 1, "TransactionID": 7}
    fila, tid, omitidos, ignorados = validar_transaccion(datos)
    assert fila["ProductCD"] == "W" and fila["card4"] is None and fila["TransactionAmt"] == 1.0
    assert tid == 7 and ignorados == 1
    assert "card2" in omitidos and "card4" not in omitidos and "TransactionID" not in omitidos


def test_all_problems_are_reported_together():
    with pytest.raises(TransaccionInvalida) as e:
        validar_transaccion({"TransactionAmt": "abc", "card4": 3, "TransactionID": "x"})
    campos = [x["campo"] for x in e.value.errores]
    assert set(campos) == {"TransactionAmt", "card4", "TransactionID", "TransactionDT", "ProductCD", "card1"}
    assert len(campos) == len(set(campos))
    assert set(OBLIGATORIOS) - {"TransactionAmt"} <= set(campos)
