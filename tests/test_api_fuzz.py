"""Fast versions of the bulk simulations run against the API by hand.

Random corruptions of the synthetic example: whatever is sent, the API answers
200 or 422 (never a 500), and dropping a nullable key is the same as sending null.
"""
import copy
import random

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from esquema import CATEGORICAS, NUMERICAS, OBLIGATORIOS

BASURA = [
    "abc", "", "nan", "ayer", "1e400", "0,006", "ñandú", "x" * 300, "1\n2", True, False, None,
    [], [1, 2], ["a"], {}, {"a": 1}, -1, 0, 1, -1e9, 1e308, 10 ** 30, 10 ** 400, 2 ** 63, 0.5, -0.0,
]


def test_random_corruptions_never_return_500(client, ejemplo_base):
    rng = random.Random(20261226)
    claves = list(ejemplo_base["datos"])
    conteo = {}
    for _ in range(250):
        payload = copy.deepcopy(ejemplo_base)
        for clave in rng.sample(claves, rng.randint(1, 6)):
            payload["datos"][clave] = rng.choice(BASURA)
        r = client.post("/predecir", json=payload)
        conteo[r.status_code] = conteo.get(r.status_code, 0) + 1
        assert r.status_code in (200, 422), (r.status_code, r.text[:300])
        if r.status_code == 422:
            assert r.json()["detail"]["errores"], r.text[:300]
    assert set(conteo) == {200, 422}     # the generator exercises both outcomes


OPCIONALES = [c for c in NUMERICAS + CATEGORICAS if c not in OBLIGATORIOS]


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(campos=st.lists(st.sampled_from(OPCIONALES), min_size=1, max_size=40, unique=True))
def test_omitting_fields_is_the_same_as_sending_null(client, ejemplo_base, campos):
    nulo = copy.deepcopy(ejemplo_base)
    omitido = copy.deepcopy(ejemplo_base)
    for campo in campos:
        nulo["datos"][campo] = None
        del omitido["datos"][campo]
    a = client.post("/predecir", json=nulo)
    b = client.post("/predecir", json=omitido)
    assert a.status_code == b.status_code == 200
    assert a.json()["probabilidad_fraude"] == b.json()["probabilidad_fraude"]
    assert set(campos) <= set(b.json()["campos_omitidos"])


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(datos=st.dictionaries(
    st.sampled_from(["TransactionDT", "TransactionAmt", "ProductCD", "card1", "card4", "V1", "C1",
                     "TransactionID", "M1", "extra"]),
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False, allow_infinity=False),
              st.text(max_size=20), st.lists(st.integers(), max_size=2)),
    max_size=10))
def test_arbitrary_small_payloads_are_200_or_422(client, datos):
    r = client.post("/predecir", json={"datos": datos})
    assert r.status_code in (200, 422), (r.status_code, r.text[:300])
