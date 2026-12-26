"""API contract: what is accepted, what is rejected and what never happens (a 500 with internals)."""
import json
import logging

import pytest

import api
from esquema import CATEGORICAS, NUMERICAS, OBLIGATORIOS


def _proba(client, payload):
    r = client.post("/predecir", json=payload)
    assert r.status_code == 200, r.text
    return r.json()["probabilidad_fraude"]


def test_root_does_not_announce_unused_layers(client):
    body = client.get("/").json()
    assert "detector_anomalias" not in body      # the Isolation Forest is not part of the service


def test_predict_example(client, ejemplo):
    r = client.post("/predecir", json=ejemplo)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probabilidad_fraude"] <= 1.0
    assert body["decision"] in {"revisar", "aprobar"}
    assert body["umbral"] == api.umbral
    assert "prediccion" not in body               # no "fraude" verdict for a 3% score
    assert "revisión" in body["nota"]


def test_threshold_decides_label(client, ejemplo, monkeypatch):
    monkeypatch.setattr(api, "umbral", 0.0)
    assert client.post("/predecir", json=ejemplo).json()["decision"] == "revisar"
    monkeypatch.setattr(api, "umbral", 1.0)
    assert client.post("/predecir", json=ejemplo).json()["decision"] == "aprobar"


# --- omitted field == null field (it used to be filled with 0) -----------------------------

@pytest.mark.parametrize("campo", ["dist1", "D1", "card2", "C1", "V258", "id_02", "addr1"])
def test_omitted_numeric_equals_null(client, ejemplo, campo):
    nulo = json.loads(json.dumps(ejemplo))
    nulo["datos"][campo] = None
    omitido = json.loads(json.dumps(ejemplo))
    del omitido["datos"][campo]
    assert _proba(client, omitido) == _proba(client, nulo)
    assert campo in client.post("/predecir", json=omitido).json()["campos_omitidos"]


def test_omitting_all_c_columns_equals_sending_them_null(client, ejemplo):
    cs = [f"C{i}" for i in range(1, 15)]
    nulo = json.loads(json.dumps(ejemplo))
    omitido = json.loads(json.dumps(ejemplo))
    for c in cs:
        nulo["datos"][c] = None
        del omitido["datos"][c]
    r = client.post("/predecir", json=omitido)
    assert r.status_code == 200
    assert r.json()["probabilidad_fraude"] == _proba(client, nulo)
    assert set(cs) <= set(r.json()["campos_omitidos"])


def test_payload_without_null_keys_works(client, ejemplo):
    """A normal JSON client drops null keys; that used to be a 400 on every real row."""
    sin_nulos = {"datos": {k: v for k, v in ejemplo["datos"].items() if v is not None}}
    assert _proba(client, sin_nulos) == _proba(client, ejemplo)


def test_minimal_payload_only_needs_the_required_fields(client):
    datos = {"TransactionDT": 3600 * 14, "TransactionAmt": 59.5, "ProductCD": "W", "card1": 12345}
    r = client.post("/predecir", json={"datos": datos})
    assert r.status_code == 200, r.text
    assert len(r.json()["campos_omitidos"]) == len(NUMERICAS) + len(CATEGORICAS) - 3


def test_missing_required_fields_are_all_listed(client):
    r = client.post("/predecir", json={"datos": {"TransactionID": 1}})
    assert r.status_code == 422
    campos = {e["campo"] for e in r.json()["detail"]["errores"]}
    assert campos == set(OBLIGATORIOS)


def test_bad_body_is_422(client):
    assert client.post("/predecir", json={}).status_code == 422


# --- bad types and impossible values: 422 naming the field, never a 500 -------------------

@pytest.mark.parametrize("campo,valor", [
    ("TransactionAmt", "abc"), ("TransactionAmt", True), ("TransactionAmt", None),
    ("TransactionAmt", -100), ("TransactionAmt", 0), ("TransactionAmt", -1e9),
    ("TransactionAmt", [1, 2]), ("TransactionAmt", "1e400"), ("TransactionAmt", 10 ** 400),
    ("TransactionDT", "ayer"), ("TransactionDT", -1), ("TransactionDT", None),
    ("card1", "abc"), ("card1", None), ("C1", "abc"), ("C1", [1, 2]), ("V1", {"a": 1}),
    ("card4", ["a"]), ("card4", 7), ("M1", True), ("ProductCD", None), ("ProductCD", ""),
    ("DeviceInfo", "x" * 500), ("TransactionID", "1\n2030-01-01 | TransactionID=999"),
    ("TransactionID", 1.5), ("TransactionID", -3), ("TransactionID", True),
])
def test_invalid_values_are_422_with_the_field_name(client, ejemplo, campo, valor):
    ejemplo["datos"][campo] = valor
    r = client.post("/predecir", json=ejemplo)
    assert r.status_code == 422, r.text
    assert campo in {e["campo"] for e in r.json()["detail"]["errores"]}


@pytest.mark.parametrize("texto", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_json_numbers_are_rejected(client, ejemplo, texto):
    cuerpo = json.dumps(ejemplo).replace('"TransactionAmt": 59.5', f'"TransactionAmt": {texto}')
    assert texto in cuerpo
    r = client.post("/predecir", content=cuerpo, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text


def test_lone_surrogate_in_text_is_422(client, ejemplo):
    cuerpo = json.dumps(ejemplo).replace('"card4": "visa"', '"card4": "\\ud83d"')
    assert "\\ud83d" in cuerpo
    r = client.post("/predecir", content=cuerpo, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("campo", ["M1", "card4", "id_12", "DeviceType", "R_emaildomain"])
@pytest.mark.parametrize("texto", ["nan", "NaN", "", "  "])
def test_nan_text_in_a_category_means_null(client, ejemplo, campo, texto):
    nulo = json.loads(json.dumps(ejemplo))
    nulo["datos"][campo] = None
    ejemplo["datos"][campo] = texto
    assert _proba(client, ejemplo) == _proba(client, nulo)


def test_unknown_category_is_scored_not_crashed(client, ejemplo):
    ejemplo["datos"]["card4"] = "tarjeta-inexistente"
    assert client.post("/predecir", json=ejemplo).status_code == 200


def test_internal_errors_do_not_leak_details(client, ejemplo, monkeypatch):
    class Roto:
        def predict_proba(self, X):
            raise RuntimeError("pandas dtypes must be int, float or bool: secreto-interno")
    monkeypatch.setattr(api, "modelo", Roto())
    r = client.post("/predecir", json=ejemplo)
    assert r.status_code == 500
    assert "secreto-interno" not in r.text and "pandas" not in r.text


# --- log --------------------------------------------------------------------------------

def test_log_line_cannot_be_forged(client, ejemplo, caplog):
    falso = "1 | probabilidad=0.0\n2030-01-01 00:00:00,000 | TransactionID=999 | decision=aprobar"
    ejemplo["datos"]["TransactionID"] = falso
    with caplog.at_level(logging.INFO, logger="fraudshield"):
        assert client.post("/predecir", json=ejemplo).status_code == 422
    assert not [r for r in caplog.records if "999" in r.getMessage()]


def test_log_records_one_line_per_prediction(client, ejemplo, caplog):
    with caplog.at_level(logging.INFO, logger="fraudshield"):
        client.post("/predecir", json=ejemplo)
    mensajes = [r.getMessage() for r in caplog.records if "TransactionID=" in r.getMessage()]
    assert len(mensajes) == 1 and "\n" not in mensajes[0]
    assert "TransactionID=3100001" in mensajes[0] and "decision=" in mensajes[0]


# --- abuse: extra keys, huge bodies, request floods -----------------------------------------

def test_unknown_keys_are_ignored_and_counted(client, ejemplo):
    base = _proba(client, ejemplo)
    ejemplo["datos"].update({f"k{i}": 1 for i in range(300)})
    r = client.post("/predecir", json=ejemplo)
    assert r.status_code == 200
    assert r.json()["probabilidad_fraude"] == base
    assert r.json()["campos_ignorados"] == 300


def test_too_many_keys_is_422(client, ejemplo):
    ejemplo["datos"].update({f"k{i}": 1 for i in range(api.MAX_CLAVES)})
    assert client.post("/predecir", json=ejemplo).status_code == 422


def test_oversized_body_is_413(client, ejemplo):
    ejemplo["datos"]["DeviceInfo"] = "x" * (api.MAX_CUERPO_BYTES + 1)
    assert client.post("/predecir", json=ejemplo).status_code == 413


def test_oversized_chunked_body_is_413(client, ejemplo):
    cuerpo = json.dumps(ejemplo).encode() + b" " * api.MAX_CUERPO_BYTES

    def trozos():
        for i in range(0, len(cuerpo), 65536):
            yield cuerpo[i:i + 65536]
    r = client.post("/predecir", content=trozos(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_rate_limiter_blocks_after_the_quota():
    lim = api.LimitadorPorCliente(max_por_minuto=3)
    assert [lim.permitir("a", ahora=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert lim.permitir("b", ahora=3) is True            # another client is not affected
    assert lim.permitir("a", ahora=61) is True           # the window moves


def test_rate_limit_returns_429(client, ejemplo, monkeypatch):
    monkeypatch.setattr(api, "limitador", api.LimitadorPorCliente(max_por_minuto=2))
    codigos = [client.post("/predecir", json=ejemplo).status_code for _ in range(3)]
    assert codigos == [200, 200, 429]


# --- schema is discoverable ---------------------------------------------------------------

def test_schema_endpoint_lists_every_field(client, ejemplo):
    body = client.get("/esquema").json()
    assert body["obligatorios"] == OBLIGATORIOS
    todos = set(body["numericos"]) | set(body["categoricos"]) | {"TransactionID", "TransactionDT"}
    assert todos == set(ejemplo["datos"])


def test_openapi_warns_about_real_data(client):
    assert "datos reales" in client.get("/openapi.json").json()["info"]["description"]
