import json

import pytest

from umbral import cargar_umbral


def _base(tmp_path, contenido=None):
    (tmp_path / "models").mkdir()
    if contenido is not None:
        (tmp_path / "models" / "threshold.json").write_text(json.dumps(contenido))
    return str(tmp_path)


def test_env_wins_over_file(tmp_path):
    assert cargar_umbral(_base(tmp_path, {"umbral": 0.006}), {"FRAUD_THRESHOLD": "0.2"}) == 0.2


def test_file_then_default(tmp_path):
    assert cargar_umbral(_base(tmp_path, {"umbral": 0.006}), {}) == 0.006
    assert cargar_umbral(str(tmp_path / "vacio"), {}) == 0.5
    assert cargar_umbral(str(tmp_path / "vacio"), {"FRAUD_THRESHOLD": "  "}) == 0.5


@pytest.mark.parametrize("valor", ["abc", "0,006", "nan", "inf", "6", "-1", "1.0001"])
def test_invalid_env_threshold_fails_with_a_clear_message(tmp_path, valor):
    with pytest.raises(ValueError, match="FRAUD_THRESHOLD.*entre 0 y 1"):
        cargar_umbral(_base(tmp_path, {"umbral": 0.006}), {"FRAUD_THRESHOLD": valor})


@pytest.mark.parametrize("contenido", [{"umbral": 7}, {"umbral": "x"}, {}])
def test_invalid_file_threshold_fails(tmp_path, contenido):
    with pytest.raises(ValueError, match="threshold.json"):
        cargar_umbral(_base(tmp_path, contenido), {})


def test_api_refuses_to_start_with_an_invalid_threshold(monkeypatch):
    from fastapi.testclient import TestClient

    import api
    monkeypatch.setenv("FRAUD_THRESHOLD", "7")
    with pytest.raises(ValueError, match="FRAUD_THRESHOLD"):
        with TestClient(api.app):
            pass
