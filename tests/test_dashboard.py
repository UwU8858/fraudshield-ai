"""Dashboard: helper functions, the page content, and the two charts served over HTTP.

Needs requirements-dashboard.txt. Uses synthetic rows, so no Kaggle data.
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd
import pytest
from sinteticos import datos_codificados

from tablero import (
    DESCONOCIDO,
    REDES,
    categoria_activa,
    describir_variable,
    resumen_grupo,
    tabla_contribuciones,
)

pytest.importorskip("streamlit")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PNG = b"\x89PNG\r\n\x1a\n"


# --- helpers -------------------------------------------------------------------------------

def test_active_category_never_shows_nan():
    fila = pd.DataFrame({'card4_visa': [False], 'card4_nan': [True], 'card6_debit': [True],
                         'ProductCD_W': [0], 'ProductCD_C': [0]})
    assert categoria_activa(fila, 'card4_', REDES) == DESCONOCIDO
    assert categoria_activa(fila, 'card6_') == 'debit'
    assert categoria_activa(fila, 'ProductCD_') == DESCONOCIDO
    fila['card4_nan'], fila['card4_visa'] = False, True
    assert categoria_activa(fila, 'card4_', REDES) == 'Visa'


def test_contribution_table_is_sorted_and_readable():
    tabla = tabla_contribuciones([0.1, -2.0, 0.5, 0.0], [1.5, np.nan, True, 3],
                                 ['TransactionAmt', 'V258', 'card4_visa', 'C1'], n=3)
    assert tabla['Variable'].tolist() == ['V258', 'card4_visa', 'TransactionAmt']
    assert tabla['Efecto'].tolist() == ['Baja el riesgo', 'Sube el riesgo', 'Sube el riesgo']
    assert tabla['Valor en esta transacción'].tolist() == ['Sin dato', 'Sí', '1.5']
    assert tabla['Qué es'].str.len().min() > 5


def test_every_shipped_feature_has_a_description():
    for col in joblib.load(os.path.join(RAIZ, "models", "feature_cols.pkl")):
        assert describir_variable(col) != "Variable del modelo", col


def test_group_summary_is_chronological_and_uses_the_threshold():
    tx = pd.DataFrame({'TransactionID': [3, 1, 2], 'TransactionDT': [30, 10, 20],
                       'TransactionAmt': [5.0, 6.0, 33.261], 'isFraud': [1, 0, 0]})
    r = resumen_grupo(tx, [0.5, 0.001, 0.006], umbral=0.006)
    assert r['TransactionID'].tolist() == [1, 2, 3]
    assert r['Decisión'].tolist() == ['Aprobar', 'Revisar', 'Revisar']
    assert r['Fraude real'].tolist() == ['No', 'No', 'Sí']
    assert r['Probabilidad estimada (%)'].tolist() == [0.1, 0.6, 50.0]
    assert r['Monto (USD)'].tolist() == [6.0, 33.26, 5.0]


# --- the page ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def parquet_sintetico(tmp_path_factory):
    stats = joblib.load(os.path.join(RAIZ, "models", "feature_engineering_stats.pkl"))
    feature_cols = joblib.load(os.path.join(RAIZ, "models", "feature_cols.pkl"))
    ruta = tmp_path_factory.mktemp("datos") / "test_encoded.parquet"
    datos_codificados(40, stats, feature_cols, semilla=7).to_parquet(ruta)
    return str(ruta)


def _textos(at):
    partes = [e.value for e in list(at.markdown) + list(at.header) + list(at.subheader) + list(at.caption)]
    partes += [e.value for e in list(at.warning) + list(at.success) + list(at.error)]
    partes += [f"{m.label}={m.value}" for m in at.metric]
    return "\n".join(str(p) for p in partes)


def test_page_content(parquet_sintetico, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("FRAUDSHIELD_TEST_PARQUET", parquet_sintetico)
    monkeypatch.delenv("FRAUD_THRESHOLD", raising=False)
    at = AppTest.from_file(os.path.join(RAIZ, "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    texto = _textos(at)

    # first row of the synthetic data has no card network or type
    assert "Red de la tarjeta=Desconocido" in texto and "Tipo de tarjeta=Desconocido" in texto
    assert "=nan" not in texto
    assert "Umbral de revisión=0.6%" in texto
    assert "Decisión:" in texto and "SOSPECHOSA" not in texto
    assert "Grupo anónimo card1=" in texto and "Número de tarjeta" not in texto
    assert "no es el historial de una tarjeta" in texto.replace("**", "")

    # the SHAP explanation exists as text, not only as an image
    contribuciones, grupo = [d.value for d in at.dataframe]
    assert len(contribuciones) == 10
    assert {'Variable', 'Qué es', 'Contribución (log-odds)', 'Efecto'} <= set(contribuciones.columns)
    assert contribuciones['Contribución (log-odds)'].abs().is_monotonic_decreasing
    assert set(grupo['Decisión']) <= {"Revisar", "Aprobar"} and len(grupo) >= 1

    # choosing another transaction re-renders without errors
    at.selectbox[0].select_index(5).run()
    assert not at.exception, at.exception


def test_page_explains_missing_data(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("FRAUDSHIELD_TEST_PARQUET", str(tmp_path / "no_existe.parquet"))
    at = AppTest.from_file(os.path.join(RAIZ, "app.py"), default_timeout=180).run()
    assert not at.exception
    assert "make train" in at.error[0].value


# --- smoke test of the real server: the charts must be served ------------------------------

def _puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_charts_are_served_over_http(parquet_sintetico):
    """Runs `streamlit run app.py`, opens a session like a browser would and downloads both charts.

    This is the test a clean install failed: with an unpinned starlette every
    /media/*.png answered 500 and the page showed two broken images.
    """
    from streamlit.proto.BackMsg_pb2 import BackMsg
    from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
    from websockets.sync.client import connect

    puerto = _puerto_libre()
    entorno = dict(os.environ, FRAUDSHIELD_TEST_PARQUET=parquet_sintetico)
    entorno.pop("FRAUD_THRESHOLD", None)
    servidor = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.address", "127.0.0.1", "--server.port", str(puerto),
         "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false"],
        cwd=RAIZ, env=entorno, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{puerto}"
    try:
        limite = time.time() + 120
        while True:
            try:
                if urllib.request.urlopen(f"{base}/_stcore/health", timeout=2).status == 200:
                    break
            except OSError:
                pass
            assert servidor.poll() is None, servidor.stdout.read().decode()[-2000:]
            assert time.time() < limite, "streamlit no arrancó en 120 s"
            time.sleep(0.5)

        imagenes, errores, terminado = [], [], False
        with connect(f"ws://127.0.0.1:{puerto}/_stcore/stream", subprotocols=["streamlit"],
                     max_size=None, open_timeout=60) as ws:
            peticion = BackMsg()
            peticion.rerun_script.query_string = ""
            ws.send(peticion.SerializeToString())
            while not terminado:
                mensaje = ForwardMsg()
                mensaje.ParseFromString(ws.recv(timeout=240))
                tipo = mensaje.WhichOneof("type")
                if tipo == "script_finished":
                    terminado = True
                elif tipo == "delta" and mensaje.delta.WhichOneof("type") == "new_element":
                    elemento = mensaje.delta.new_element
                    if elemento.WhichOneof("type") == "imgs":
                        imagenes += [img.url for img in elemento.imgs.imgs]
                    elif elemento.WhichOneof("type") == "exception":
                        errores.append(elemento.exception.message)

            assert not errores, errores
            assert len(imagenes) == 2, imagenes              # SHAP waterfall + group chart
            for url in imagenes:
                # same header a browser sends; the gzip path is the one that broke
                peticion_http = urllib.request.Request(base + url, headers={"Accept-Encoding": "identity"})
                with urllib.request.urlopen(peticion_http, timeout=30) as r:
                    assert r.status == 200
                    assert r.read().startswith(PNG)
                comprimida = urllib.request.Request(base + url, headers={"Accept-Encoding": "gzip"})
                with urllib.request.urlopen(comprimida, timeout=30) as r:
                    assert r.status == 200 and len(r.read()) > 1000
    finally:
        servidor.terminate()
        try:
            servidor.wait(timeout=20)
        except subprocess.TimeoutExpired:
            servidor.kill()
