"""The public documents must agree with the generated results and with the repository."""
import json
import os
import re
import runpy

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def leer(ruta):
    with open(os.path.join(RAIZ, ruta), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def m():
    return json.loads(leer("results/metrics.json"))


def dolares(x):
    return f"${x:,.0f}"


def test_readme_numbers_come_from_metrics_json(m):
    readme = leer("README.md")
    s = m["sensibilidad_revision_cobrada_a_fraudes_detectados"]
    incluido = m["modelo_incluido_(80%_train)"]
    esperados = [
        dolares(m["costo_test_sin_modelo"]), dolares(m["costo_test_umbral_0_5"]["costo_total"]),
        dolares(m["costo_test_marcar_todo"]), dolares(m["costo_test_umbral_validacion"]["costo_total"]),
        dolares(s["umbral_0_5"]), dolares(s["marcar_todo"]), dolares(s["umbral_validacion"]),
        dolares(incluido["costo_test_umbral_validacion"]["costo_total"]),
        dolares(incluido["costo_test_umbral_validacion_con_revision_cobrada"]),
        f"{m['pr_auc_test']:.3f}", f"{m['roc_auc_test']:.3f}", f"{incluido['pr_auc_test']:.3f}",
        f"{m['n_test']:,}", f"Threshold {m['umbral_elegido_en_validacion']:g}",
    ]
    for texto in esperados:
        assert texto in readme, texto
    # the summary percentages are the ones the numbers give
    mejora = 1 - m["costo_test_umbral_validacion"]["costo_total"] / m["costo_test_marcar_todo"]
    mejora_incluido = 1 - incluido["costo_test_umbral_validacion"]["costo_total"] / m["costo_test_marcar_todo"]
    assert f"about {mejora:.0%}" in readme and f"about {mejora_incluido:.0%}" in readme
    assert f"about {m['fraccion_marcada_test_umbral_validacion']:.0%} of transactions" in readme


def test_model_card_and_monitoring_doc_use_the_current_numbers(m):
    for ruta in ["docs/model_card.md", "docs/14_monitoring.md"]:
        texto = leer(ruta)
        assert dolares(m["costo_test_umbral_validacion"]["costo_total"]) in texto, ruta
        assert dolares(m["costo_test_marcar_todo"]) in texto, ruta
    monitoreo = leer("docs/14_monitoring.md")
    assert dolares(m["costo_test_por_umbral"]["0.050"]) in monitoreo
    assert dolares(m["costo_test_umbral_0_5"]["costo_total"]) in monitoreo


def test_threshold_file_matches_metrics(m):
    assert json.loads(leer("models/threshold.json"))["umbral"] == m["umbral_elegido_en_validacion"]


def test_documents_do_not_overclaim():
    readme, readme_es = leer("README.md"), leer("README.es.md")
    assert not re.search(r"\b\d+ tests\b", readme)              # a count goes stale; `make test` prints it
    assert "explicabilidad, monitoreo" not in readme_es
    assert "test_split_y_fuga.py" in readme and os.path.exists(os.path.join(RAIZ, "tests/test_split_y_fuga.py"))
    assert "permaneció intocado" not in leer("docs/07_hyperparameter_tuning.md")
    assert "identificador de\ntarjeta específico" not in leer("docs/05_feature_engineering.md")
    assert "with identity data, about\n3.5%" not in leer("docs/model_card.md")


@pytest.mark.parametrize("ruta", ["README.md", "README.es.md"])
def test_relative_links_exist(ruta):
    base = os.path.dirname(os.path.join(RAIZ, ruta))
    enlaces = re.findall(r"\]\((?!https?://|#)([^)#]+)(?:#[^)]*)?\)", leer(ruta))
    assert enlaces
    for enlace in enlaces:
        assert os.path.exists(os.path.join(base, enlace)), f"{ruta}: {enlace}"


def test_spanish_readme_lists_the_15_stage_documents():
    etapas = re.findall(r"\(docs/(\d\d)_[a-z_]+\.md\)", leer("README.es.md"))
    assert sorted(set(etapas)) == [f"{i:02d}" for i in range(1, 16)]


def test_notebooks_are_stored_without_outputs_or_placeholders():
    for nombre in ["notebooks/Proyecto.ipynb", "notebooks/00_notas_proyecto.ipynb"]:
        nb = json.loads(leer(nombre))
        for celda in nb["cells"]:
            assert not celda.get("outputs"), nombre          # outputs would redistribute Kaggle rows
            assert "tu explicación aquí" not in "".join(celda["source"])


def test_example_is_synthetic_and_reproducible(tmp_path, monkeypatch, ejemplo_base):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(os.path.join(RAIZ, "generar_ejemplo.py"), run_name="__main__")
    with open(tmp_path / "ejemplo_transaccion.json") as f:
        assert json.load(f) == ejemplo_base
