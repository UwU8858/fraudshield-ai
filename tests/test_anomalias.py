"""The Isolation Forest is a separate experiment (not used by the API or the dashboard)."""
import joblib
import numpy as np
from sinteticos import datos_codificados

from anomaly_detection import FEATURES_ANOMALIAS, entrenar_detector_anomalias, evaluar_anomalias


def test_anomaly_detector_trains_and_flags_about_one_percent(capsys):
    stats = joblib.load("models/feature_engineering_stats.pkl")
    feature_cols = joblib.load("models/feature_cols.pkl")
    datos = datos_codificados(400, stats, feature_cols, semilla=3)
    assert set(FEATURES_ANOMALIAS) <= set(feature_cols)
    assert 'card1' not in FEATURES_ANOMALIAS             # a group code, not a magnitude
    detector = entrenar_detector_anomalias(datos)
    pred = evaluar_anomalias(detector, datos, datos['isFraud'])
    assert set(np.unique(pred)) <= {-1, 1}
    assert 1 <= (pred == -1).sum() <= 12                 # contamination = 1% of 400 rows
    assert "Tasa de fraude en transacciones anómalas" in capsys.readouterr().out
