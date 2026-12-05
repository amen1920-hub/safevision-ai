"""Tests du monitoring : metriques Prometheus et journal des predictions."""

import io
import json

from prometheus_client import REGISTRY

from tests.test_api import post_image


def sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def test_metrics_endpoint_is_exposed(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "safevision_predictions_total" in response.text
    assert "safevision_model_loaded 1.0" in response.text


def test_predict_updates_metrics(client, jpeg_bytes):
    before = sample("safevision_predictions_total")
    before_class = sample("safevision_detections_total", {"class_name": "Hardhat"})
    assert post_image(client, "/predict", jpeg_bytes).status_code == 200
    assert sample("safevision_predictions_total") == before + 1
    assert (
        sample("safevision_detections_total", {"class_name": "Hardhat"})
        == before_class + 1
    )


def test_predict_writes_one_log_line(client, jpeg_bytes, tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_file))
    post_image(client, "/predict", jpeg_bytes)
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["n_detections"] == 1
    assert entry["n_violations"] == 0
    assert entry["class_counts"] == {"Hardhat": 1}
    assert entry["width"] == 64 and entry["height"] == 48
    assert 100 < entry["brightness"] < 140  # image grise (120)
    assert entry["model_version"] == "1"


def test_invalid_image_counts_an_error(client):
    before = sample("safevision_prediction_errors_total", {"kind": "invalid_image"})
    response = client.post(
        "/predict",
        files={"file": ("x.jpg", io.BytesIO(b"pas une image"), "image/jpeg")},
    )
    assert response.status_code == 400
    after = sample("safevision_prediction_errors_total", {"kind": "invalid_image"})
    assert after == before + 1


def test_log_failure_does_not_break_the_api(client, jpeg_bytes, tmp_path, monkeypatch):
    # Le chemin du journal est un DOSSIER : l'ecriture echoue, la prediction doit passer.
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path))
    assert post_image(client, "/predict", jpeg_bytes).status_code == 200
