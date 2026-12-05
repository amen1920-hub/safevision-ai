"""
monitoring.py
==============
Supervision de l'API en production :

    - journal structure des predictions (un objet JSON par ligne, fichier .jsonl) :
      c'est la matiere premiere de la detection de derive (src/monitoring/drift_report.py) ;
    - metriques Prometheus exposees sur GET /metrics (nombre de requetes, erreurs,
      latence d'inference, infractions detectees...), lues par Prometheus puis Grafana.

Le monitoring ne doit jamais faire echouer une prediction : toute erreur est
journalisee puis ignoree.
"""

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from prometheus_client import Counter, Gauge, Histogram
from PIL import Image

logger = logging.getLogger("safevision.monitoring")

# ------------------------------------------------------------------
# Metriques Prometheus
# ------------------------------------------------------------------

PREDICTIONS_TOTAL = Counter("safevision_predictions_total", "Images analysees")
DETECTIONS_TOTAL = Counter(
    "safevision_detections_total", "Objets detectes", ["class_name"]
)
VIOLATIONS_TOTAL = Counter(
    "safevision_violations_total",
    "Equipements manquants detectes (classes NO-...)",
    ["class_name"],
)
ERRORS_TOTAL = Counter(
    "safevision_prediction_errors_total", "Requetes de prediction en erreur", ["kind"]
)
INFERENCE_SECONDS = Histogram(
    "safevision_inference_seconds",
    "Duree d'inference du modele",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5),
)
IMAGE_BRIGHTNESS = Histogram(
    "safevision_image_brightness",
    "Luminosite moyenne des images recues (0 = noir, 255 = blanc)",
    buckets=(32, 64, 96, 128, 160, 192, 224, 255),
)
MEAN_CONFIDENCE = Histogram(
    "safevision_mean_confidence",
    "Confiance moyenne des detections d'une image",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MODEL_LOADED = Gauge("safevision_model_loaded", "1 si le modele est charge, sinon 0")

# ------------------------------------------------------------------
# Journal des predictions
# ------------------------------------------------------------------

_write_lock = threading.Lock()


def log_path() -> Path:
    """Chemin du journal (variable PREDICTION_LOG_PATH, lue a chaque appel)."""
    return Path(os.environ.get("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))


def count_error(kind: str) -> None:
    ERRORS_TOTAL.labels(kind=kind).inc()


def image_brightness(image: Image.Image) -> float:
    """Luminosite moyenne (0-255), calculee sur une miniature pour rester rapide."""
    thumbnail = image.convert("L").resize((64, 64))
    return float(np.asarray(thumbnail).mean())


def build_entry(image: Image.Image, result: dict, model_version: str) -> dict:
    detections = result["detections"]
    class_counts: dict = {}
    for detection in detections:
        name = detection["class_name"]
        class_counts[name] = class_counts.get(name, 0) + 1
    confidences = [d["confidence"] for d in detections]
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": uuid.uuid4().hex[:12],
        "model_version": model_version,
        "latency_ms": result["inference_time_ms"],
        "n_detections": len(detections),
        "n_violations": sum(n for c, n in class_counts.items() if c.startswith("NO-")),
        "mean_confidence": (
            round(float(np.mean(confidences)), 4) if confidences else None
        ),
        "min_confidence": round(float(np.min(confidences)), 4) if confidences else None,
        "brightness": round(image_brightness(image), 2),
        "width": result["image_width"],
        "height": result["image_height"],
        "class_counts": class_counts,
    }


def update_metrics(entry: dict) -> None:
    PREDICTIONS_TOTAL.inc()
    INFERENCE_SECONDS.observe(entry["latency_ms"] / 1000)
    IMAGE_BRIGHTNESS.observe(entry["brightness"])
    if entry["mean_confidence"] is not None:
        MEAN_CONFIDENCE.observe(entry["mean_confidence"])
    for name, count in entry["class_counts"].items():
        DETECTIONS_TOTAL.labels(class_name=name).inc(count)
        if name.startswith("NO-"):
            VIOLATIONS_TOTAL.labels(class_name=name).inc(count)


def write_entry(entry: dict) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def record_prediction(
    image: Image.Image, result: dict, model_version: str = "1"
) -> None:
    """Met a jour les metriques et ajoute une ligne au journal. Ne leve jamais d'erreur."""
    try:
        entry = build_entry(image, result, model_version)
        update_metrics(entry)
        write_entry(entry)
    except Exception as e:  # le monitoring ne doit jamais casser une prediction
        logger.warning("Monitoring : echec de l'enregistrement (%s)", e)
