"""
build_reference.py
===================
Calcule les valeurs de REFERENCE du monitoring : memes mesures que le journal des
predictions (luminosite, taille, nombre de detections, confiance...), calculees en
faisant tourner le modele de production sur les images de validation et de test.

Ces images n'ont servi ni a l'entrainement ni a la baseline : elles representent
le comportement normal du modele sur des donnees jamais vues.

Sortie : reports/monitoring/reference.csv (a versionner dans Git, il est petit).

Usage (environnement principal, avec Ultralytics) :
    python src/monitoring/build_reference.py
"""

import csv
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

IMAGES_DIRS = {
    "valid": PROJECT_ROOT / "data" / "processed" / "valid" / "images",
    "test": PROJECT_ROOT / "data" / "processed" / "test" / "images",
}
OUTPUT = PROJECT_ROOT / "reports" / "monitoring" / "reference.csv"

# Memes colonnes que dans logs/predictions.jsonl (voir backend/app/monitoring.py)
FEATURES = [
    "brightness",
    "width",
    "height",
    "n_detections",
    "n_violations",
    "mean_confidence",
]


def main():
    from app.inference import InferenceEngine
    from app.monitoring import build_entry

    engine = InferenceEngine()
    rows = []
    for split, directory in IMAGES_DIRS.items():
        images = sorted(
            p
            for p in directory.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not images:
            raise FileNotFoundError(f"Aucune image dans {directory} (lancer dvc pull)")
        print(f"{split} : {len(images)} images")
        for path in images:
            image = Image.open(path).convert("RGB")
            entry = build_entry(image, engine.predict(image), model_version="reference")
            rows.append({"split": split, **{key: entry[key] for key in FEATURES}})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", *FEATURES])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reference enregistree : {OUTPUT} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
