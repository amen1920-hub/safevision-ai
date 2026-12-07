"""
simulate_traffic.py
====================
Envoie des images a l'API pour alimenter le journal des predictions, afin de
demontrer le monitoring sans avoir a cliquer image par image.

Deux modes :
    normal   images de validation et de test, comme la reference : pas de derive attendue
    drift    memes images assombries et reduites (nuit, camera de mauvaise qualite) :
             derive attendue sur la luminosite et la taille

Usage (API lancee avec `docker compose up`) :
    python src/monitoring/simulate_traffic.py --mode normal --n 40
    python src/monitoring/simulate_traffic.py --mode drift --n 40
    python src/monitoring/simulate_traffic.py --url http://localhost:8000 --mode normal
"""

import argparse
import io
import random
from pathlib import Path

import requests
from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIRS = [
    PROJECT_ROOT / "data" / "processed" / "valid" / "images",
    PROJECT_ROOT / "data" / "processed" / "test" / "images",
]


def list_images() -> list:
    images = []
    for directory in IMAGES_DIRS:
        images += [
            p
            for p in directory.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    if not images:
        raise FileNotFoundError(
            "Aucune image trouvee dans data/processed (lancer dvc pull)"
        )
    return sorted(images)


def degrade(image: Image.Image) -> Image.Image:
    """Simule une prise de vue de nuit avec une camera de mauvaise qualite."""
    darker = ImageEnhance.Brightness(image).enhance(0.3)
    return darker.resize((max(1, image.width // 2), max(1, image.height // 2)))


def to_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description="Simulation de trafic vers l'API")
    parser.add_argument(
        "--url", default="http://localhost:8001", help="adresse de l'API"
    )
    parser.add_argument("--mode", choices=["normal", "drift"], default="normal")
    parser.add_argument("--n", type=int, default=40, help="nombre d'images envoyees")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    health = requests.get(f"{args.url}/health", timeout=10).json()
    if not health.get("model_loaded"):
        raise SystemExit(f"Le modele n'est pas charge sur {args.url} : {health}")

    random.seed(args.seed)
    images = list_images()
    ok = 0
    for i in range(args.n):
        image = Image.open(random.choice(images)).convert("RGB")
        if args.mode == "drift":
            image = degrade(image)
        response = requests.post(
            f"{args.url}/predict",
            files={"file": ("simulation.jpg", to_jpeg(image), "image/jpeg")},
            timeout=60,
        )
        ok += response.status_code == 200
        print(f"\r{i + 1}/{args.n} images envoyees (succes : {ok})", end="", flush=True)
    print(f"\nTermine : mode '{args.mode}', {ok}/{args.n} predictions reussies.")


if __name__ == "__main__":
    main()
