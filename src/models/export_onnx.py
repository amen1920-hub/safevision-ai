"""
export_onnx.py
===============
Exporte le modele final (safevision_yolov8s_v1.pt) au format ONNX,
standardise pour une inference optimisee via ONNX Runtime.

Usage :
    python src/models/export_onnx.py
    python src/models/export_onnx.py --model models/pipeline/best.pt --imgsz 640 --opset 12
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "safevision_yolov8s_v1.pt"


def main():
    parser = argparse.ArgumentParser(description="Export ONNX")
    parser.add_argument(
        "--model", type=Path, default=MODEL_PATH, help="poids .pt a exporter"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    print(f"Chargement du modele : {args.model}")
    model = YOLO(str(args.model))

    print("Export vers ONNX en cours...")
    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        dynamic=False,  # taille d'entree fixe -> plus rapide et plus simple pour l'API
        simplify=True,  # simplifie le graphe ONNX (optimisation)
        opset=args.opset,
    )

    print("=" * 60)
    print("EXPORT ONNX TERMINE")
    print("=" * 60)
    print(f"Fichier genere : {onnx_path}")


if __name__ == "__main__":
    main()
