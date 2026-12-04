"""
evaluate_best.py
=================
Etape d'evaluation du pipeline DVC : evalue un modele sur un split (par defaut le
jeu de TEST), ecrit les metriques dans un fichier JSON suivi par DVC et les envoie
a MLflow.

Usage :
    python src/models/evaluate_best.py --model models/pipeline/best.pt \\
        --split test --imgsz 640 --out reports/pipeline/metrics.json
"""

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "data" / "processed" / "data.yaml"


def evaluate(model_path: Path, split: str, imgsz: int) -> dict:
    from ultralytics import YOLO  # import tardif : ultralytics est lourd

    model = YOLO(str(model_path))
    res = model.val(
        data=str(DATA_YAML),
        split=split,
        imgsz=imgsz,
        plots=False,
        verbose=False,
        project=str(PROJECT_ROOT / "runs" / "pipeline"),
        name=f"eval_{split}",
        exist_ok=True,
    )
    return {
        "split": split,
        "mAP50": round(float(res.box.map50), 4),
        "mAP50_95": round(float(res.box.map), 4),
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
    }


def log_to_mlflow(metrics: dict, model_path: Path) -> None:
    try:
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("safevision-ai")
        with mlflow.start_run(run_name=f"pipeline_evaluation_{metrics['split']}"):
            mlflow.log_param("model_file", str(model_path))
            mlflow.log_param("split", metrics["split"])
            for key in ("mAP50", "mAP50_95", "precision", "recall"):
                mlflow.log_metric(key, metrics[key])
        print("Metriques logguees dans MLflow.")
    except Exception as e:
        print(f"(MLflow non disponible : {e})")


def main():
    parser = argparse.ArgumentParser(description="Evaluation d'un modele YOLO")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--out", type=Path, required=True, help="fichier JSON de sortie"
    )
    args = parser.parse_args()

    metrics = evaluate(args.model, args.split, args.imgsz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    log_to_mlflow(metrics, args.model)


if __name__ == "__main__":
    main()
