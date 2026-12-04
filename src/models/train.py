"""
train.py
=========
Point d'entree unique pour entrainer l'un des deux modeles. Le suivi (parametres,
metriques, poids) est enregistre automatiquement dans MLflow par Ultralytics.

Usage :
    python src/models/train.py --model baseline
    python src/models/train.py --model advanced
    python src/models/train.py --model advanced --name advanced_yolov8s_test

    # Mode pipeline DVC : modele et reglages lus dans params.yaml (section "train"),
    # run nomme "pipeline_<modele>", meilleur modele copie vers --output
    python src/models/train.py --use-params --output models/pipeline/best.pt

ATTENTION : avec le nom par defaut, un nouvel entrainement ecrase le dossier
des resultats du run existant. Utilise --name pour un essai.

Le serveur MLflow doit tourner dans un autre terminal (http://127.0.0.1:5000).
Le chemin de data.yaml et les hyperparametres sont definis dans architecture.py.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from architecture import (
    MODEL_CONFIGS,
    PARAM_KEYS,
    build_model,
    get_train_args,
    load_params,
)

os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "safevision-ai")


def check_data() -> bool:
    """Verifie les donnees (voir src/data/dataset.py) avant de lancer l'entrainement."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from dataset import run_checks

    return run_checks()


def main():
    parser = argparse.ArgumentParser(description="Entrainement SafeVision AI")
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), default=None)
    parser.add_argument(
        "--name", default=None, help="Nom du run (defaut : celui du modele)"
    )
    parser.add_argument(
        "--use-params",
        action="store_true",
        help="Lire le modele et les reglages dans params.yaml (pipeline DVC)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Copie le meilleur modele (best.pt) ici",
    )
    parser.add_argument(
        "--skip-check", action="store_true", help="Ne pas verifier les donnees avant"
    )
    args = parser.parse_args()

    overrides = None
    run_name = args.name
    if args.use_params:
        params = load_params()["train"]
        model_name = params["model"]
        overrides = {key: params[key] for key in PARAM_KEYS if key in params}
        run_name = (
            run_name or f"pipeline_{model_name}"
        )  # n'ecrase pas les runs existants
    else:
        model_name = args.model
    if model_name is None:
        parser.error("indiquer --model ou --use-params")

    if not args.skip_check and not check_data():
        print("Verification des donnees echouee : entrainement annule.")
        sys.exit(1)

    train_args = get_train_args(model_name, run_name, overrides)
    print(f"Entrainement '{model_name}' - run '{train_args['name']}'")
    model = build_model(model_name)
    model.train(**train_args)

    if args.output is not None:
        best = Path(model.trainer.best)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, args.output)
        print(f"Meilleur modele copie vers : {args.output}")

    print("=" * 60)
    print(f"ENTRAINEMENT '{model_name.upper()}' TERMINE")
    print("=" * 60)
    print("Resultats : voir MLflow sur http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
