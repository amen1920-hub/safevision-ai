"""
pipeline_flow.py
=================
Orchestration du pipeline SafeVision AI avec Prefect.

Le flow enchaine les etapes du pipeline DVC (dvc.yaml) :

    verification MLflow -> check_data -> train -> evaluate -> export_onnx -> controle qualite

Gestion des erreurs :
    - chaque etape est une tache Prefect avec des REPRISES AUTOMATIQUES (retries) ;
    - le controle qualite fait echouer le flow si le mAP50 est sous le seuil ;
    - en cas d'echec du flow, un message est ajoute a reports/pipeline/failures.log.

Usage :
    python src/orchestration/pipeline_flow.py                  # une execution
    python src/orchestration/pipeline_flow.py --min-map50 0.6  # seuil qualite
    python src/orchestration/pipeline_flow.py --skip-train     # reutilise best.pt existant
    python src/orchestration/pipeline_flow.py --serve          # planifie (chaque dimanche 3 h)

Interface Prefect : lancer `prefect server start` dans un autre terminal, puis ouvrir
http://127.0.0.1:4200
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from prefect import flow, task

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_FILE = PROJECT_ROOT / "reports" / "pipeline" / "metrics.json"
FAILURE_LOG = PROJECT_ROOT / "reports" / "pipeline" / "failures.log"
MLFLOW_URL = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def dvc_command() -> list:
    """Commande DVC : l'executable `dvc` du PATH (celui du terminal), sinon `python -m dvc`."""
    executable = shutil.which("dvc")
    return [executable] if executable else [sys.executable, "-m", "dvc"]


def run_command(command: list) -> None:
    """Lance une commande en affichant sa sortie en direct (visible dans Prefect)."""
    print(f"$ {' '.join(command)}")
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail = []
    for line in process.stdout:
        line = line.rstrip()
        print(line)
        tail = (tail + [line])[-15:]
    if process.wait() != 0:
        raise RuntimeError(
            f"Commande en echec (code {process.returncode}) :\n" + "\n".join(tail)
        )


@task(name="verifier-mlflow", retries=3, retry_delay_seconds=5)
def check_mlflow(url: str) -> None:
    """MLflow doit tourner : l'entrainement et l'evaluation y envoient leurs resultats."""
    with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
        print(f"MLflow repond ({response.status}) sur {url}")


@task(name="etape-dvc", retries=2, retry_delay_seconds=10)
def run_dvc_stage(stage: str) -> None:
    """Execute une etape du pipeline DVC (uniquement celle-la)."""
    run_command(dvc_command() + ["repro", "--single-item", stage])


@task(name="controle-qualite")
def quality_gate(min_map50: float) -> dict:
    """Fait echouer le flow si le mAP50 mesure est sous le seuil (pas de reprise)."""
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    print(f"Metriques : {metrics}")
    if metrics["mAP50"] < min_map50:
        raise ValueError(
            f"mAP50 = {metrics['mAP50']} sous le seuil {min_map50} : modele refuse"
        )
    print(f"Controle qualite reussi : mAP50 {metrics['mAP50']} >= {min_map50}")
    return metrics


def notify_failure(flow, flow_run, state) -> None:
    """Appele par Prefect quand le flow echoue : garde une trace dans failures.log."""
    FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {flow_run.name} | {state.message}\n"
    with open(FAILURE_LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(f"ECHEC enregistre dans {FAILURE_LOG}")


@flow(
    name="safevision-training-pipeline",
    log_prints=True,
    on_failure=[notify_failure],
)
def training_pipeline(min_map50: float = 0.50, skip_train: bool = False) -> dict:
    check_mlflow(MLFLOW_URL)
    run_dvc_stage.with_options(name="check_data")("check_data")
    if skip_train:
        print("Entrainement ignore (--skip-train) : best.pt existant reutilise.")
    else:
        # Un entrainement est long : une seule reprise, apres une pause plus longue.
        run_dvc_stage.with_options(name="train", retries=1, retry_delay_seconds=60)(
            "train"
        )
    run_dvc_stage.with_options(name="evaluate")("evaluate")
    run_dvc_stage.with_options(name="export_onnx")("export_onnx")
    return quality_gate(min_map50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flow Prefect SafeVision AI")
    parser.add_argument("--min-map50", type=float, default=0.50)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--serve", action="store_true", help="planifie le flow (cron)")
    args = parser.parse_args()

    if args.serve:
        training_pipeline.serve(
            name="safevision-hebdomadaire",
            cron="0 3 * * 0",  # chaque dimanche a 3 h
            parameters={"min_map50": args.min_map50, "skip_train": args.skip_train},
        )
    else:
        training_pipeline(min_map50=args.min_map50, skip_train=args.skip_train)
