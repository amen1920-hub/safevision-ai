"""
drift_report.py
================
Detecte la DERIVE des donnees en production avec Evidently : compare les images
recues par l'API (logs/predictions.jsonl) a la reference (reports/monitoring/reference.csv).

Mesures surveillees : luminosite, taille de l'image, nombre de detections, nombre
d'equipements manquants et confiance moyenne du modele (une baisse de confiance est
souvent le premier signe qu'un modele rencontre des donnees inhabituelles).

Sorties (dans reports/monitoring/) :
    drift_report.html     rapport Evidently, a ouvrir dans le navigateur
    drift_summary.json    verdict lisible par un programme (utilise par le flow Prefect)

Usage (environnement de monitoring, voir src/monitoring/requirements-monitoring.txt) :
    python src/monitoring/drift_report.py
    python src/monitoring/drift_report.py --min-rows 10 --drift-share 0.4
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES = [
    "brightness",
    "width",
    "height",
    "n_detections",
    "n_violations",
    "mean_confidence",
]


def load_reference(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)[FEATURES]


def load_current(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)[FEATURES]


def drifted_columns(metrics: list) -> list:
    """Colonnes en derive d'apres les resultats Evidently (selon la methode statistique)."""
    drifted = []
    for metric in metrics:
        match = re.match(
            r"ValueDrift\(column=(.+?),method=(.+?),threshold=(.+?)\)",
            metric["metric_name"],
        )
        if not match:
            continue
        column, method, threshold = (
            match.group(1),
            match.group(2),
            float(match.group(3)),
        )
        value = float(metric["value"])
        # p-value : derive si value < seuil ; distance : derive si value > seuil
        if ("p_value" in method and value < threshold) or (
            "p_value" not in method and value > threshold
        ):
            drifted.append(column)
    return drifted


def run_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=FEATURES)
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    return snapshot.dict()


def main():
    parser = argparse.ArgumentParser(description="Rapport de derive SafeVision AI")
    parser.add_argument(
        "--reference",
        type=Path,
        default=PROJECT_ROOT / "reports/monitoring/reference.csv",
    )
    parser.add_argument(
        "--log", type=Path, default=PROJECT_ROOT / "logs/predictions.jsonl"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "reports/monitoring"
    )
    parser.add_argument(
        "--min-rows", type=int, default=20, help="images minimum pour conclure"
    )
    parser.add_argument(
        "--drift-share",
        type=float,
        default=0.5,
        help="part de colonnes en derive qui declenche l'alerte",
    )
    args = parser.parse_args()

    reference = load_reference(args.reference)
    current = load_current(args.log)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference": len(reference),
        "n_current": len(current),
        "drift_share_threshold": args.drift_share,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "drift_summary.json"

    if len(current) < args.min_rows:
        summary.update(status="insufficient_data", drifted_columns=[], drift_share=None)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"Pas assez de donnees : {len(current)} images (minimum {args.min_rows})."
        )
        return

    report = run_report(reference, current, args.out_dir / "drift_report.html")
    columns = drifted_columns(report["metrics"])
    share = len(columns) / len(FEATURES)
    summary.update(
        status="drift" if share >= args.drift_share else "ok",
        drifted_columns=columns,
        drift_share=round(share, 3),
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Images de reference : {len(reference)} | images recentes : {len(current)}")
    print(f"Colonnes en derive : {columns if columns else 'aucune'} ({share:.0%})")
    print(f"Verdict : {summary['status'].upper()}")
    print(f"Rapport : {args.out_dir / 'drift_report.html'}")


if __name__ == "__main__":
    main()
