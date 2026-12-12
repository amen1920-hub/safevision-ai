# SafeVision AI

Détection automatique des équipements de protection individuelle (EPI) sur chantier, en temps réel, avec un
cycle de vie MLOps complet : versioning, suivi d'expériences, orchestration, tests automatiques et monitoring.

Une image ou un flux webcam est envoyé à une API FastAPI. Un modèle YOLOv8 (exporté en ONNX) détecte les
personnes et les équipements de sécurité. L'interface React dessine les boîtes, affiche les scores et
déclenche une **alerte sonore et visuelle** quand un équipement manque (classes `NO-…`).

![Interface SafeVision AI](docs/screenshot.png)

## Sommaire

1. [Résultats](#résultats)
2. [Architecture](#architecture)
3. [Guide de déploiement pas à pas](#guide-de-déploiement-pas-à-pas)
4. [Interface](#interface)
5. [API](#api)
6. [Cycle MLOps](#cycle-mlops)
7. [Monitoring](#monitoring)
8. [Tests et CI](#tests-et-ci)
9. [Structure du dépôt](#structure-du-dépôt)
10. [Limites connues](#limites-connues)

## Résultats

Classes détectées : `Person`, `Hardhat`, `NO-Hardhat`, `Safety Vest`, `NO-Safety Vest`, `Mask`, `NO-Mask`,
`Gloves`, `Safety Cone`. Les classes `NO-…` signalent un équipement **manquant**.

### Baseline contre modèle avancé

Évaluation sur le **jeu de test** (55 images, 708 objets), jamais utilisé pour choisir le modèle.

| Modèle | mAP@50 | mAP@[.5:.95] | Précision | Rappel |
|---|---|---|---|---|
| Baseline : YOLOv8n (30 epochs) | 0,587 | 0,339 | 0,771 | 0,548 |
| **Avancé : YOLOv8s** (80 epochs, mixup, copy_paste) | **0,657** | **0,358** | 0,785 | **0,617** |

Le modèle avancé améliore surtout le mAP@50 et le rappel : il rate moins d'objets. Sa précision progresse
peu. Détail par classe : `reports/evaluation/per_class.csv`.

### Reproductibilité du pipeline

Le pipeline DVC orchestré par Prefect refait l'entraînement de 80 epochs de bout en bout et retrouve les
mêmes performances sur le test : mAP@50 = 0,660, mAP@[.5:.95] = 0,359, précision = 0,802, rappel = 0,608.
Les écarts avec le tableau ci-dessus (de l'ordre du centième) sont dans le bruit d'un jeu de test de 55 images.

### Quantification (CPU, jeu de test)

Script : `src/models/quantize_onnx.py`.

| Variante | Taille | Latence | mAP@50 | mAP@[.5:.95] |
|---|---|---|---|---|
| FP32 (en production) | 42,7 Mo | 187 ms | 0,661 | 0,358 |
| FP16 | 21,4 Mo | 187 ms | 0,659 | 0,358 |
| INT8 (statique, tête de détection en FP32) | 17,2 Mo | 137 ms | 0,626 | 0,336 |

Le FP16 divise la taille par 2 sans perte de précision, mais n'accélère pas le calcul sur processeur.
L'INT8 est 1,36 fois plus rapide mais perd 3,5 points de mAP@50 : le FP32 reste donc le modèle servi par
l'API, car pour une application de sécurité, rater un équipement manquant coûte plus cher que quelques
millisecondes. Une première tentative INT8, avec la tête de détection quantifiée, donnait un mAP nul :
les scores étaient écrasés à zéro. La version finale la laisse en précision normale.

## Architecture

```
                      ┌──────────────────────────── Docker Compose ────────────────────────────┐
Navigateur ─► Frontend React (nginx :3000) ─► API FastAPI (:8000) ─► ONNX Runtime (YOLOv8s)
                                                   │  ├─► logs/predictions.jsonl  (journal)
                                                   │  └─► /metrics ─► Prometheus (:9090) ─► Grafana (:3001)
                      └────────────────────────────┴───────────────────────────────────────────┘

Hors conteneurs :  DVC (données, modèle, pipeline)  ·  MLflow (:5000)  ·  Prefect (:4200)  ·  Evidently (dérive)
```

| Couche | Technologie |
|---|---|
| Modèle | YOLOv8 (Ultralytics), export ONNX, ONNX Runtime |
| API | FastAPI asynchrone (inférence dans un pool de threads), Pydantic v2, Swagger sur `/docs` |
| Interface | React, Vite, Tailwind CSS |
| Versioning | Git, DVC (`dvc.yaml`, `params.yaml`) |
| Suivi d'expériences | MLflow (runs, registre des modèles) |
| Orchestration | Prefect (reprises automatiques, contrôle qualité) |
| CI | GitHub Actions |
| Monitoring | journal JSONL, Prometheus, Grafana, Evidently |
| Conteneurs | Docker Compose, builds multi-stage |

## Guide de déploiement pas à pas

Prérequis : Docker Desktop (ou Docker Engine + Compose), Git, Python 3.11.

### 1. Cloner et préparer

```bash
git clone https://github.com/amen1920-hub/safevision-ai.git
cd safevision-ai
python -m venv venv
venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
pip install -r requirements.txt
```

### 2. Récupérer le modèle

Le modèle (44 Mo) et les données ne sont pas dans Git : ils sont versionnés avec DVC. Le dossier `models/`
doit contenir `safevision_yolov8s_v1.onnx` avant de lancer l'application.

```bash
pip install dvc dvc-gdrive
dvc pull models/safevision_yolov8s_v1.onnx.dvc
```

Le remote DVC est un Google Drive privé : l'accès doit être autorisé par l'auteur du projet. Sans le
fichier ONNX, l'API démarre mais répond `503` sur `/predict`.

### 3. Lancer l'application

```bash
docker compose up --build
```

- Interface : http://localhost:3000
- API et Swagger : http://localhost:8000/docs

> **Port 8000 déjà utilisé ?** Crée un fichier `.env` à la racine contenant `API_PORT=8001`, puis relance
> `docker compose up --build`. L'API sera alors sur http://localhost:8001.

### 4. Lancer aussi la supervision (Prometheus et Grafana)

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up --build
```

- Prometheus : http://localhost:9090 (onglet **Alerts** : 4 règles d'alerte)
- Grafana : http://localhost:3001 (tableau de bord **SafeVision AI - Supervision**, sans mot de passe)

### 5. Lancer MLflow et Prefect (pour l'entraînement et l'orchestration)

Dans deux terminaux séparés, avec l'environnement virtuel activé :

```bash
mlflow ui --port 5000
```
```bash
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
prefect server start
```

- MLflow : http://localhost:5000
- Prefect : http://localhost:4200

Pour arrêter l'application : `Ctrl + C`, puis `docker compose down`.

## Interface

Cinq onglets :

| Onglet | Rôle |
|---|---|
| **Image** | Glisser-déposer, galerie d'images d'exemple, boîtes colorées par classe, barres de score animées, latence client et serveur |
| **Webcam** | Détection en continu avec FPS et latences |
| **Tableau de bord** | Analyses, objets détectés, non-conformités, taux de conformité, détections par classe |
| **Modèle** | Nom, architecture, version, métriques et classes (depuis `/model/metadata`) |
| **MLflow** | Lien vers l'interface MLflow (`http://localhost:5000`) |

Une alerte rouge et un signal sonore se déclenchent à chaque non-conformité détectée. Sur la webcam, une seule
alerte est émise par personne en infraction : l'arrivée d'une autre personne en déclenche une nouvelle.
Tous les événements sont conservés dans l'historique des alertes.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | État du serveur, GPU, modèle chargé |
| GET | `/model/metadata` | Nom, architecture, métriques et classes du modèle |
| POST | `/predict` | Image → détections en JSON (boîtes, classes, scores, latence) |
| POST | `/predict/visualize` | Image → image annotée (JPEG) |
| GET | `/metrics` | Métriques Prometheus (requêtes, erreurs, latence, infractions, mémoire, processeur) |

```bash
curl -X POST http://localhost:8000/predict -F "file=@mon_image.jpg"
```

Erreurs : `400` si le fichier n'est pas une image valide, `503` si le modèle n'est pas chargé (fichier ONNX
absent du dossier `models/`).

## Cycle MLOps

### Versioning : Git et DVC

Les données et les poids ne sont jamais committés dans Git, seulement les petits fichiers `.dvc` (empreinte
et taille). Le pipeline reproductible est décrit dans `dvc.yaml`, ses réglages dans `params.yaml`.

```bash
dvc status          # état des données et du modèle
dvc dag             # schéma du pipeline
dvc repro           # relance les étapes dont les entrées ont changé
```

```
check_data ──► train ──► evaluate
                  └────► export_onnx
```

| Étape | Rôle | Sortie |
|---|---|---|
| `check_data` | Vérifie les splits et l'absence de fuite de données | `reports/pipeline/data_check.json` |
| `train` | Entraîne le modèle choisi dans `params.yaml` | `models/pipeline/best.pt` |
| `evaluate` | Évalue sur le jeu de test et envoie à MLflow | `reports/pipeline/metrics.json` |
| `export_onnx` | Exporte en ONNX | `models/pipeline/best.onnx` |

La préparation des données (filtrage des classes, découpage par scène) n'est pas une étape du pipeline :
`data/processed` est figé par `data/processed.dvc`. Relancer le découpage pourrait changer le jeu de test et
rendre les résultats déjà publiés non comparables.

### Suivi d'expériences : MLflow

Chaque entraînement journalise ses paramètres, ses métriques et ses artefacts dans l'expérience
`safevision-ai`. Registre des modèles `safevision-yolo` :

| Version | Modèle | Statut |
|---|---|---|
| 1 | YOLOv8s (avancé) | **Production** |
| 2 | YOLOv8n (baseline) | Staging |

```bash
python src/models/register_model.py --run-id <RUN_ID>                    # -> Production
python src/models/register_model.py --run-id <RUN_ID> --stage Staging    # -> Staging
```

### Orchestration : Prefect

`src/orchestration/pipeline_flow.py` enchaîne les étapes du pipeline DVC dans un flow Prefect :

```
vérifier MLflow ─► check_data ─► train ─► evaluate ─► export_onnx ─► contrôle qualité
```

| Mécanisme | Effet |
|---|---|
| `retries=3` sur la vérification de MLflow | Trois nouveaux essais, 5 secondes entre chacun |
| `retries=1` sur `train` | Une reprise, après 60 secondes (un entraînement est long) |
| Contrôle qualité | Le flow échoue si le mAP@50 mesuré est sous le seuil (0,5 par défaut) |
| Hook `notify_failure` | Écrit la date et la cause dans `reports/pipeline/failures.log` |
| Arrêt propre | Si le flow est interrompu, l'entraînement lancé par DVC est arrêté aussi |

```bash
python src/orchestration/pipeline_flow.py                  # une exécution
python src/orchestration/pipeline_flow.py --min-map50 0.6  # seuil de qualité
python src/orchestration/pipeline_flow.py --skip-train     # réutilise best.pt existant
python src/orchestration/pipeline_flow.py --serve          # planifie (chaque dimanche à 3 h)
```

Les réglages se changent dans `params.yaml` (par exemple `train.epochs`). Pour un essai rapide, mettre
`epochs: 1` : le contrôle qualité refuse alors le modèle, ce qui montre la gestion d'un échec.

## Monitoring

### Niveau modèle et données

Chaque prédiction ajoute une ligne à `logs/predictions.jsonl` : date, latence, nombre de détections et
d'infractions, confiance moyenne, luminosité, taille de l'image, détections par classe.

**Rapport de dérive (Evidently)** : compare les images reçues à une référence calculée sur 110 images de
validation et de test. Il est lancé dans un environnement séparé, pour ne pas modifier les bibliothèques
partagées avec MLflow et Ultralytics.

```bash
python src/monitoring/build_reference.py                   # référence (venv principal, une fois)

python -m venv venv-monitoring
venv-monitoring\Scripts\activate
pip install -r src/monitoring/requirements-monitoring.txt
python src/monitoring/drift_report.py                      # rapport HTML + drift_summary.json
```

Le verdict est `ok`, `drift` (au moins la moitié des mesures en dérive) ou `insufficient_data` (moins de 20
images dans le journal). Pour la démonstration, `src/monitoring/simulate_traffic.py` envoie des images à l'API :

```bash
python src/monitoring/simulate_traffic.py --mode normal --n 40   # pas de dérive attendue
python src/monitoring/simulate_traffic.py --mode drift --n 40    # images sombres et réduites
```

### Niveau système et performances

La route `/metrics` expose des métriques lues par Prometheus toutes les 5 secondes :

| Métrique | Contenu |
|---|---|
| `safevision_predictions_total` | Images analysées |
| `safevision_detections_total{class_name}` | Objets détectés par classe |
| `safevision_violations_total{class_name}` | Équipements manquants détectés |
| `safevision_inference_seconds` | Durée d'inférence (histogramme, médiane et p95) |
| `safevision_mean_confidence`, `safevision_image_brightness` | Confiance du modèle et luminosité des images |
| `safevision_prediction_errors_total{kind}` | Requêtes en erreur |
| `process_resident_memory_bytes`, `process_cpu_seconds_total` | Mémoire et processeur du serveur |

Le tableau de bord Grafana affiche 12 panneaux. Quatre règles d'alerte sont définies dans
`monitoring/alerts.yml` : modèle non chargé, latence p95 supérieure à 1 seconde, taux d'erreurs élevé, API
injoignable.

## Tests et CI

```bash
cd backend
pytest              # 23 tests : 14 unitaires (mock), 4 d'intégration (vrai modèle ONNX), 5 de monitoring

black --check src backend
flake8 src backend
cd ../frontend && npm run lint
```

Les tests d'intégration nécessitent le fichier `models/safevision_yolov8s_v1.onnx`, absent de la CI.

GitHub Actions exécute automatiquement à chaque push :

- `.github/workflows/ci-tests.yml` : linting et tests du backend, lint et build de l'interface ;
- `.github/workflows/docker-build.yml` : build des images Docker.

**CD et CT** : non intégrés. Les images sont construites par la CI mais pas publiées, et aucun réentraînement
automatique n'est déclenché par la dérive.

## Structure du dépôt

```
safevision-ai/
├── .github/workflows/        # CI : tests/linting et build Docker
├── backend/                  # API FastAPI (app/, tests/, Dockerfile multi-stage)
│   └── app/monitoring.py     # journal des prédictions et métriques Prometheus
├── frontend/                 # Application React (pages/, components/, hooks/, Dockerfile multi-stage)
├── src/
│   ├── data/                 # filtrage, découpage par scène, vérification (dataset.py)
│   ├── models/               # architecture, train, évaluation, export ONNX, quantification, registre
│   ├── orchestration/        # flow Prefect
│   ├── monitoring/           # référence, rapport de dérive, simulation de trafic
│   └── utils/                # visualisation comparative
├── monitoring/               # configuration Prometheus et Grafana
├── data/                     # Données (versionnées avec DVC)
├── models/                   # Modèle ONNX / PyTorch (versionnés avec DVC)
├── reports/                  # Évaluation, quantification, pipeline, monitoring
├── dvc.yaml  params.yaml     # pipeline reproductible et ses réglages
├── docker-compose.yml        # application
└── docker-compose.monitoring.yml   # Prometheus et Grafana
```

## Données

Jeu de données public *Construction Site Safety* (Roboflow Universe), filtré sur 9 classes et découpé par
scène en `train`, `valid` et `test`. Les images extraites d'une même vidéo restent dans un seul split, pour
éviter qu'une scène se retrouve à la fois dans l'entraînement et dans le test : `src/data/dataset.py` le vérifie.

## Limites connues

- **`Gloves`** est quasiment indétectable (rappel 0,07, AP50 0,11 sur le test) : objets petits et peu
  nombreux dans le jeu de données.
- Environ **un tiers** des `NO-Mask` et des `NO-Safety Vest` ne sont pas détectés : l'alerte ne se
  déclenche pas dans ces cas.
- Le jeu de test ne contient que **55 images** (11 masques seulement) : un écart de quelques points est dans
  le bruit statistique.
- La page **Modèle** de l'interface affiche les métriques de validation (mAP@50 de 0,626) ; le test donne 0,657.
- **CD et CT non intégrés** ; pas de Dockerfile d'entraînement, de registry Docker ni de stratégie de rollback.
- Le remote DVC est un **Google Drive privé** : seules les personnes autorisées peuvent faire `dvc pull`.
- La détection de dérive porte sur des mesures calculées (luminosité, taille, confiance...), pas sur les pixels.
- Les alertes par e-mail, la page d'analyse et le réglage des seuils depuis l'interface ne sont pas
  implémentés.

## Auteurs

Projet réalisé dans le cadre du module MLOps et du module Deep Learning Avancé,
5ᵉ année du cycle ingénieur IA & Data Science.

Amena Allah Laabidi

