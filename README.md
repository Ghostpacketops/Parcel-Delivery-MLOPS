# MP074 - Parcel Delivery Days (Nagpur)

**Group:** G128  **Problem:** MP074  **Course:** SCSE3040 MLOps mini project (Bennett University, Batch 13, Faculty: Ravi Pratap)

| Member | Enrolment no. | Role |
|---|---|---|
| Apoorv Gupta | S24CSEU1122 | Data lead (DVC, seven data checks, cleaning) |
| Suhani Nagwani | S24CSEU1123 | Model lead (training, MLflow tracking + registry) |
| Aviral Verma | S24CSEU1095 | Service lead (FastAPI, tests, Docker, CI, Kubernetes, logging) |
| Ansh Pandey | S24CSEU1103 | Ops lead (PSI drift, v2 retrain, promotion rule, holdout) |

## The problem
Nagpur Speed Parcel Hub promises delivery dates that are often wrong. We predict `delivery_days`
(regression, scored by **MAE** in days) from the parcel's distance, weight, hub backlog, pin-code tier,
declared value, transfers, service and destination, and we build the whole MLOps pipeline around it.

## Pipeline at a glance
```
data/raw/*.csv --DVC--> cleaning (src/mp074/cleaning.py) --> train 4 models + MLflow (sqlite) --> registry v1 @champion
                                                                   |
 later.csv --> PSI drift + MAE per destination --> retrain v2 --> promotion rule (>=12% better?) --> holdout predictions
                                                                   |
                          models/model.joblib --> FastAPI /predict + /health --> Docker (mp074-api:1.0) --> Kubernetes
```

## Repository layout
```
params.yaml              all settings (paths, models, split, promotion rule) - read by the code
src/mp074/               config, findings, data_checks, cleaning, features, train, monitor, logging_utils
scripts/                 run_data_checks.py, update_readme.py
app/main.py              FastAPI service (POST /predict, GET /health) - client rules live in the pydantic schema
tests/                   pytest tests (no CSV needed, a TestClient test included)
data/raw/*.dvc           DVC pointers (the CSVs themselves are not in git); holdout_features.csv is committed
mlflow.db                MLflow tracking + model registry (sqlite)
models/                  model.joblib (champion served by the API), v1_model.joblib, v1_meta.json
reports/                 findings.yaml (the form), data_checks_evidence.json, monitoring_report.json
predictions/             holdout_predictions.csv  (record_id,prediction)
Dockerfile, k8s/, .github/workflows/ci.yml
```

## How to reproduce (Python 3.12 recommended)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt -r requirements-dev.txt
# put the ORIGINAL train.csv / later.csv / holdout_features.csv in data/raw/  (never open them in Excel)
export PYTHONPATH=src:.
python scripts/run_data_checks.py      # seven data checks -> reports/findings.yaml
python -m mp074.train                  # 4 MLflow runs, registers v1, alias champion
python -m mp074.monitor                # PSI, MAE per group, v2, promotion rule, holdout predictions
pytest -q
uvicorn app.main:app --port 8000       # then POST /predict
docker build -t mp074-api:1.0 . && docker run -p 8000:8000 mp074-api:1.0
```

## Data problems found (details in `reports/findings.yaml`)
Leaking column, sentinel value and spelling variants are present; unit mix-up, duplicate rows,
stuck sensor and target typos were checked in code and are absent. Evidence: `reports/data_checks_evidence.json`.

## Results
<!-- RESULTS:START -->
(filled in automatically by `scripts/update_readme.py` after the monitoring step)
<!-- RESULTS:END -->
