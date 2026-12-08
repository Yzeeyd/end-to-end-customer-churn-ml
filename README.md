# End-to-End Customer Churn Prediction

Predicts whether a telecom customer is likely to leave, and serves the model behind a FastAPI endpoint with a small Gradio UI. Trained on the IBM Telco Customer Churn dataset (7,043 customers, about 26.5% churned).

**Demo (AWS Lambda):**
- UI: https://cfglgiwl5xr6rr2dx7h26ibf4q0gvtau.lambda-url.us-east-1.on.aws/ui/
- API docs: https://cfglgiwl5xr6rr2dx7h26ibf4q0gvtau.lambda-url.us-east-1.on.aws/docs

The first request after a while can take a few minutes (Lambda cold start).

---

## Results

Held-out test set (20%, stratified, 1,409 customers), tuned Random Forest, decision threshold 0.46:

| ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0.852 | 0.662 | 0.759 | 0.533 | 0.626 | 0.759 |

Confusion matrix: 284 churners caught, 90 missed, 249 false alarms, 786 correctly left alone.

So the model finds about 3 out of 4 customers who are going to churn, and roughly half of the customers it flags actually churn. I accepted the lower precision on purpose: missing a churner is usually more expensive than offering a retention deal to someone who would have stayed.

The full output is in [`reports/model_selection.json`](reports/model_selection.json).

---

## How the model was chosen

Everything below uses the training split only; the test set is touched once at the end. Code: [`src/model_selection.py`](src/model_selection.py) (originally explored in notebooks in [IBM-Telco-Customer-Churn-Prediction](https://github.com/Yzeeyd/IBM-Telco-Customer-Churn-Prediction)).

**1. Compare four models.** Each one is tuned with `GridSearchCV` (10-fold, scored on F1 because the classes are imbalanced):

| Model | Best CV F1 |
|---|---:|
| Random Forest | 0.648 |
| Logistic Regression | 0.643 |
| XGBoost | 0.639 |
| Gradient Boosting | 0.608 |

Random Forest won, with `n_estimators=200, max_depth=10, min_samples_split=5, min_samples_leaf=2, class_weight="balanced_subsample"`. The margin over Logistic Regression is small, so a simpler model would also be a reasonable choice.

**2. Pick the threshold.** I took out-of-fold probabilities for the training set (`cross_val_predict`, 10 folds) and swept thresholds from 0.20 to 0.80. Out-of-fold F1 barely moves between 0.46 and 0.57 (0.645 to 0.648), so the threshold is mostly a recall/precision trade-off. From the 10 thresholds with the best F1 I chose the one with the highest recall, 0.46.

**3. Package it.** The preprocessing (`StandardScaler` + `OneHotEncoder`), the model and the threshold are saved together in `models/churn_model.joblib`, so the API can't apply a different threshold or preprocessing by mistake.

```bash
pip install -r requirements-train.txt    # adds xgboost
python -m src.model_selection             # full comparison, ~5 min on 2 CPUs
python -m src.training                    # retrain the final model and save the artifact
```

`scikit-learn` is pinned to the version that saved the artifact, since pickled models aren't guaranteed to load across versions.

---

## API

```http
POST /predict
```

The request body is validated with Pydantic (types, allowed values, non-negative numbers). Response:

```json
{"churn_probability": 0.90, "prediction": 1, "label": "Churn"}
```

Also: `GET /health`, Swagger at `/docs`, Gradio UI at `/ui`.

Run locally:

```bash
pip install -r requirements.txt
python -m uvicorn src.api:app --reload
```

or with Docker:

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

---

## CI and deployment

GitHub Actions (`.github/workflows/ci.yml`):

- on pushes and PRs to `main`: install dependencies and run `pytest`
- on pull requests: build the Docker image (no push)
- on push to `main`: build once and push the image to GitHub Container Registry and Amazon ECR (AWS login through GitHub OIDC, no stored keys), tagged `latest` and `sha-<commit>`

The Lambda function runs the ECR image through the AWS Lambda Web Adapter (`Dockerfile.lambda`). Updating the function to a new image is still a manual step.

`k8s/` has Kubernetes manifests (namespace, Deployment with readiness/liveness probes on `/health`, ClusterIP Service, Kustomize) for running the GHCR image on a cluster.

---

## Project layout

```text
src/
  config.py            columns, paths, threshold
  data.py              loading and cleaning
  model_selection.py   model comparison + threshold selection
  training.py          trains and saves the final model
  inference.py         loads the artifact and predicts
  schemas.py           Pydantic request model
  api.py               FastAPI app
  ui.py                Gradio UI
test/                  API and model-selection tests
reports/               model selection output
models/                churn_model.joblib
k8s/                   Kubernetes manifests
Dockerfile             local / Kubernetes image
Dockerfile.lambda      Lambda image (Lambda Web Adapter)
```

---

## Limitations

- Precision is about 0.53, so half of the flagged customers are false alarms. Whether 0.46 is the right threshold depends on the real cost of a retention offer vs. a lost customer, which this dataset doesn't include.
- One public dataset, one random split; no monitoring of data drift after deployment.
- The XGBoost CV score is slightly different from the original notebook run (0.639 vs 0.643), most likely because of a different xgboost version. The ranking of the models doesn't change.
