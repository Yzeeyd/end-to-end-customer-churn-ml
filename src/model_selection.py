"""
Model selection for the churn model.

This is the script version of the experiments I first ran in notebooks
(github.com/Yzeeyd/IBM-Telco-Customer-Churn-Prediction):

1. Tune four models with GridSearchCV (10-fold, scored on F1).
2. Pick the model with the best cross-validated F1.
3. Get out-of-fold probabilities for that model on the training set
   and sweep decision thresholds from 0.20 to 0.80.
4. Choose the threshold: among the 10 thresholds with the best F1,
   take the one with the highest recall (missing a churner costs more
   than a false alarm).
5. Evaluate once on the held-out test set and save everything to
   reports/model_selection.json.

The test set is only used in step 5.

Run:
    pip install -r requirements-train.txt
    python -m src.model_selection
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, COL_DROP, FILE_PATH, NUMERICAL, TARGET
from src.data import CleanData


REPORT_PATH = "reports/model_selection.json"
CV_FOLDS = 10
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), NUMERICAL),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def build_candidates(pos_weight: float) -> list:
    """Models and the grids searched for each one."""

    # Imported here so the rest of the module (and its tests)
    # don't need xgboost installed.
    from xgboost import XGBClassifier

    return [
        (
            "Random Forest",
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        (
            "Logistic Regression",
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            {
                "model__C": [0.1, 1, 10],
                "model__penalty": ["l1", "l2"],
                "model__solver": ["liblinear"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "XGBoost",
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__scale_pos_weight": [1, pos_weight],
            },
        ),
    ]


def threshold_table(y_true, probs, start=0.20, stop=0.80, step=0.01) -> pd.DataFrame:
    """Precision / recall / F1 for each threshold."""

    rows = []
    for threshold in np.arange(start, stop + step / 2, step):
        y_pred = (probs >= threshold).astype(int)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred),
                "f1": f1_score(y_true, y_pred),
            }
        )
    return pd.DataFrame(rows)


def select_threshold(table: pd.DataFrame, top_n: int = 10) -> float:
    """Highest-recall threshold among the top_n thresholds by F1."""

    best_f1 = table.nlargest(top_n, "f1")
    return float(best_f1.sort_values("recall", ascending=False).iloc[0]["threshold"])


def evaluate_on_test(y_true, probs, threshold: float) -> dict:
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, probs),
        "pr_auc": average_precision_score(y_true, probs),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    X, y = CleanData(FILE_PATH, COL_DROP, NUMERICAL, TARGET)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # 1-2. Tune each model and compare on CV F1
    comparison = []
    best = None

    for name, model, grid in build_candidates(pos_weight):
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        search = GridSearchCV(pipeline, grid, cv=CV_FOLDS, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)

        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        comparison.append({"model": name, "cv_f1": search.best_score_, "best_params": params})
        print(f"{name:<20} CV F1 = {search.best_score_:.4f}  {params}")

        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)

    best_name, best_search = best
    print(f"\nBest model: {best_name}")

    # 3-4. Threshold from out-of-fold probabilities (training data only)
    oof_probs = cross_val_predict(
        best_search.best_estimator_,
        X_train,
        y_train,
        cv=CV_FOLDS,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    table = threshold_table(y_train, oof_probs)
    threshold = select_threshold(table)
    print(f"Chosen threshold: {threshold:.2f}")

    # 5. Final check on the untouched test set
    test_probs = best_search.best_estimator_.predict_proba(X_test)[:, 1]
    results = evaluate_on_test(y_test, test_probs, threshold)

    print("\nTest set")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:<10} {value:.4f}")
    print(f"  {results['confusion_matrix']}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "cv_folds": CV_FOLDS,
        "comparison": sorted(comparison, key=lambda r: r["cv_f1"], reverse=True),
        "best_model": best_name,
        "threshold_selection": {
            "rule": "highest recall among the 10 thresholds with the best out-of-fold F1",
            "chosen": threshold,
            "top_by_f1": table.nlargest(10, "f1").round(4).to_dict(orient="records"),
        },
        "test": results,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=float)

    print(f"\nSaved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
