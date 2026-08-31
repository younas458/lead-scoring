"""
train_model.py
---------------
Trains the ML baseline: a RandomForestClassifier that predicts P(qualified)
from structured lead fields (company size, budget, title seniority, urgency,
engagement metrics). This is the quantitative half of the hybrid model --
the LLM (llm_assessment.py) handles the qualitative half (free-text intent).

Run:
    python train_model.py
Output:
    models/lead_model.joblib   (trained pipeline)
    models/eval_report.json    (metrics, used by evaluate.py / app.py)
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from preprocessing import load_and_clean, FEATURE_COLUMNS

RANDOM_STATE = 42


def train():
    df = load_and_clean("data/leads.csv")
    X = df[FEATURE_COLUMNS]
    y = df["qualified"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_importances": dict(sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_.round(4).tolist()),
            key=lambda kv: -kv[1]
        )),
    }

    print(classification_report(y_test, y_pred, target_names=["Not Qualified", "Qualified"]))
    print("ROC-AUC:", metrics["roc_auc"])

    joblib.dump(model, "models/lead_model.joblib")
    with open("models/eval_report.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved models/lead_model.joblib and models/eval_report.json")
    return model, metrics


if __name__ == "__main__":
    train()
