"""
Train multiple classifiers and save the best one + the scaler + metrics.
Run: python train_models.py
"""
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report,
)

DATA_PATH = "data/internship_data.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df[["CGPA", "Skills", "Projects", "Communication"]].values
y = (df["Status"] == "Selected").astype(int).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7),
}

results = {}
trained = {}
for name, m in models.items():
    m.fit(X_train_s, y_train)
    pred = m.predict(X_test_s)
    proba = m.predict_proba(X_test_s)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    results[name] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "report": classification_report(y_test, pred, target_names=["Not Selected", "Selected"]),
    }
    trained[name] = m
    print(f"{name:20s}  acc={results[name]['accuracy']:.3f}  f1={results[name]['f1']:.3f}  auc={results[name]['roc_auc']:.3f}")

best_name = max(results, key=lambda k: results[k]["f1"])
print(f"\nBest model: {best_name}")

joblib.dump(trained[best_name], os.path.join(MODELS_DIR, "best_model.joblib"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=2)

print("Saved best model, scaler, and metrics to ./models/")
