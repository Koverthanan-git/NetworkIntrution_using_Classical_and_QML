"""
utils.py — Shared constants, paths, and helper functions
for the DDoS Detection Comparative Study.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

# ─── Paths ───────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

for _d in [DATA_DIR, MODELS_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─── Reproducibility ────────────────────────────────────────
RANDOM_SEED = 42

# ─── 23 Selected Features (CICIDS2017 – DDoS relevant) ──────
SELECTED_FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd PSH Flags",
    "Average Packet Size",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]

# Labels we keep from the dataset
DDOS_LABELS = ["DDoS"]          # attack class
BENIGN_LABEL = "BENIGN"         # normal class


# ─── Data helpers ────────────────────────────────────────────

def load_processed_data():
    """Load the preprocessed train / val / test splits from .npz."""
    path = os.path.join(DATA_DIR, "processed_data.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at {path}.\n"
            "Run 01_preprocessing.py first."
        )
    d = np.load(path)
    return (
        d["X_train"], d["y_train"],
        d["X_val"],   d["y_val"],
        d["X_test"],  d["y_test"],
    )


def load_feature_names():
    """Return the ordered list of feature names actually used."""
    path = os.path.join(DATA_DIR, "feature_names.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return SELECTED_FEATURES


# ─── Metric helpers ──────────────────────────────────────────

def calculate_metrics(y_true, y_pred, y_prob=None):
    """Return a dict with accuracy, precision, recall, F1, and optionally AUC."""
    metrics = {
        "accuracy":  round(accuracy_score(y_true, y_pred), 5),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 5),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 5),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 5),
    }
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics["auc"] = round(auc(fpr, tpr), 5)
        metrics["fpr"] = fpr.tolist()
        metrics["tpr"] = tpr.tolist()
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def save_metrics(metrics: dict, model_name: str):
    """Save metrics dict as JSON in results/."""
    path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved → {path}")


def print_metrics(metrics: dict, model_name: str):
    """Pretty-print model evaluation metrics."""
    print(f"\n{'═'*50}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'═'*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1 Score  : {metrics['f1']:.4f}")
    if "auc" in metrics:
        print(f"  AUC       : {metrics['auc']:.4f}")
    cm = np.array(metrics["confusion_matrix"])
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0,0]:>6}  FP={cm[0,1]:>6}")
    print(f"    FN={cm[1,0]:>6}  TP={cm[1,1]:>6}")
    print(f"{'═'*50}\n")
