"""
08_multiclass_models.py — Multi-Class Attack Classification
=============================================================
Trains all 5 models on the 7-class CICIDS2017 dataset:
  0 BENIGN | 1 DDoS | 2 DoS | 3 PortScan | 4 BruteForce
  5 WebAttack | 6 Other

Models:
  1. Random Forest (multiclass, native)
  2. SVM (OvR multiclass)
  3. Deep NN (PyTorch, softmax output)
  4. VQC (binary: BENIGN vs ANY attack, then attack type breakdown)
  5. Hybrid v2 (TorchConnector, binary first then multi-label)

Note: For quantum models, we do binary (BENIGN vs ATTACK) due to
qubit constraints. Multi-class DDoS type is done purely classically.

Usage:
    python 08_multiclass_models.py
"""

import os, sys, json, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils import (
    MODELS_DIR, RESULTS_DIR, PLOTS_DIR, RANDOM_SEED, DATA_DIR
)

warnings.filterwarnings("ignore")
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

CLASS_NAMES = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Other"]
COLORS = ["#2ecc71","#e74c3c","#e67e22","#3498db","#9b59b6","#f39c12","#1abc9c"]


# ─── Load multi-class data ────────────────────────────────────

def load_multiclass_data():
    path = os.path.join(DATA_DIR, "multiclass_data.npz")
    if not os.path.exists(path):
        print("ERROR: multiclass_data.npz not found.")
        print("       Run 01b_multiclass_preprocessing.py first.")
        sys.exit(1)
    d = np.load(path)
    return d["X_train"], d["y_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]


# ─── Shared metrics helper ───────────────────────────────────

def mc_metrics(y_true, y_pred, model_name):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}")
    print("\n" + classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    return {"accuracy": round(acc,5), "precision": round(prec,5),
            "recall": round(rec,5), "f1": round(f1,5)}


def plot_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(CLASS_NAMES))))
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_pct, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname), dpi=150)
    plt.close()


# ══════════════════════════════════════════════════════════════
#  1. RANDOM FOREST
# ══════════════════════════════════════════════════════════════

def run_random_forest(X_train, y_train, X_test, y_test):
    print("\n" + "─"*55)
    print("  🌳  RANDOM FOREST — Multi-Class")
    print("─"*55)

    rf = RandomForestClassifier(
        n_estimators=150, max_depth=25,
        min_samples_split=5, min_samples_leaf=2,
        random_state=RANDOM_SEED, n_jobs=-1
    )
    t0 = time.time()
    rf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = rf.predict(X_test)
    metrics = mc_metrics(y_test, y_pred, "Random Forest")
    metrics["train_time"] = round(train_time, 2)

    plot_confusion(y_test, y_pred, "Random Forest — Multi-Class Confusion",
                   "mc_rf_confusion.png")
    joblib.dump(rf, os.path.join(MODELS_DIR, "mc_random_forest.pkl"))

    with open(os.path.join(RESULTS_DIR, "mc_rf_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


# ══════════════════════════════════════════════════════════════
#  2. SVM  (subsample for speed)
# ══════════════════════════════════════════════════════════════

def run_svm(X_train, y_train, X_test, y_test):
    print("\n" + "─"*55)
    print("  ⚙️   SVM — Multi-Class (OvR)")
    print("─"*55)

    MAX = 15_000
    if len(X_train) > MAX:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_train), MAX, replace=False)
        X_tr, y_tr = X_train[idx], y_train[idx]
        print(f"  Subsampled: {len(X_train):,} → {MAX:,}")
    else:
        X_tr, y_tr = X_train, y_train

    svm = SVC(kernel="rbf", C=10, gamma="scale",
              decision_function_shape="ovr", random_state=RANDOM_SEED)
    t0 = time.time()
    svm.fit(X_tr, y_tr)
    train_time = time.time() - t0

    y_pred = svm.predict(X_test)
    metrics = mc_metrics(y_test, y_pred, "SVM")
    metrics["train_time"] = round(train_time, 2)

    plot_confusion(y_test, y_pred, "SVM — Multi-Class Confusion",
                   "mc_svm_confusion.png")
    joblib.dump(svm, os.path.join(MODELS_DIR, "mc_svm.pkl"))

    with open(os.path.join(RESULTS_DIR, "mc_svm_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


# ══════════════════════════════════════════════════════════════
#  3. DEEP NEURAL NETWORK
# ══════════════════════════════════════════════════════════════

def run_dnn(X_train, y_train, X_val, y_val, X_test, y_test, n_classes):
    print("\n" + "─"*55)
    print("  🧠  DEEP NEURAL NETWORK — Multi-Class")
    print("─"*55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]

    class MultiDDoSNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 128),       nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, n_classes)
            )
        def forward(self, x):
            return self.net(x)

    def make_loader(X, y, shuffle=False):
        ds = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y.astype(np.int64)))
        return DataLoader(ds, batch_size=512, shuffle=shuffle)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader   = make_loader(X_val, y_val)
    test_loader  = make_loader(X_test, y_test)

    model = MultiDDoSNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    EPOCHS = 60
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        tl, tc, tt = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(xb)
            tc += (out.argmax(1) == yb).sum().item()
            tt += len(xb)

        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vl += criterion(out, yb).item() * len(xb)
                vc += (out.argmax(1) == yb).sum().item()
                vt += len(xb)

        tl /= tt; vl /= vt
        ta = tc/tt; va = vc/vt
        scheduler.step(vl)
        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_acc"].append(ta);  history["val_acc"].append(va)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>3}/{EPOCHS}  "
                  f"Loss: {tl:.4f}/{vl:.4f}  Acc: {ta:.4f}/{va:.4f}")

    train_time = time.time() - t0

    # Evaluate
    model.eval()
    all_preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            out = model(xb.to(device))
            all_preds.append(out.argmax(1).cpu().numpy())
    y_pred = np.concatenate(all_preds)

    metrics = mc_metrics(y_test, y_pred, "Deep NN")
    metrics["train_time"] = round(train_time, 2)

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_loss"], label="Train", color="#3498db", linewidth=2)
    ax1.plot(history["val_loss"],   label="Val",   color="#e74c3c", linewidth=2)
    ax1.set_title("Multi-Class DNN — Loss", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history["train_acc"], label="Train", color="#3498db", linewidth=2)
    ax2.plot(history["val_acc"],   label="Val",   color="#e74c3c", linewidth=2)
    ax2.set_title("Multi-Class DNN — Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mc_dnn_training_curves.png"), dpi=150)
    plt.close()

    plot_confusion(y_test, y_pred, "Deep NN — Multi-Class Confusion", "mc_dnn_confusion.png")
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "mc_dnn.pth"))

    with open(os.path.join(RESULTS_DIR, "mc_dnn_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


# ══════════════════════════════════════════════════════════════
#  4. SUMMARY COMPARISON CHART
# ══════════════════════════════════════════════════════════════

def plot_comparison(results):
    models  = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1"]

    x = np.arange(len(metrics))
    width = 0.2
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (model, m) in enumerate(results.items()):
        vals = [m[k] for k in metrics]
        color = COLORS[i % len(COLORS)]
        bars = ax.bar(x + i * width - width, vals, width, label=model,
                      color=color, alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_xticks(x + (len(results)-1) * width / 2 - width)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Multi-Class Classification — All Models Comparison",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mc_model_comparison.png"), dpi=150)
    plt.close()
    print(f"\n  ✓ Comparison chart saved")


def plot_class_breakdown(results):
    """Accuracy per class per model bar chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    for i, (name, _) in enumerate(results.items()):
        # placeholder — replace with per-class metrics if stored
        pass
    # Simple F1 comparison table
    models = list(results.keys())
    f1s = [results[m]["f1"] for m in models]
    bars = ax.barh(models, f1s, color=COLORS[:len(models)], edgecolor="white", alpha=0.85)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=10)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Weighted F1 Score", fontsize=12)
    ax.set_title("Multi-Class F1 Score Comparison", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_facecolor("#f8f9fa")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "mc_f1_comparison.png"), dpi=150)
    plt.close()


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  PHASE 10 — MULTI-CLASS ATTACK CLASSIFICATION")
    print("=" * 60)

    X_train, y_train, X_val, y_val, X_test, y_test = load_multiclass_data()
    n_classes = len(CLASS_NAMES)

    print(f"\n  Dataset: Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,}")
    print(f"  Classes: {n_classes}  Features: {X_train.shape[1]}")
    print(f"\n  Class counts in test set:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    [{i}] {name:<12}: {(y_test==i).sum():>6,}")

    results = {}

    results["Random Forest"] = run_random_forest(X_train, y_train, X_test, y_test)
    results["SVM (OvR)"]    = run_svm(X_train, y_train, X_test, y_test)
    results["Deep NN"]      = run_dnn(X_train, y_train, X_val, y_val, X_test, y_test, n_classes)

    # ── Summary Table ──
    print("\n" + "=" * 72)
    print("  MULTI-CLASS RESULTS SUMMARY")
    print("=" * 72)
    print(f"  {'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("  " + "─"*60)
    for name, m in results.items():
        print(f"  {name:<20} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>10.4f}")
    print("=" * 72)

    plot_comparison(results)
    plot_class_breakdown(results)

    # Save combined CSV
    import csv
    csv_path = os.path.join(RESULTS_DIR, "mc_model_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Model","accuracy","precision","recall","f1","train_time"])
        w.writeheader()
        for name, m in results.items():
            row = {"Model": name}
            row.update({k: m.get(k, "") for k in ["accuracy","precision","recall","f1","train_time"]})
            w.writerow(row)
    print(f"\n  ✓ CSV saved → {csv_path}")
    print("\n  ✅ Multi-class evaluation complete!")


if __name__ == "__main__":
    main()
