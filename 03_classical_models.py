"""
03_classical_models.py — Classical Baseline Models
====================================================
Trains and evaluates three classical ML models:
  1. Random Forest (100 estimators)
  2. SVM with RBF kernel
  3. Deep Neural Network (PyTorch)

Usage:
    python 03_classical_models.py
"""

import os, sys, time, json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import label_binarize
import joblib

from utils import (
    load_processed_data, load_feature_names,
    calculate_metrics, save_metrics, print_metrics,
    MODELS_DIR, RESULTS_DIR, PLOTS_DIR, RANDOM_SEED
)

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
#  1. RANDOM FOREST
# ══════════════════════════════════════════════════════════════

def train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, feature_names):
    print("\n" + "─"*50)
    print("  🌳 RANDOM FOREST")
    print("─"*50)

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    start = time.time()
    rf.fit(X_train, y_train)
    train_time = time.time() - start
    print(f"  Training time: {train_time:.2f}s")

    # Validation
    val_pred = rf.predict(X_val)
    val_prob = rf.predict_proba(X_val)[:, 1]
    val_metrics = calculate_metrics(y_val, val_pred, val_prob)
    print(f"  Validation Accuracy: {val_metrics['accuracy']:.4f}")

    # Test
    start = time.time()
    test_pred = rf.predict(X_test)
    inference_time = time.time() - start
    test_prob = rf.predict_proba(X_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_pred, test_prob)
    test_metrics["train_time"] = round(train_time, 4)
    test_metrics["inference_time"] = round(inference_time, 6)
    test_metrics["inference_per_sample"] = round(inference_time / len(X_test), 8)

    print_metrics(test_metrics, "Random Forest")
    save_metrics(test_metrics, "random_forest")

    # Feature importance
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(feature_names)), importances[indices], color="#3498db", edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest — Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "rf_feature_importance.png"), dpi=150)
    plt.close()

    # Save predictions
    np.savez(os.path.join(RESULTS_DIR, "rf_predictions.npz"),
             y_pred=test_pred, y_prob=test_prob)

    # Save model
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.pkl"))
    print("  ✓ Model saved")

    return test_metrics


# ══════════════════════════════════════════════════════════════
#  2. SVM (RBF Kernel)
# ══════════════════════════════════════════════════════════════

def train_svm(X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n" + "─"*50)
    print("  ⚙️  SVM (RBF Kernel)")
    print("─"*50)

    # SVM on large datasets is slow — subsample for training
    MAX_SAMPLES = 10000
    if len(X_train) > MAX_SAMPLES:
        print(f"  Subsampling train set: {len(X_train):,} → {MAX_SAMPLES:,}")
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_train), MAX_SAMPLES, replace=False)
        X_tr, y_tr = X_train[idx], y_train[idx]
    else:
        X_tr, y_tr = X_train, y_train

    svm = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,     # enable predict_proba
        random_state=RANDOM_SEED
    )

    start = time.time()
    svm.fit(X_tr, y_tr)
    train_time = time.time() - start
    print(f"  Training time: {train_time:.2f}s")

    # Validation
    val_pred = svm.predict(X_val)
    val_prob = svm.predict_proba(X_val)[:, 1]
    val_metrics = calculate_metrics(y_val, val_pred, val_prob)
    print(f"  Validation Accuracy: {val_metrics['accuracy']:.4f}")

    # Test
    start = time.time()
    test_pred = svm.predict(X_test)
    inference_time = time.time() - start
    test_prob = svm.predict_proba(X_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_pred, test_prob)
    test_metrics["train_time"] = round(train_time, 4)
    test_metrics["inference_time"] = round(inference_time, 6)
    test_metrics["inference_per_sample"] = round(inference_time / len(X_test), 8)

    print_metrics(test_metrics, "SVM (RBF)")
    save_metrics(test_metrics, "svm")

    # Save predictions
    np.savez(os.path.join(RESULTS_DIR, "svm_predictions.npz"),
             y_pred=test_pred, y_prob=test_prob)

    # Save model
    joblib.dump(svm, os.path.join(MODELS_DIR, "svm.pkl"))
    print("  ✓ Model saved")

    return test_metrics


# ══════════════════════════════════════════════════════════════
#  3. DEEP NEURAL NETWORK (PyTorch)
# ══════════════════════════════════════════════════════════════

def train_dnn(X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n" + "─"*50)
    print("  🧠 DEEP NEURAL NETWORK (PyTorch)")
    print("─"*50)

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("  ❌ PyTorch not installed. Skipping DNN.")
        print("     pip install torch")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # --- Model Architecture ---
    class DDoSNet(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),

                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.3),

                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(0.2),

                nn.Linear(32, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    # --- Data Loaders ---
    def make_loader(X, y, batch_size=256, shuffle=False):
        ds = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y.astype(np.float32))
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader   = make_loader(X_val, y_val)
    test_loader  = make_loader(X_test, y_test)

    # --- Training ---
    model = DDoSNet(X_train.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    EPOCHS = 50
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(xb)
            correct += ((out > 0.5).float() == yb).sum().item()
            total += len(xb)

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item() * len(xb)
                val_correct += ((out > 0.5).float() == yb).sum().item()
                val_total += len(xb)

        val_loss /= val_total
        val_acc = val_correct / val_total
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>3}/{EPOCHS}  "
                  f"Loss: {train_loss:.4f}/{val_loss:.4f}  "
                  f"Acc: {train_acc:.4f}/{val_acc:.4f}")

    train_time = time.time() - start
    print(f"  Training time: {train_time:.2f}s")

    # --- Training Curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train", color="#3498db")
    ax1.plot(history["val_loss"],   label="Val",   color="#e74c3c")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("DNN Training Loss", fontweight="bold")
    ax1.legend()

    ax2.plot(history["train_acc"], label="Train", color="#3498db")
    ax2.plot(history["val_acc"],   label="Val",   color="#e74c3c")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("DNN Training Accuracy", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "dnn_training_curves.png"), dpi=150)
    plt.close()

    # --- Test Evaluation ---
    model.eval()
    all_preds, all_probs = [], []
    start = time.time()
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb)
            all_probs.append(out.cpu().numpy())
            all_preds.append((out > 0.5).float().cpu().numpy())

    inference_time = time.time() - start
    test_prob = np.concatenate(all_probs)
    test_pred = np.concatenate(all_preds).astype(int)

    test_metrics = calculate_metrics(y_test, test_pred, test_prob)
    test_metrics["train_time"] = round(train_time, 4)
    test_metrics["inference_time"] = round(inference_time, 6)
    test_metrics["inference_per_sample"] = round(inference_time / len(X_test), 8)
    test_metrics["history"] = history

    print_metrics(test_metrics, "Deep Neural Network")
    save_metrics(test_metrics, "dnn")

    # Save predictions
    np.savez(os.path.join(RESULTS_DIR, "dnn_predictions.npz"),
             y_pred=test_pred, y_prob=test_prob)

    # Save model
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "dnn.pth"))
    print("  ✓ Model saved")

    return test_metrics


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  PHASE 4 — CLASSICAL BASELINE MODELS")
    print("=" * 60)

    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    feature_names = load_feature_names()

    print(f"\n  Dataset: Train={X_train.shape[0]:,}  Val={X_val.shape[0]:,}  "
          f"Test={X_test.shape[0]:,}  Features={X_train.shape[1]}")

    results = {}

    # 1. Random Forest
    results["Random Forest"] = train_random_forest(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names)

    # 2. SVM
    results["SVM"] = train_svm(
        X_train, y_train, X_val, y_val, X_test, y_test)

    # 3. DNN
    dnn_result = train_dnn(
        X_train, y_train, X_val, y_val, X_test, y_test)
    if dnn_result:
        results["DNN"] = dnn_result

    # Summary Table
    print("\n" + "=" * 70)
    print("  CLASSICAL MODELS — SUMMARY")
    print("=" * 70)
    print(f"  {'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
    print("  " + "─"*60)
    for name, m in results.items():
        print(f"  {name:<20} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>10.4f} {m.get('auc', 0):>10.4f}")
    print("=" * 70)

    print("\n  ✅ All classical models trained and evaluated.")


if __name__ == "__main__":
    main()
