"""
05b_hybrid_torchconnector.py — Fixed Hybrid Model using TorchConnector
=======================================================================
Uses qiskit-machine-learning's TorchConnector + EstimatorQNN.

Key optimizations vs SamplerQNN:
  - EstimatorQNN outputs a single expectation value (<Z>) directly —
    no parity interpretation needed, far fewer circuit evaluations.
  - 4 qubits  (was 8): 4 params × 2 shifts × batch = manageable
  - Batch size 8  (was 64): critical for quantum simulation speed
  - Train set 300 (was 2000): still meaningful for demo/research
  - 20 epochs  (was 40): finishes in ~10-15 minutes

Architecture:
  Input (23 features)
  → Classical: Linear(23, 16) + BatchNorm + ReLU + Dropout
  → Classical: Linear(16, 4)  + Tanh      [→ 4 qubit inputs]
  → [QUANTUM: EstimatorQNN, 4 qubits, 1 rep, outputs <Z₀>]
  → Classical: Linear(1, 8)   + ReLU
  → Classical: Linear(8, 1)   + Sigmoid

Usage:
    python 05b_hybrid_torchconnector.py
"""

import os, sys, time, json, warnings
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

from utils import (
    load_processed_data,
    calculate_metrics, save_metrics, print_metrics,
    MODELS_DIR, RESULTS_DIR, PLOTS_DIR, RANDOM_SEED
)

warnings.filterwarnings("ignore")
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─── Config (tuned for reasonable runtime) ───────────────────
N_QUBITS   = 4      # 4 qubits → only 4×(1+1)=8 quantum params
N_REPS     = 1      # 1 variational layer
TRAIN_SIZE = 300    # small subset — quantum sim is the bottleneck
TEST_SIZE  = 150
EPOCHS     = 20     # ~10-15 min total
LR         = 5e-3
BATCH_SIZE = 8      # MUST be small for quantum backprop speed


# ══════════════════════════════════════════════════════════════
#  1. Quantum Circuit (no measurements — EstimatorQNN handles it)
# ══════════════════════════════════════════════════════════════

def build_estimator_circuit(n_qubits, n_reps):
    """
    Purely parametric circuit for EstimatorQNN.
    No measure gates — the estimator measures <Z₀> itself.
    """
    n_weights = n_qubits * (n_reps + 1)
    input_params  = ParameterVector("x", n_qubits)
    weight_params = ParameterVector("θ", n_weights)

    qc = QuantumCircuit(n_qubits)

    # Angle encoding layer
    for i in range(n_qubits):
        qc.h(i)
        qc.ry(input_params[i], i)

    # Variational + entanglement layers
    idx = 0
    for _ in range(n_reps):
        for i in range(n_qubits):
            qc.ry(weight_params[idx], i)
            idx += 1
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)

    # Final rotation layer
    for i in range(n_qubits):
        qc.ry(weight_params[idx], i)
        idx += 1

    return qc, input_params, weight_params


# ══════════════════════════════════════════════════════════════
#  2. Hybrid Network (EstimatorQNN outputs a single scalar)
# ══════════════════════════════════════════════════════════════

class HybridNet(nn.Module):
    def __init__(self, input_dim, quantum_layer):
        super().__init__()

        # Classical pre-processor: 23 → 4
        self.pre = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, N_QUBITS),
            nn.Tanh(),          # output: (-1, 1) → scale to (-π, π)
        )

        # Quantum layer (TorchConnector wraps EstimatorQNN)
        # input shape:  (batch, N_QUBITS)
        # output shape: (batch, 1)  ← <Z₀> expectation value in [-1,+1]
        self.quantum = quantum_layer

        # Classical post-processor: 1 → 1
        self.post = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Classical encoding
        x = self.pre(x)
        x = x * np.pi             # Tanh(-1,1) × π → (-π, π) angle range

        # Quantum expectation value: (batch, N_QUBITS) → (batch, 1)
        q_out = self.quantum(x)   # shape: (batch, 1)

        # Classical decoding
        return self.post(q_out).squeeze(-1)


# ══════════════════════════════════════════════════════════════
#  3. Training Loop
# ══════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs, lr):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}

    for epoch in range(epochs):
        t0 = time.time()

        # ── Train ──
        model.train()
        tl, tc, tt = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(xb)
            tc += ((out > 0.5).float() == yb).sum().item()
            tt += len(xb)
        scheduler.step()
        train_loss = tl / tt
        train_acc  = tc / tt

        # ── Validate (no grad — fast) ──
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb)
                vl += criterion(out, yb).item() * len(xb)
                vc += ((out > 0.5).float() == yb).sum().item()
                vt += len(xb)
        val_loss = vl / vt
        val_acc  = vc / vt

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        ep_time = time.time() - t0
        print(f"    Epoch {epoch+1:>3}/{epochs}  "
              f"Loss: {train_loss:.4f}/{val_loss:.4f}  "
              f"Acc:  {train_acc:.4f}/{val_acc:.4f}  "
              f"({ep_time:.1f}s)")

    return history


# ══════════════════════════════════════════════════════════════
#  4. MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 62)
    print("  HYBRID MODEL v2 — TorchConnector + EstimatorQNN")
    print("  (Exact gradients via parameter-shift rule)")
    print("=" * 62)
    total_start = time.time()

    # ── Load & subsample data ──
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    rng = np.random.RandomState(RANDOM_SEED)
    tr_idx = rng.choice(len(X_train), min(TRAIN_SIZE, len(X_train)), replace=False)
    va_idx = rng.choice(len(X_val),   min(TEST_SIZE,  len(X_val)),   replace=False)
    te_idx = rng.choice(len(X_test),  min(TEST_SIZE,  len(X_test)),  replace=False)

    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_va, y_va = X_val[va_idx],   y_val[va_idx]
    X_te, y_te = X_test[te_idx],  y_test[te_idx]

    print(f"\n  Train: {len(X_tr)} | Val: {len(X_va)} | Test: {len(X_te)}")
    print(f"  Qubits: {N_QUBITS} | Reps: {N_REPS} | "
          f"Batch: {BATCH_SIZE} | Epochs: {EPOCHS}")

    input_dim = X_tr.shape[1]

    def make_loader(X, y, shuffle=False):
        ds = TensorDataset(torch.FloatTensor(X),
                           torch.FloatTensor(y.astype(np.float32)))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(X_tr, y_tr, shuffle=True)
    val_loader   = make_loader(X_va, y_va)
    test_loader  = make_loader(X_te, y_te)

    # ── Build EstimatorQNN ──
    print(f"\n[1/4] Building EstimatorQNN ({N_QUBITS} qubits, {N_REPS} reps) ...")
    qc, input_params, weight_params = build_estimator_circuit(N_QUBITS, N_REPS)

    print(f"  Circuit depth  : {qc.depth()}")
    print(f"  Quantum params : {len(weight_params)}")
    print(f"  Gate count     : {sum(qc.count_ops().values())}")

    # Observable: measure <Z⊗Z⊗Z⊗Z> (product of Z on all qubits)
    # This gives a single scalar in [-1, +1] per sample
    observable = SparsePauliOp("Z" * N_QUBITS)

    estimator = StatevectorEstimator()

    qnn = EstimatorQNN(
        circuit=qc,
        estimator=estimator,
        observables=observable,
        input_params=list(input_params),
        weight_params=list(weight_params),
        input_gradients=True,     # ← exact parameter-shift gradients
    )

    quantum_layer = TorchConnector(qnn)
    print("  ✓ TorchConnector wrapping: OK")

    # Save diagram (qc without measurements — clean view)
    print("\n[2/4] Saving circuit diagram ...")
    fig = qc.draw(output="mpl", style="iqp", fold=40)
    fig.savefig(os.path.join(PLOTS_DIR, "hybrid_v2_circuit.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Circuit diagram saved")

    # ── Build model ──
    model = HybridNet(input_dim, quantum_layer)
    total_params     = sum(p.numel() for p in model.parameters())
    classical_params = sum(p.numel() for n, p in model.named_parameters()
                           if "quantum" not in n)
    print(f"\n  Total params    : {total_params}")
    print(f"  Classical params: {classical_params}")
    print(f"  Quantum params  : {len(weight_params)}")

    # ── Train ──
    print(f"\n[3/4] Training ({EPOCHS} epochs × {len(train_loader)} batches) ...")
    print(f"  Estimated time: ~{EPOCHS * len(train_loader) * 2 // 60 + 1} min\n")
    train_start = time.time()
    history = train_model(model, train_loader, val_loader, EPOCHS, LR)
    train_time = time.time() - train_start
    print(f"\n  Training time: {train_time:.1f}s")

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_loss"], label="Train", color="#e67e22", linewidth=2)
    ax1.plot(history["val_loss"],   label="Val",   color="#2980b9", linewidth=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Hybrid v2 (EstimatorQNN) — Loss", fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history["train_acc"], label="Train", color="#e67e22", linewidth=2)
    ax2.plot(history["val_acc"],   label="Val",   color="#2980b9", linewidth=2)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Hybrid v2 (EstimatorQNN) — Accuracy", fontweight="bold")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "hybrid_v2_training_curves.png"), dpi=150)
    plt.close()

    # ── Evaluate ──
    print(f"\n[4/4] Evaluating on test set ({len(X_te)} samples) ...")
    model.eval()
    all_probs, all_preds = [], []
    infer_start = time.time()
    with torch.no_grad():
        for xb, _ in test_loader:
            out = model(xb)
            all_probs.append(out.numpy())
            all_preds.append((out > 0.5).float().numpy())
    inference_time = time.time() - infer_start

    test_prob = np.concatenate(all_probs)
    test_pred = np.concatenate(all_preds).astype(int)

    test_metrics = calculate_metrics(y_te, test_pred, test_prob)
    test_metrics.update({
        "train_time":           round(train_time, 2),
        "inference_time":       round(inference_time, 4),
        "inference_per_sample": round(inference_time / len(X_te), 6),
        "n_qubits":             N_QUBITS,
        "n_layers":             N_REPS,
        "version":              "TorchConnector+EstimatorQNN",
        "history":              history,
    })

    print_metrics(test_metrics, "Hybrid v2 (TorchConnector+EstimatorQNN)")
    save_metrics(test_metrics, "hybrid_v2")

    np.savez(os.path.join(RESULTS_DIR, "hybrid_v2_predictions.npz"),
             y_pred=test_pred, y_prob=test_prob, y_true=y_te)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "hybrid_v2.pth"))

    print(f"\n  ✅ Hybrid v2 complete in {time.time()-total_start:.1f}s")


if __name__ == "__main__":
    main()
