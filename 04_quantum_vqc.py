"""
04_quantum_vqc.py — Pure Variational Quantum Classifier
========================================================
Implements a VQC for DDoS detection:
  1. PCA: 23 → 8 features
  2. ZZFeatureMap (8 qubits) for encoding
  3. RealAmplitudes ansatz (3 reps)
  4. Training via COBYLA optimizer
  5. Evaluation on test subset

Uses raw Qiskit + scipy for maximum compatibility.

Usage:
    python 04_quantum_vqc.py
"""

import os, sys, time, json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from utils import (
    load_processed_data, load_feature_names,
    calculate_metrics, save_metrics, print_metrics,
    MODELS_DIR, RESULTS_DIR, PLOTS_DIR, RANDOM_SEED
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_SEED)

# ─── Config ──────────────────────────────────────────────────
N_QUBITS     = 8       # number of qubits
N_REPS       = 3       # entanglement layers
MAX_ITER     = 150     # COBYLA iterations
TRAIN_SIZE   = 800     # subset for training (quantum sim is slow)
TEST_SIZE    = 300     # subset for testing


# ══════════════════════════════════════════════════════════════
#  Quantum Circuit Construction
# ══════════════════════════════════════════════════════════════

def build_feature_map(n_qubits, input_params):
    """ZZFeatureMap: encodes classical data via angle encoding + entanglement."""
    qc = QuantumCircuit(n_qubits, name="FeatureMap")
    for i in range(n_qubits):
        qc.h(i)
        qc.rz(input_params[i], i)
    # Entangling ZZ interactions
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
        qc.rz(input_params[i] * input_params[i + 1], i + 1)
        qc.cx(i, i + 1)
    return qc


def build_ansatz(n_qubits, n_reps, weight_params):
    """RealAmplitudes-style ansatz with Ry rotations + CNOT entanglement."""
    qc = QuantumCircuit(n_qubits, name="Ansatz")
    idx = 0
    for rep in range(n_reps):
        # Ry rotation layer
        for i in range(n_qubits):
            qc.ry(weight_params[idx], i)
            idx += 1
        # Entanglement layer (linear)
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
    # Final rotation layer
    for i in range(n_qubits):
        qc.ry(weight_params[idx], i)
        idx += 1
    return qc


def build_vqc_circuit(n_qubits, n_reps):
    """Build the full VQC circuit: feature map + ansatz."""
    n_weights = n_qubits * (n_reps + 1)
    input_params  = ParameterVector("x", n_qubits)
    weight_params = ParameterVector("θ", n_weights)

    feature_map = build_feature_map(n_qubits, input_params)
    ansatz      = build_ansatz(n_qubits, n_reps, weight_params)

    qc = QuantumCircuit(n_qubits)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)
    qc.measure_all()

    return qc, input_params, weight_params


# ══════════════════════════════════════════════════════════════
#  Simulation & Prediction
# ══════════════════════════════════════════════════════════════

def predict_single(qc, input_params, weight_params, x, weights, sim, shots=1024):
    """Run circuit with given input and weights, return probability of class 1."""
    param_dict = {}
    for i, p in enumerate(input_params):
        param_dict[p] = float(x[i])
    for i, p in enumerate(weight_params):
        param_dict[p] = float(weights[i])

    bound_qc = qc.assign_parameters(param_dict)
    job = sim.run(bound_qc, shots=shots)
    counts = job.result().get_counts()

    # Label = parity of measurement outcome (majority qubit)
    count_1 = 0
    total = 0
    for bitstring, cnt in counts.items():
        parity = bitstring.count("1") % 2  # even parity → 0, odd → 1
        count_1 += parity * cnt
        total += cnt

    return count_1 / total


def predict_batch(qc, input_params, weight_params, X, weights, sim, shots=1024):
    """Predict probabilities for a batch of inputs."""
    probs = []
    for i in range(len(X)):
        p = predict_single(qc, input_params, weight_params, X[i], weights, sim, shots)
        probs.append(p)
    return np.array(probs)


# ══════════════════════════════════════════════════════════════
#  Training
# ══════════════════════════════════════════════════════════════

def train_vqc(qc, input_params, weight_params, X_train, y_train, X_val, y_val, sim):
    """Train VQC using COBYLA optimizer."""
    n_weights = len(weight_params)
    history = {"loss": [], "accuracy": []}
    eval_count = [0]

    def cost_function(weights):
        probs = predict_batch(qc, input_params, weight_params, X_train, weights, sim, shots=512)
        # Binary cross-entropy
        eps = 1e-10
        probs = np.clip(probs, eps, 1 - eps)
        loss = -np.mean(y_train * np.log(probs) + (1 - y_train) * np.log(1 - probs))

        preds = (probs > 0.5).astype(int)
        acc = np.mean(preds == y_train)

        history["loss"].append(float(loss))
        history["accuracy"].append(float(acc))
        eval_count[0] += 1

        if eval_count[0] % 10 == 0:
            print(f"    Iter {eval_count[0]:>4}  Loss: {loss:.4f}  Acc: {acc:.4f}")

        return loss

    print(f"  Starting optimization ({MAX_ITER} iterations) ...")
    print(f"  Training samples: {len(X_train)}")

    # Random initial weights
    init_weights = np.random.uniform(-np.pi, np.pi, n_weights)

    result = minimize(
        cost_function,
        init_weights,
        method="COBYLA",
        options={"maxiter": MAX_ITER, "rhobeg": 0.5}
    )

    print(f"  Optimization finished. Final loss: {result.fun:.4f}")
    return result.x, history


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  PHASE 6 — PURE QUANTUM MODEL (VQC)")
    print("=" * 60)
    total_start = time.time()

    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()

    # PCA: 23 → 8 features
    print(f"\n[1/5] PCA dimensionality reduction: {X_train.shape[1]} → {N_QUBITS} features")
    pca = PCA(n_components=N_QUBITS, random_state=RANDOM_SEED)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca   = pca.transform(X_val)
    X_test_pca  = pca.transform(X_test)

    explained = sum(pca.explained_variance_ratio_) * 100
    print(f"  Explained variance: {explained:.1f}%")

    # Scale PCA output to [0, π] for angle encoding
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_pca = scaler.fit_transform(X_train_pca)
    X_val_pca   = scaler.transform(X_val_pca)
    X_test_pca  = scaler.transform(X_test_pca)

    # Subsample for quantum training
    rng = np.random.RandomState(RANDOM_SEED)
    tr_idx = rng.choice(len(X_train_pca), min(TRAIN_SIZE, len(X_train_pca)), replace=False)
    te_idx = rng.choice(len(X_test_pca),  min(TEST_SIZE,  len(X_test_pca)),  replace=False)
    va_idx = rng.choice(len(X_val_pca),   min(TEST_SIZE,  len(X_val_pca)),   replace=False)

    X_tr_q = X_train_pca[tr_idx]
    y_tr_q = y_train[tr_idx]
    X_te_q = X_test_pca[te_idx]
    y_te_q = y_test[te_idx]

    # Build circuit
    print(f"\n[2/5] Building VQC circuit ({N_QUBITS} qubits, {N_REPS} layers) ...")
    qc, input_params, weight_params = build_vqc_circuit(N_QUBITS, N_REPS)
    n_params = len(weight_params)
    print(f"  Circuit depth: {qc.depth()}")
    print(f"  Trainable parameters: {n_params}")
    print(f"  Gate count: {sum(qc.count_ops().values())}")

    # Save circuit diagram
    print("\n[3/5] Saving quantum circuit diagram ...")
    fig = qc.draw(output="mpl", style="iqp", fold=40)
    fig.savefig(os.path.join(PLOTS_DIR, "vqc_circuit.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Circuit diagram saved")

    # Train
    print(f"\n[4/5] Training VQC ...")
    sim = AerSimulator()

    train_start = time.time()
    optimal_weights, history = train_vqc(
        qc, input_params, weight_params,
        X_tr_q, y_tr_q, X_val_pca[va_idx], y_val[va_idx], sim
    )
    train_time = time.time() - train_start
    print(f"  Training time: {train_time:.1f}s")

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["loss"], color="#9b59b6")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Loss")
    ax1.set_title("VQC Training Loss", fontweight="bold")

    ax2.plot(history["accuracy"], color="#9b59b6")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("VQC Training Accuracy", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "vqc_training_curves.png"), dpi=150)
    plt.close()

    # Evaluate
    print(f"\n[5/5] Evaluating VQC on test subset ({len(X_te_q)} samples) ...")
    infer_start = time.time()
    test_probs = predict_batch(qc, input_params, weight_params, X_te_q, optimal_weights, sim, shots=1024)
    inference_time = time.time() - infer_start

    test_preds = (test_probs > 0.5).astype(int)
    test_metrics = calculate_metrics(y_te_q, test_preds, test_probs)
    test_metrics["train_time"] = round(train_time, 2)
    test_metrics["inference_time"] = round(inference_time, 4)
    test_metrics["inference_per_sample"] = round(inference_time / len(X_te_q), 6)
    test_metrics["n_qubits"] = N_QUBITS
    test_metrics["n_layers"] = N_REPS
    test_metrics["n_params"] = n_params
    test_metrics["pca_explained_variance"] = round(explained, 2)
    test_metrics["train_samples"] = len(X_tr_q)
    test_metrics["test_samples"] = len(X_te_q)

    print_metrics(test_metrics, "Variational Quantum Classifier")
    save_metrics(test_metrics, "vqc")

    # Save predictions & weights
    np.savez(os.path.join(RESULTS_DIR, "vqc_predictions.npz"),
             y_pred=test_preds, y_prob=test_probs, y_true=y_te_q)
    np.save(os.path.join(MODELS_DIR, "vqc_weights.npy"), optimal_weights)

    # Save PCA model
    import joblib
    joblib.dump(pca, os.path.join(MODELS_DIR, "vqc_pca.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "vqc_scaler.pkl"))

    total_time = time.time() - total_start
    print(f"\n  ✅ VQC complete in {total_time:.1f}s")


if __name__ == "__main__":
    main()
