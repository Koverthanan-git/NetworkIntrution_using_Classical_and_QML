"""
06_evaluation.py — Comprehensive Model Comparison
===================================================
Loads saved metrics from all 6 models, creates:
  • Combined comparison table (printed + CSV)
  • Side-by-side confusion matrices
  • Overlaid ROC curves
  • Inference time comparison

Models: RF, SVM, DNN, VQC, Hybrid v2 (TorchConnector), old Hybrid

Usage:
    python 06_evaluation.py
"""

import os, json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils import RESULTS_DIR, PLOTS_DIR

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

MODEL_FILES = {
    "Random Forest":    "random_forest_metrics.json",
    "SVM (RBF)":        "svm_metrics.json",
    "Deep NN":          "dnn_metrics.json",
    "VQC (Quantum)":    "vqc_metrics.json",
    "Hybrid v2 (TC)":   "hybrid_v2_metrics.json",   # TorchConnector
    "Hybrid v1 (FD)":   "hybrid_metrics.json",       # old finite-diff
}

COLORS = {
    "Random Forest":  "#2ecc71",
    "SVM (RBF)":      "#3498db",
    "Deep NN":        "#e74c3c",
    "VQC (Quantum)": "#9b59b6",
    "Hybrid v2 (TC)": "#e67e22",
    "Hybrid v1 (FD)": "#95a5a6",
}


def load_all_metrics():
    """Load metrics JSON for each available model."""
    metrics = {}
    for name, fname in MODEL_FILES.items():
        path = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                metrics[name] = json.load(f)
            print(f"  ✓ Loaded {name}")
        else:
            print(f"  ⚠ {name} not found ({fname})")
    return metrics


def print_comparison_table(metrics):
    """Print a formatted comparison table."""
    print("\n" + "=" * 85)
    print(f"  {'Model':<18} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
          f"{'F1':>10} {'AUC':>10} {'Time(s)':>10}")
    print("  " + "─" * 80)
    for name, m in metrics.items():
        print(f"  {name:<18} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>10.4f} "
              f"{m.get('auc', 0):>10.4f} {m.get('train_time', 0):>10.2f}")
    print("=" * 85)


def save_comparison_csv(metrics):
    """Save comparison as CSV."""
    import csv
    path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC",
                          "Train Time (s)", "Inference Time (s)", "Inference/Sample (s)"])
        for name, m in metrics.items():
            writer.writerow([
                name,
                m["accuracy"], m["precision"], m["recall"], m["f1"],
                m.get("auc", "N/A"),
                m.get("train_time", "N/A"),
                m.get("inference_time", "N/A"),
                m.get("inference_per_sample", "N/A"),
            ])
    print(f"  ✓ Comparison CSV saved → {path}")


def plot_confusion_matrices(metrics):
    """Side-by-side confusion matrices for all models."""
    models_with_cm = {k: v for k, v in metrics.items() if "confusion_matrix" in v}
    n = len(models_with_cm)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for idx, (name, m) in enumerate(models_with_cm.items()):
        ax = axes[idx]
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["BENIGN", "DDoS"],
                    yticklabels=["BENIGN", "DDoS"])
        ax.set_title(name, fontweight="bold", fontsize=12)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    fig.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrices_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")


def plot_roc_curves(metrics):
    """Overlaid ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, m in metrics.items():
        if "fpr" in m and "tpr" in m:
            auc_val = m.get("auc", 0)
            ax.plot(m["fpr"], m["tpr"],
                    label=f"{name} (AUC = {auc_val:.4f})",
                    color=COLORS.get(name, "gray"), linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=16, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_curves_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def plot_metrics_comparison(metrics):
    """Grouped bar chart comparing all metrics across models."""
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    model_names = list(metrics.keys())
    n_models = len(model_names)
    n_metrics = len(metric_keys)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(n_metrics)
    width = 0.8 / n_models

    for i, name in enumerate(model_names):
        values = [metrics[name].get(k, 0) for k in metric_keys]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name,
                      color=COLORS.get(name, "gray"), edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels([k.capitalize() for k in metric_keys], fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Performance Metrics — All Models", fontsize=16, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1.15])
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "metrics_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def plot_inference_time(metrics):
    """Bar chart of inference time per sample."""
    names = []
    times = []
    for name, m in metrics.items():
        if "inference_per_sample" in m:
            names.append(name)
            times.append(m["inference_per_sample"])

    if not names:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [COLORS.get(n, "gray") for n in names]
    bars = ax.barh(names, times, color=colors, edgecolor="white", height=0.6)

    for bar, t in zip(bars, times):
        ax.text(bar.get_width() * 1.05, bar.get_y() + bar.get_height() / 2,
                f"{t:.6f}s", va="center", fontsize=10)

    ax.set_xlabel("Time per Sample (seconds)", fontsize=12)
    ax.set_title("Inference Time Comparison", fontsize=16, fontweight="bold")
    ax.set_xscale("log")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "inference_time_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def main():
    print("=" * 60)
    print("  PHASE 8 — COMPREHENSIVE EVALUATION")
    print("=" * 60)

    print("\n[1/6] Loading model metrics ...")
    metrics = load_all_metrics()

    if not metrics:
        print("\n  ❌ No model metrics found. Run models first.")
        return

    print("\n[2/6] Comparison table ...")
    print_comparison_table(metrics)

    print("\n[3/6] Saving comparison CSV ...")
    save_comparison_csv(metrics)

    print("\n[4/6] Confusion matrices ...")
    plot_confusion_matrices(metrics)

    print("\n[5/6] ROC curves ...")
    plot_roc_curves(metrics)

    print("\n[6/6] Performance bar charts ...")
    plot_metrics_comparison(metrics)
    plot_inference_time(metrics)

    # Highlight best model
    if metrics:
        best = max(metrics.items(), key=lambda x: x[1].get("f1", 0))
        print(f"\n  🏆 Best Model by F1 Score: {best[0]} ({best[1]['f1']:.4f})")

    print(f"\n  ✅ Evaluation complete — all plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
