"""
07_visualization.py — Publication-Quality Visualizations
==========================================================
Generates final polished figures for the research report:
  • Performance heatmap (Models × Metrics)
  • Combined training curves (DNN + VQC + Hybrid)
  • Feature importance + PCA loadings
  • DDoS attack pattern summary

Usage:
    python 07_visualization.py
"""

import os, json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils import RESULTS_DIR, PLOTS_DIR, load_processed_data, load_feature_names

warnings.filterwarnings("ignore")

# Use a clean style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
})


def load_model_metrics():
    """Load all available model metrics."""
    models = {}
    for fname in os.listdir(RESULTS_DIR):
        if fname.endswith("_metrics.json"):
            name = fname.replace("_metrics.json", "").replace("_", " ").title()
            with open(os.path.join(RESULTS_DIR, fname)) as f:
                models[name] = json.load(f)
    return models


# ─── 1. Performance Heatmap ─────────────────────────────────

def plot_performance_heatmap(metrics):
    """Models × Metrics heatmap."""
    metric_keys = ["accuracy", "precision", "recall", "f1", "auc"]
    model_names = list(metrics.keys())

    data = []
    for name in model_names:
        row = [metrics[name].get(k, 0) for k in metric_keys]
        data.append(row)

    data = np.array(data)

    fig, ax = plt.subplots(figsize=(10, max(4, len(model_names) * 1.2)))
    sns.heatmap(data, annot=True, fmt=".4f", cmap="RdYlGn",
                xticklabels=[k.upper() for k in metric_keys],
                yticklabels=model_names,
                vmin=0.5, vmax=1.0, linewidths=1, ax=ax,
                cbar_kws={"label": "Score"})
    ax.set_title("Performance Heatmap — All Models", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "performance_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


# ─── 2. Combined Training Curves ────────────────────────────

def plot_combined_training_curves(metrics):
    """Overlay training loss/accuracy for DNN, VQC, and Hybrid."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    styles = {
        "Dnn":    {"color": "#e74c3c", "label": "Deep NN"},
        "Vqc":    {"color": "#9b59b6", "label": "VQC"},
        "Hybrid": {"color": "#e67e22", "label": "Hybrid QC"},
    }

    for key, style in styles.items():
        for name, m in metrics.items():
            if key.lower() in name.lower() and "history" in m:
                h = m["history"]
                if "train_loss" in h:
                    ax1.plot(h["train_loss"], color=style["color"],
                             label=f"{style['label']} (train)", linewidth=2)
                    if "val_loss" in h:
                        ax1.plot(h["val_loss"], color=style["color"],
                                 label=f"{style['label']} (val)", linewidth=1.5, linestyle="--")
                if "train_acc" in h:
                    ax2.plot(h["train_acc"], color=style["color"],
                             label=f"{style['label']} (train)", linewidth=2)
                    if "val_acc" in h:
                        ax2.plot(h["val_acc"], color=style["color"],
                                 label=f"{style['label']} (val)", linewidth=1.5, linestyle="--")
                elif "accuracy" in h:
                    ax2.plot(h["accuracy"], color=style["color"],
                             label=style["label"], linewidth=2)
                elif "loss" in h:
                    ax1.plot(h["loss"], color=style["color"],
                             label=style["label"], linewidth=2)

    ax1.set_xlabel("Epoch / Iteration")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss Curves", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Epoch / Iteration")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training Accuracy Curves", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle("Training Progress — Neural & Quantum Models", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "combined_training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


# ─── 3. Model Architecture Summary ──────────────────────────

def plot_model_summary(metrics):
    """Visual summary of model properties."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    model_names = list(metrics.keys())
    colors_list = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#e67e22"]

    # Accuracy comparison
    ax = axes[0]
    accs = [metrics[n].get("accuracy", 0) for n in model_names]
    bars = ax.bar(range(len(model_names)), accs,
                  color=colors_list[:len(model_names)], edgecolor="white")
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Model", fontweight="bold")
    ax.set_ylim(0, 1.1)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{acc:.4f}", ha="center", fontsize=9, fontweight="bold")

    # False positive comparison
    ax = axes[1]
    fps = []
    for n in model_names:
        cm = metrics[n].get("confusion_matrix", [[0,0],[0,0]])
        fp_rate = cm[0][1] / (cm[0][0] + cm[0][1]) if (cm[0][0] + cm[0][1]) > 0 else 0
        fps.append(fp_rate)
    bars = ax.bar(range(len(model_names)), fps,
                  color=colors_list[:len(model_names)], edgecolor="white")
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("False Positive Rate")
    ax.set_title("False Positive Rate by Model", fontweight="bold")
    for bar, fp in zip(bars, fps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{fp:.4f}", ha="center", fontsize=9)

    # Training time
    ax = axes[2]
    times = [metrics[n].get("train_time", 0) for n in model_names]
    bars = ax.barh(range(len(model_names)), times,
                   color=colors_list[:len(model_names)], edgecolor="white")
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Training Time by Model", fontweight="bold")
    for bar, t in zip(bars, times):
        ax.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height()/2,
                f"{t:.1f}s", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_summary.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


# ─── 4. DDoS Pattern Analysis ───────────────────────────────

def plot_ddos_pattern_analysis():
    """Visualize DDoS vs Normal traffic patterns in feature space."""
    try:
        X_train, y_train, _, _, _, _ = load_processed_data()
        feature_names = load_feature_names()
    except FileNotFoundError:
        print("  ⚠ Processed data not found, skipping pattern analysis")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Select key traffic features for visualization
    key_features = {
        "Flow Duration": None,
        "Flow Bytes/s": None,
        "Flow Packets/s": None,
        "Total Fwd Packets": None,
        "Flow IAT Mean": None,
        "Average Packet Size": None,
    }

    for fname in key_features:
        if fname in feature_names:
            key_features[fname] = feature_names.index(fname)

    plot_idx = 0
    for fname, fidx in key_features.items():
        if fidx is None:
            continue
        if plot_idx >= 6:
            break
        ax = axes[plot_idx // 3][plot_idx % 3]

        ax.hist(X_train[y_train==0, fidx], bins=50, alpha=0.6, density=True,
                color="#2ecc71", label="BENIGN")
        ax.hist(X_train[y_train==1, fidx], bins=50, alpha=0.6, density=True,
                color="#e74c3c", label="DDoS")
        ax.set_title(fname, fontweight="bold")
        ax.legend(fontsize=8)
        ax.set_ylabel("Density")
        plot_idx += 1

    fig.suptitle("DDoS Attack vs Normal Traffic — Key Feature Patterns",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "ddos_pattern_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")


# ─── 5. Quantum vs Classical Summary ────────────────────────

def plot_quantum_vs_classical(metrics):
    """Side-by-side radar chart comparing classical vs quantum approaches."""
    categories = ["Accuracy", "Precision", "Recall", "F1 Score", "AUC"]
    cat_keys   = ["accuracy", "precision", "recall", "f1", "auc"]

    classical = {}
    quantum   = {}
    for name, m in metrics.items():
        vals = [m.get(k, 0) for k in cat_keys]
        if "quantum" in name.lower() or "vqc" in name.lower() or "hybrid" in name.lower():
            quantum[name] = vals
        else:
            classical[name] = vals

    if not quantum or not classical:
        print("  ⚠ Need both classical and quantum results for comparison")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(categories))
    w = 0.15
    offset = 0

    all_models = list(classical.items()) + list(quantum.items())
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#e67e22"]

    for i, (name, vals) in enumerate(all_models):
        bars = ax.bar(x + offset, vals, w, label=name, color=colors[i % len(colors)],
                      edgecolor="white")
        offset += w

    ax.set_xticks(x + w * len(all_models) / 2 - w / 2)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.15)
    ax.set_title("Classical vs Quantum — Performance Comparison",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "quantum_vs_classical.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  PHASE 9 — PUBLICATION-QUALITY VISUALIZATIONS")
    print("=" * 60)

    metrics = load_model_metrics()
    if not metrics:
        print("\n  ❌ No model metrics found. Run models first.")
        return

    print(f"\n  Loaded {len(metrics)} model results.\n")

    print("[1/5] Performance heatmap ...")
    plot_performance_heatmap(metrics)

    print("[2/5] Combined training curves ...")
    plot_combined_training_curves(metrics)

    print("[3/5] Model summary dashboard ...")
    plot_model_summary(metrics)

    print("[4/5] DDoS pattern analysis ...")
    plot_ddos_pattern_analysis()

    print("[5/5] Quantum vs Classical comparison ...")
    plot_quantum_vs_classical(metrics)

    print(f"\n  ✅ All visualizations saved to {PLOTS_DIR}")
    print(f"  Total plots generated: {len([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])}")


if __name__ == "__main__":
    main()
