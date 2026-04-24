"""
02_eda.py — Exploratory Data Analysis
======================================
Generates visualizations from the preprocessed CICIDS2017 data:
  • Feature distribution histograms (DDoS vs Normal overlay)
  • Correlation heatmap
  • Box plots of top discriminative features
  • Class distribution bar chart
  • PCA 2D scatter plot

Usage:
    python 02_eda.py
"""

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy import stats

from utils import (
    load_processed_data, load_feature_names,
    PLOTS_DIR, RANDOM_SEED
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


def plot_class_distribution(y_train, y_val, y_test):
    """Bar chart of class counts across splits."""
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = ["Train", "Validation", "Test"]
    benign = [(y==0).sum() for y in [y_train, y_val, y_test]]
    ddos   = [(y==1).sum() for y in [y_train, y_val, y_test]]

    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax.bar(x - w/2, benign, w, label="BENIGN", color="#2ecc71", edgecolor="white")
    bars2 = ax.bar(x + w/2, ddos,   w, label="DDoS",   color="#e74c3c", edgecolor="white")

    ax.set_xlabel("Data Split")
    ax.set_ylabel("Number of Samples")
    ax.set_title("Class Distribution Across Data Splits", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width()/2, h),
                    ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def plot_feature_distributions(X, y, feature_names):
    """Overlaid histograms for each feature: Benign vs DDoS."""
    n_feat = len(feature_names)
    cols = 4
    rows = (n_feat + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 3.5))
    axes = axes.flatten()

    for i, fname in enumerate(feature_names):
        ax = axes[i]
        ax.hist(X[y==0, i], bins=50, alpha=0.6, label="BENIGN", color="#2ecc71", density=True)
        ax.hist(X[y==1, i], bins=50, alpha=0.6, label="DDoS",   color="#e74c3c", density=True)
        ax.set_title(fname, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    for j in range(n_feat, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions: BENIGN vs DDoS", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")


def plot_correlation_heatmap(X, feature_names):
    """Full correlation matrix heatmap."""
    df = pd.DataFrame(X, columns=feature_names)
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=False,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def plot_top_discriminative_features(X, y, feature_names, top_n=10):
    """Box plots comparing top features ranked by t-test statistic."""
    t_stats = []
    for i in range(X.shape[1]):
        t, p = stats.ttest_ind(X[y==0, i], X[y==1, i], equal_var=False)
        t_stats.append(abs(t))

    ranked = np.argsort(t_stats)[::-1][:top_n]

    fig, axes = plt.subplots(2, 5, figsize=(22, 10))
    axes = axes.flatten()
    for idx, feat_idx in enumerate(ranked):
        ax = axes[idx]
        data = pd.DataFrame({
            "Value": np.concatenate([X[y==0, feat_idx], X[y==1, feat_idx]]),
            "Class": ["BENIGN"] * (y==0).sum() + ["DDoS"] * (y==1).sum()
        })
        sns.boxplot(data=data, x="Class", y="Value", ax=ax,
                    palette={"BENIGN": "#2ecc71", "DDoS": "#e74c3c"})
        ax.set_title(feature_names[feat_idx], fontsize=10, fontweight="bold")
        ax.set_xlabel("")

    fig.suptitle(f"Top {top_n} Discriminative Features (by t-test)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "top_discriminative_features.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def plot_pca_scatter(X, y):
    """2D PCA projection colored by label."""
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_2d = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(X_2d[y==0, 0], X_2d[y==0, 1], c="#2ecc71", alpha=0.3,
                         s=5, label="BENIGN")
    scatter = ax.scatter(X_2d[y==1, 0], X_2d[y==1, 1], c="#e74c3c", alpha=0.3,
                         s=5, label="DDoS")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA — 2D Projection of Network Traffic", fontsize=14, fontweight="bold")
    ax.legend(markerscale=5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "pca_scatter.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ {path}")


def main():
    print("=" * 60)
    print("  PHASE 3 — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    start = time.time()

    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    feature_names = load_feature_names()

    # Combine train+val for EDA (we don't touch test)
    X_eda = np.vstack([X_train, X_val])
    y_eda = np.concatenate([y_train, y_val])

    print(f"\n  EDA dataset: {X_eda.shape[0]:,} samples × {X_eda.shape[1]} features\n")

    print("[1/5] Class distribution ...")
    plot_class_distribution(y_train, y_val, y_test)

    print("[2/5] Feature distributions ...")
    plot_feature_distributions(X_eda, y_eda, feature_names)

    print("[3/5] Correlation heatmap ...")
    plot_correlation_heatmap(X_eda, feature_names)

    print("[4/5] Top discriminative features ...")
    plot_top_discriminative_features(X_eda, y_eda, feature_names)

    print("[5/5] PCA scatter plot ...")
    plot_pca_scatter(X_eda, y_eda)

    elapsed = time.time() - start
    print(f"\n  ✅ EDA complete in {elapsed:.1f}s — plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
