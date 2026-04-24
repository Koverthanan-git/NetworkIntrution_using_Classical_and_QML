"""
demo_predictions.py — Show Multi-Class Predictions per Attack Type
===================================================================
Loads the trained Random Forest multi-class model and displays
sample predictions for all 7 attack categories.

Usage:
    python demo_predictions.py
"""

import os, json
import numpy as np
import joblib
from utils import DATA_DIR, MODELS_DIR

CLASS_NAMES = {
    0: "BENIGN      (Normal Traffic)",
    1: "DDoS        (Distributed Denial of Service)",
    2: "DoS         (Hulk / Slowloris / GoldenEye / Slowhttptest)",
    3: "PortScan    (Network Reconnaissance)",
    4: "BruteForce  (FTP-Patator / SSH-Patator)",
    5: "WebAttack   (XSS / SQL Injection / Brute Force)",
    6: "Other       (Botnets / Infiltration)",
}

ICONS = {0: "✅", 1: "🔴", 2: "🔴", 3: "🟡", 4: "🟠", 5: "🟠", 6: "🟣"}

def main():
    # ── Load model + data ──────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "mc_random_forest.pkl")
    data_path  = os.path.join(DATA_DIR,   "multiclass_data.npz")

    if not os.path.exists(model_path):
        print("ERROR: mc_random_forest.pkl not found.")
        print("       Run: python 08_multiclass_models.py first.")
        return

    print("  Loading model ...", end=" ")
    model = joblib.load(model_path)
    print("OK")

    print("  Loading data  ...", end=" ")
    d = np.load(data_path)
    X_test, y_test = d["X_test"], d["y_test"]
    print(f"OK ({len(X_test):,} test samples)\n")

    # ── Pick samples — 5 per class ─────────────────────────────
    SAMPLES_PER_CLASS = 5

    print("=" * 70)
    print("  LIVE MULTI-CLASS ATTACK DETECTION — SAMPLE PREDICTIONS")
    print("=" * 70)

    for class_id in range(7):
        # Find indices where true label == class_id
        indices = np.where(y_test == class_id)[0]

        if len(indices) == 0:
            print(f"\n  ⚠  Class {class_id} — No samples in test set\n")
            continue

        # Pick up to SAMPLES_PER_CLASS examples
        chosen = indices[:SAMPLES_PER_CLASS]
        X_sample = X_test[chosen]
        y_true   = y_test[chosen]

        # Predict
        y_pred = model.predict(X_sample)
        y_prob = model.predict_proba(X_sample)

        icon  = ICONS[class_id]
        cname = CLASS_NAMES[class_id]

        print(f"\n  {icon}  CLASS {class_id}: {cname}")
        print(f"  {'─' * 64}")
        print(f"  {'Sample':<8}  {'True Label':<12}  {'Predicted':<12}  {'Confidence':>10}  {'Result'}")
        print(f"  {'─' * 64}")

        for i, (xt, xp, xprob) in enumerate(zip(y_true, y_pred, y_prob)):
            confidence = xprob[xp] * 100
            true_name  = list(CLASS_NAMES.keys())[xt]
            pred_name  = list(CLASS_NAMES.keys())[xp]
            # Short labels for display
            short = {0:"BENIGN",1:"DDoS",2:"DoS",3:"PortScan",
                     4:"BruteForce",5:"WebAttack",6:"Other"}
            result = "✓ CORRECT" if xt == xp else f"✗ WRONG→{short[xp]}"
            print(f"  #{i+1:<7}  {short[xt]:<12}  {short[xp]:<12}  {confidence:>9.2f}%  {result}")

    # ── Overall accuracy per class ─────────────────────────────
    print("\n\n" + "=" * 70)
    print("  DETECTION ACCURACY PER ATTACK TYPE (Full Test Set)")
    print("=" * 70)
    y_pred_all = model.predict(X_test)

    print(f"\n  {'Class':<6}  {'Attack Type':<15}  {'Total':>6}  {'Correct':>7}  {'Accuracy':>9}")
    print(f"  {'─' * 55}")

    for cid in range(7):
        idx     = y_test == cid
        total   = idx.sum()
        if total == 0:
            continue
        correct = (y_pred_all[idx] == cid).sum()
        acc     = correct / total * 100
        short   = ["BENIGN","DDoS","DoS","PortScan",
                   "BruteForce","WebAttack","Other"][cid]
        bar_len = int(acc / 5)
        bar     = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  [{cid}]     {short:<15}  {total:>6,}  {correct:>7,}  "
              f"{acc:>8.2f}%  |{bar}|")

    print(f"\n  {'─' * 55}")
    overall_acc = (y_pred_all == y_test).mean() * 100
    print(f"  {'OVERALL':>22}  {len(y_test):>6,}  "
          f"{(y_pred_all == y_test).sum():>7,}  {overall_acc:>8.2f}%")
    print("=" * 70)
    print("\n  ✅ Demo complete!\n")


if __name__ == "__main__":
    main()
