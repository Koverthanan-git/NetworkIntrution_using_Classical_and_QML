"""
01_preprocessing.py — Data Loading, Cleaning, and Splitting
============================================================
Reads CICIDS2017 CSV files from data/, filters DDoS + BENIGN,
selects 23 features, normalizes, and saves train/val/test splits.

Usage:
    python 01_preprocessing.py
"""

import os, sys, json, warnings, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from utils import (
    DATA_DIR, SELECTED_FEATURES, DDOS_LABELS, BENIGN_LABEL,
    RANDOM_SEED
)

warnings.filterwarnings("ignore")


def find_csv_files(data_dir):
    """Find all CSV files in the data directory."""
    csv_files = [
        os.path.join(data_dir, f) for f in os.listdir(data_dir)
        if f.endswith(".csv")
    ]
    if not csv_files:
        print(f"ERROR: No CSV files found in {data_dir}")
        print("Please place CICIDS2017 CSV files in the data/ directory.")
        sys.exit(1)
    return sorted(csv_files)


def load_and_merge(csv_files):
    """Load all CSVs and concatenate into a single DataFrame."""
    frames = []
    for f in csv_files:
        print(f"  Loading {os.path.basename(f)} ...")
        df = pd.read_csv(f, encoding="utf-8", low_memory=False)
        # Strip whitespace from column names (CICIDS2017 quirk)
        df.columns = df.columns.str.strip()
        frames.append(df)
        print(f"    → {len(df):,} rows,  {len(df.columns)} columns")
    merged = pd.concat(frames, ignore_index=True)
    print(f"\n  Total rows after merge: {len(merged):,}")
    return merged


def filter_labels(df):
    """Keep only BENIGN and DDoS rows."""
    keep = [BENIGN_LABEL] + DDOS_LABELS
    # Standardize label column name
    label_col = None
    for col in df.columns:
        if col.strip().lower() == "label":
            label_col = col
            break
    if label_col is None:
        print("ERROR: Could not find 'Label' column in dataset.")
        print(f"  Available columns: {list(df.columns[:10])} ...")
        sys.exit(1)

    df = df[df[label_col].isin(keep)].copy()
    # Binary encode: BENIGN=0, DDoS=1
    df["target"] = (df[label_col] != BENIGN_LABEL).astype(int)
    print(f"  After filtering: {len(df):,} rows")
    print(f"    BENIGN : {(df['target']==0).sum():,}")
    print(f"    DDoS   : {(df['target']==1).sum():,}")
    return df


def select_features(df):
    """Select the 23 relevant features, handling missing columns gracefully."""
    available = [f for f in SELECTED_FEATURES if f in df.columns]
    missing   = [f for f in SELECTED_FEATURES if f not in df.columns]

    if missing:
        print(f"\n  ⚠ Missing {len(missing)} features (will try alternatives):")
        for m in missing:
            print(f"    - {m}")

        # Try common alternative column names
        alt_map = {
            "Fwd PSH Flags": ["Fwd PSH Flags", "PSH Flag Count", "FWD PSH Flags"],
            "Init_Win_bytes_forward": ["Init_Win_bytes_forward", "Init Win bytes forward",
                                        "Init Fwd Win Byts", "init_Win_bytes_forward"],
            "Init_Win_bytes_backward": ["Init_Win_bytes_backward", "Init Bwd Win Byts",
                                         "Init Win bytes backward", "init_Win_bytes_backward"],
        }
        for feat in missing[:]:
            if feat in alt_map:
                for alt in alt_map[feat]:
                    if alt in df.columns and alt not in available:
                        available.append(alt)
                        missing.remove(feat)
                        print(f"    ✓ Found alternative: {feat} → {alt}")
                        break

    if len(available) < 10:
        print(f"\n  ERROR: Only {len(available)} features found. Need at least 10.")
        print(f"  Available columns: {list(df.columns)}")
        sys.exit(1)

    print(f"\n  Using {len(available)} features.")
    return df[available + ["target"]], available


def clean_data(df):
    """Replace infinities, drop NaN rows."""
    n_before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    n_after = len(df)
    print(f"  Cleaned: {n_before:,} → {n_after:,} rows ({n_before - n_after:,} dropped)")
    return df


def normalize_and_split(df, feature_names):
    """MinMax normalize features and split 60/20/20."""
    X = df[feature_names].values.astype(np.float64)
    y = df["target"].values.astype(np.int32)

    # MinMax Scaling (0-1)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    # Stratified split: 60% train, 20% val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_SEED
    )

    print(f"\n  Split summary:")
    print(f"    Train : {X_train.shape[0]:>8,} samples  "
          f"(DDoS: {y_train.sum():,} / Benign: {(y_train==0).sum():,})")
    print(f"    Val   : {X_val.shape[0]:>8,} samples  "
          f"(DDoS: {y_val.sum():,} / Benign: {(y_val==0).sum():,})")
    print(f"    Test  : {X_test.shape[0]:>8,} samples  "
          f"(DDoS: {y_test.sum():,} / Benign: {(y_test==0).sum():,})")

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler


def main():
    print("=" * 60)
    print("  PHASE 1 — DATA PREPROCESSING")
    print("=" * 60)
    start = time.time()

    # Step 1: Load
    print("\n[1/5] Loading CSV files ...")
    csv_files = find_csv_files(DATA_DIR)
    df = load_and_merge(csv_files)

    # Step 2: Filter
    print("\n[2/5] Filtering DDoS + BENIGN labels ...")
    df = filter_labels(df)

    # Step 3: Select features
    print("\n[3/5] Selecting features ...")
    df, feature_names = select_features(df)

    # Step 4: Clean
    print("\n[4/5] Cleaning data (NaN / Inf) ...")
    df = clean_data(df)

    # Step 5: Normalize + Split
    print("\n[5/5] Normalizing & splitting ...")
    X_train, y_train, X_val, y_val, X_test, y_test, scaler = \
        normalize_and_split(df, feature_names)

    # Save
    out_path = os.path.join(DATA_DIR, "processed_data.npz")
    np.savez(out_path,
             X_train=X_train, y_train=y_train,
             X_val=X_val, y_val=y_val,
             X_test=X_test, y_test=y_test)
    print(f"\n  ✓ Saved processed data → {out_path}")

    # Save feature names
    feat_path = os.path.join(DATA_DIR, "feature_names.json")
    with open(feat_path, "w") as f:
        json.dump(feature_names, f, indent=2)
    print(f"  ✓ Saved feature names → {feat_path}")

    elapsed = time.time() - start
    print(f"\n  ✅ Preprocessing complete in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
