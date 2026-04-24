"""
01b_multiclass_preprocessing.py — Multi-Class Attack Preprocessing
====================================================================
Loads ALL 8 CICIDS2017 CSV files, maps 15 raw labels into 7 categories,
selects 23 features, normalizes, and saves train/val/test splits.

Categories:
  0 — BENIGN
  1 — DDoS
  2 — DoS         (Hulk, Slowloris, Slowhttptest, GoldenEye, Heartbleed)
  3 — PortScan
  4 — BruteForce  (FTP-Patator, SSH-Patator)
  5 — WebAttack   (Brute Force, XSS, SQL Injection)
  6 — Other       (Bot, Infiltration)

Usage:
    python 01b_multiclass_preprocessing.py
"""

import os, sys, json, warnings, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

from utils import DATA_DIR, SELECTED_FEATURES, RANDOM_SEED

warnings.filterwarnings("ignore")

# ─── Label Mapping ────────────────────────────────────────────
LABEL_MAP = {
    "BENIGN":                    0,
    "DDoS":                      1,
    "DoS Hulk":                  2,
    "DoS slowloris":             2,
    "DoS Slowhttptest":          2,
    "DoS GoldenEye":             2,
    "Heartbleed":                2,
    "PortScan":                  3,
    "FTP-Patator":               4,
    "SSH-Patator":               4,
    "Web Attack \xef\xbf\xbd Brute Force": 5,
    "Web Attack \xef\xbf\xbd XSS":         5,
    "Web Attack \xef\xbf\xbd Sql Injection": 5,
    "Web Attack  Brute Force":   5,
    "Web Attack  XSS":           5,
    "Web Attack  Sql Injection": 5,
    "Bot":                       6,
    "Infiltration":              6,
}

CLASS_NAMES = {
    0: "BENIGN",
    1: "DDoS",
    2: "DoS",
    3: "PortScan",
    4: "BruteForce",
    5: "WebAttack",
    6: "Other",
}

ARCHIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "dataset", "archive")


def load_all_csvs():
    csv_files = sorted([
        os.path.join(ARCHIVE_DIR, f)
        for f in os.listdir(ARCHIVE_DIR) if f.endswith(".csv")
    ])
    if not csv_files:
        print(f"ERROR: No CSV files found in {ARCHIVE_DIR}")
        sys.exit(1)

    frames = []
    for f in csv_files:
        print(f"  Loading {os.path.basename(f)[:55]} ...", end=" ")
        df = pd.read_csv(f, encoding="utf-8", low_memory=False)
        df.columns = df.columns.str.strip()
        # strip unicode garbage from label values
        df["Label"] = df["Label"].str.strip()
        frames.append(df)
        print(f"{len(df):,} rows")

    merged = pd.concat(frames, ignore_index=True)
    print(f"\n  Total rows: {len(merged):,}")
    return merged


def map_labels(df):
    """Map raw string labels → integer class IDs."""
    def _map(lbl):
        # Try exact match first
        if lbl in LABEL_MAP:
            return LABEL_MAP[lbl]
        # Try stripping unicode / encoding artifacts
        cleaned = lbl.encode("ascii", "ignore").decode()
        for key, val in LABEL_MAP.items():
            if key.encode("ascii", "ignore").decode() == cleaned:
                return val
        # Web Attack catch-all
        if "Web Attack" in lbl:
            return 5
        return -1   # unknown → will be dropped

    df["target"] = df["Label"].apply(_map)
    unknown = (df["target"] == -1).sum()
    if unknown:
        print(f"  ⚠ Dropping {unknown:,} rows with unknown labels")
        df = df[df["target"] != -1].copy()

    print("\n  Class distribution:")
    for cid, cname in CLASS_NAMES.items():
        n = (df["target"] == cid).sum()
        print(f"    [{cid}] {cname:<12}: {n:>8,}")
    return df


def select_and_clean(df):
    available = [f for f in SELECTED_FEATURES if f in df.columns]
    alt_map = {
        "Fwd PSH Flags": ["PSH Flag Count", "FWD PSH Flags"],
        "Init_Win_bytes_forward":  ["Init Win bytes forward", "Init Fwd Win Byts"],
        "Init_Win_bytes_backward": ["Init Win bytes backward", "Init Bwd Win Byts"],
    }
    for feat in [f for f in SELECTED_FEATURES if f not in df.columns]:
        for alt in alt_map.get(feat, []):
            if alt in df.columns:
                available.append(alt)
                break

    df = df[available + ["target"]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"\n  After cleaning: {len(df):,} rows, {len(available)} features")
    return df, available


def normalize_and_split(df, feature_names):
    X = df[feature_names].values.astype(np.float64)
    y = df["target"].values.astype(np.int32)

    # Cap to 200K samples for manageable sizes (stratified)
    MAX_TOTAL = 200_000
    if len(X) > MAX_TOTAL:
        from sklearn.utils import resample
        X, y = resample(X, y, n_samples=MAX_TOTAL,
                        stratify=y, random_state=RANDOM_SEED)
        print(f"  Downsampled to {MAX_TOTAL:,} (stratified)")

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_SEED)

    print(f"\n  Split summary:")
    print(f"    Train : {X_train.shape[0]:>8,}")
    print(f"    Val   : {X_val.shape[0]:>8,}")
    print(f"    Test  : {X_test.shape[0]:>8,}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    print("=" * 60)
    print("  MULTI-CLASS PREPROCESSING  (All 8 CICIDS2017 files)")
    print("=" * 60)
    t0 = time.time()

    print("\n[1/4] Loading CSVs ...")
    df = load_all_csvs()

    print("\n[2/4] Mapping labels ...")
    df = map_labels(df)

    print("\n[3/4] Selecting features & cleaning ...")
    df, feature_names = select_and_clean(df)

    print("\n[4/4] Normalizing & splitting ...")
    X_train, y_train, X_val, y_val, X_test, y_test = normalize_and_split(df, feature_names)

    out = os.path.join(DATA_DIR, "multiclass_data.npz")
    np.savez(out,
             X_train=X_train, y_train=y_train,
             X_val=X_val,     y_val=y_val,
             X_test=X_test,   y_test=y_test)
    print(f"\n  ✓ Saved → {out}")

    meta = {"feature_names": feature_names, "class_names": CLASS_NAMES,
            "n_classes": len(CLASS_NAMES)}
    with open(os.path.join(DATA_DIR, "multiclass_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  ✅ Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
