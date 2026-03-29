"""
preprocessor.py
Loads the dataset CSV, builds the feature matrix, scales features,
and splits into train / test sets.
"""

import os
import sys
import csv
import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import FEATURE_NAMES


def load_dataset(csv_path: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load feature matrix X and label vector y from a CSV file.

    Returns
    -------
    X       : np.ndarray shape (n_samples, n_features)
    y       : np.ndarray shape (n_samples,)  int 0/1
    urls    : list of raw URL strings
    """
    X_rows, y_rows, urls = [], [], []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                features = [float(row[name]) for name in FEATURE_NAMES]
                label    = int(row["label"])
            except (KeyError, ValueError):
                continue
            X_rows.append(features)
            y_rows.append(label)
            urls.append(row.get("url", ""))

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.int32)
    return X, y, urls


def preprocess(
    csv_path: str,
    test_size: float = 0.2,
    scaler_path: str = "scaler.pkl",
) -> dict:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    csv_path    : path to the features CSV
    test_size   : fraction of data held out for testing
    scaler_path : where to persist the fitted scaler

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test  – numpy arrays
        scaler                             – fitted StandardScaler
        feature_names                      – list of feature name strings
        urls_train, urls_test              – raw URL strings
    """
    print(f"Loading dataset: {csv_path}")
    X, y, urls = load_dataset(csv_path)
    print(f"  Total samples : {len(y)}")
    print(f"  Legit (0)     : {(y == 0).sum()}")
    print(f"  Phishing (1)  : {(y == 1).sum()}")
    print(f"  Features      : {X.shape[1]}")

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test, urls_train, urls_test = train_test_split(
        X, y, urls, test_size=test_size, random_state=42, stratify=y
    )

    # Feature scaling
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Persist scaler so the detector can re-use it at inference time
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved  → {scaler_path}")

    return {
        "X_train":       X_train,
        "X_test":        X_test,
        "y_train":       y_train,
        "y_test":        y_test,
        "urls_train":    urls_train,
        "urls_test":     urls_test,
        "scaler":        scaler,
        "feature_names": FEATURE_NAMES,
    }


def load_scaler(scaler_path: str = "scaler.pkl") -> StandardScaler:
    """Load a previously saved scaler."""
    with open(scaler_path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    result = preprocess("phishing_dataset.csv")
    print("\nSplit sizes:")
    print(f"  Train: {result['X_train'].shape}")
    print(f"  Test:  {result['X_test'].shape}")
