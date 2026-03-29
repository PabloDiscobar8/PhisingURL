"""
model_trainer.py
Trains a Random Forest classifier on the preprocessed URL features.
Outputs a pickled model file and prints a full evaluation report.
"""

import os
import sys
import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
)

sys.path.insert(0, os.path.dirname(__file__))
from preprocessor import preprocess


# ── Model config ─────────────────────────────────────────────────────────────

RF_PARAMS = {
    "n_estimators":      300,        # number of trees
    "max_depth":         None,       # grow until pure leaves
    "min_samples_split": 4,
    "min_samples_leaf":  2,
    "max_features":      "sqrt",     # features per split (good default)
    "class_weight":      "balanced", # handles class imbalance
    "random_state":      42,
    "n_jobs":            -1,         # use all CPU cores
}

CV_FOLDS = 5


def train_model(
    csv_path:    str = "phishing_dataset.csv",
    model_path:  str = "phishing_model.pkl",
    scaler_path: str = "scaler.pkl",
) -> RandomForestClassifier:
    """
    Full training pipeline.

    1. Preprocess the CSV
    2. Cross-validate to get robust performance estimate
    3. Train final model on full training set
    4. Evaluate on held-out test set
    5. Save model to disk

    Returns
    -------
    Trained RandomForestClassifier
    """
    # ── 1. Preprocess ─────────────────────────────────────────────────────────
    data = preprocess(csv_path, scaler_path=scaler_path)
    X_train = data["X_train"]
    X_test  = data["X_test"]
    y_train = data["y_train"]
    y_test  = data["y_test"]
    feat_names = data["feature_names"]

    # ── 2. Cross-validation ───────────────────────────────────────────────────
    print(f"\nCross-validating ({CV_FOLDS}-fold)...")
    clf_cv = RandomForestClassifier(**RF_PARAMS)
    cv     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf_cv, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

    print(f"  CV F1 scores : {[round(s, 4) for s in cv_scores]}")
    print(f"  Mean F1      : {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})")

    # ── 3. Final model ────────────────────────────────────────────────────────
    print("\nTraining final model on full training set...")
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)

    # ── 4. Evaluation ─────────────────────────────────────────────────────────
    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_proba)

    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(f"  True Legit  (TN): {cm[0,0]:4d}   False Phish (FP): {cm[0,1]:4d}")
    print(f"  False Legit (FN): {cm[1,0]:4d}   True Phish  (TP): {cm[1,1]:4d}")

    # ── 5. Feature importance ─────────────────────────────────────────────────
    importances = clf.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    print("\nTop 10 most important features:")
    print(f"  {'Feature':<30} Importance")
    print("  " + "-" * 44)
    for rank, idx in enumerate(sorted_idx[:10], 1):
        print(f"  {rank:>2}. {feat_names[idx]:<28} {importances[idx]:.4f}")

    # ── 6. Save ───────────────────────────────────────────────────────────────
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
    print(f"\nModel saved → {model_path}")

    return clf


def load_model(model_path: str = "phishing_model.pkl") -> RandomForestClassifier:
    """Load a previously saved model."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    train_model(
        csv_path="phishing_dataset.csv",
        model_path="phishing_model.pkl",
        scaler_path="scaler.pkl",
    )
