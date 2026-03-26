"""
train_model.py
--------------
Trains a Random Forest classifier for fraud detection.
Uses class_weight='balanced' to handle the heavily imbalanced fraud dataset.
Saves the trained model to disk using joblib.
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def train_fraud_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_output_path: str = 'models/basic_fraud_model.pkl',
    n_estimators: int = 100,
    random_state: int = 42
) -> RandomForestClassifier:
    """
    Train a balanced Random Forest classifier on the fraud dataset.

    Parameters
    ----------
    X_train : np.ndarray
        Scaled training feature matrix.
    y_train : np.ndarray
        Binary training labels (0 = legit, 1 = fraud).
    model_output_path : str
        File path to save the trained model (default: 'models/basic_fraud_model.pkl').
    n_estimators : int
        Number of trees in the forest (default: 100).
    random_state : int
        Random seed for reproducibility (default: 42).

    Returns
    -------
    model : RandomForestClassifier
        The trained classifier.
    """
    print(f"[train_model] Training RandomForestClassifier with {n_estimators} estimators...")

    # Initialize classifier with class balancing to handle fraud imbalance
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight='balanced',   # Automatically adjust weights inversely to class frequency
        random_state=random_state,
        n_jobs=-1                  # Use all available CPU cores
    )

    # Fit the model on training data
    model.fit(X_train, y_train)
    print("[train_model] Training complete.")

    # Ensure output directory exists before saving
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)

    # Persist the trained model to disk
    joblib.dump(model, model_output_path)
    print(f"[train_model] Model saved to: {model_output_path}")

    return model
