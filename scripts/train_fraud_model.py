#!/usr/bin/env python3
"""Train and evaluate the fraud model on Kaggle's Credit Card Fraud dataset."""

import os
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.h5"
SCALER_PATH = MODEL_DIR / "scaler.joblib"

import sys

sys.path.insert(0, str(ROOT_DIR / "fraud_service"))

from scoring.ml.feature_schema import FEATURE_COLUMNS


SEED = 42


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download Kaggle's "
            "mlg-ulb/creditcardfraud dataset into data/creditcard.csv first."
        )

    import joblib
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    tf.keras.utils.set_random_seed(SEED)
    df = pd.read_csv(DATA_PATH)
    required_columns = set(FEATURE_COLUMNS) | {"Class", "Time"}
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if df["Class"].isna().any() or not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only non-null binary labels 0 and 1.")

    X = df.loc[:, list(FEATURE_COLUMNS)]
    y = df["Class"].to_numpy(dtype=np.int32)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    negative_count, positive_count = np.bincount(y_train, minlength=2)
    if positive_count == 0:
        raise ValueError("Training split contains no fraud examples.")
    class_weight = {0: 1.0, 1: float(negative_count / positive_count)}

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(len(FEATURE_COLUMNS),)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    model.fit(
        X_train_s,
        y_train,
        validation_data=(X_val_s, y_val),
        epochs=10,
        batch_size=1024,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=2, restore_best_weights=True, monitor="val_loss"
            )
        ],
        verbose=1,
    )

    y_prob = model.predict(X_test_s, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(np.int32)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, y_prob):.4f}")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH, include_optimizer=False)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved model:  {MODEL_PATH}")
    print(f"Saved scaler: {SCALER_PATH}")
    print(f"Feature order: {', '.join(FEATURE_COLUMNS)}")
    print(
        f"Split sizes: train={len(y_train)}, validation={len(y_val)}, "
        f"test={len(y_test)}"
    )


if __name__ == "__main__":
    main()
