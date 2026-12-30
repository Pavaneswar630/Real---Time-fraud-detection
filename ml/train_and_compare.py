import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.xgboost
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEED = 42


def eval_predictions(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    if y_true.ndim != 1 or probs.ndim != 1 or len(y_true) != len(probs):
        raise ValueError(
            "y_true and probs must be one-dimensional arrays of equal length."
        )

    preds = (probs >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }


def log_split_metrics(prefix: str, metrics: dict[str, float]) -> None:
    mlflow.log_metrics({f"{prefix}_{name}": value for name, value in metrics.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-npz", required=True, help="Path to .npz with X and y arrays"
    )
    parser.add_argument("--experiment", default="fraud-scoring-experiments")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--out-json", default="ml/latest_comparison.json")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    with np.load(args.data_npz, allow_pickle=False) as bundle:
        if "X" not in bundle or "y" not in bundle:
            raise ValueError("The NPZ file must contain arrays named 'X' and 'y'.")
        X, y = bundle["X"], bundle["y"]
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must be 1D with the same number of rows.")
    if not np.array_equal(np.unique(y), np.array([0, 1])):
        raise ValueError("y must contain both binary labels 0 and 1.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    if positive_count == 0:
        raise ValueError("The training split contains no positive examples.")
    scale_pos_weight = negative_count / positive_count

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    xgb_params: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "random_state": SEED,
        "n_jobs": -1,
    }
    results: dict[str, dict[str, dict[str, float]]] = {}

    with mlflow.start_run(run_name="xgboost-baseline"):
        clf = xgb.XGBClassifier(
            **xgb_params, scale_pos_weight=scale_pos_weight
        )
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        val_metrics = eval_predictions(
            y_val, clf.predict_proba(X_val)[:, 1], args.threshold
        )
        test_metrics = eval_predictions(
            y_test, clf.predict_proba(X_test)[:, 1], args.threshold
        )
        mlflow.log_params(
            {
                **xgb_params,
                "scale_pos_weight": scale_pos_weight,
                "threshold": args.threshold,
            }
        )
        log_split_metrics("val", val_metrics)
        log_split_metrics("test", test_metrics)
        mlflow.xgboost.log_model(clf, artifact_path="model")
        results["xgboost_baseline"] = {
            "validation": val_metrics,
            "test": test_metrics,
        }

    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow is not installed; skipped the TensorFlow MLP comparison.")
    else:
        tf.keras.utils.set_random_seed(SEED)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
        X_val_scaled = scaler.transform(X_val).astype(np.float32)
        X_test_scaled = scaler.transform(X_test).astype(np.float32)
        class_weight = {
            0: 1.0,
            1: scale_pos_weight,
        }

        with mlflow.start_run(run_name="tensorflow-mlp-comparison"):
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(X_train.shape[1],)),
                    tf.keras.layers.Dense(64, activation="relu"),
                    tf.keras.layers.Dropout(0.2),
                    tf.keras.layers.Dense(32, activation="relu"),
                    tf.keras.layers.Dense(1, activation="sigmoid"),
                ]
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss="binary_crossentropy",
                metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
            )
            model.fit(
                X_train_scaled,
                y_train,
                validation_data=(X_val_scaled, y_val),
                epochs=15,
                batch_size=256,
                class_weight=class_weight,
                verbose=0,
            )
            val_probs = model.predict(X_val_scaled, verbose=0).ravel()
            test_probs = model.predict(X_test_scaled, verbose=0).ravel()
            val_metrics = eval_predictions(y_val, val_probs, args.threshold)
            test_metrics = eval_predictions(y_test, test_probs, args.threshold)
            mlflow.log_params(
                {
                    "epochs": 15,
                    "batch_size": 256,
                    "optimizer": "adam_1e-3",
                    "threshold": args.threshold,
                }
            )
            log_split_metrics("val", val_metrics)
            log_split_metrics("test", test_metrics)
            results["tensorflow_mlp"] = {
                "validation": val_metrics,
                "test": test_metrics,
            }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
