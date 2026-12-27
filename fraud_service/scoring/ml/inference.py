"""Strict loader and inference wrapper for the trained fraud model."""

import logging
import time
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from .feature_schema import FEATURE_COLUMNS

logger = logging.getLogger("fraud_scoring.ml")

MODEL_VERSION = "v2.0.0"


class FraudInferenceEngine:
    def __init__(self, model_path: str, scaler_path: str):
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.version = MODEL_VERSION

        for artifact_path in (self.model_path, self.scaler_path):
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Required fraud artifact not found: {artifact_path}")

        started = time.perf_counter()
        self.scaler = joblib.load(self.scaler_path)
        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        self._validate_artifacts()
        self.infer_fn = tf.function(
            self._predict_scaled,
            input_signature=[
                tf.TensorSpec(shape=[None, len(FEATURE_COLUMNS)], dtype=tf.float32)
            ],
        )
        self.infer_fn(tf.zeros([1, len(FEATURE_COLUMNS)], dtype=tf.float32))
        logger.info(
            "Loaded model and scaler in %.2fms from %s and %s",
            (time.perf_counter() - started) * 1000,
            self.model_path,
            self.scaler_path,
        )

    def _validate_artifacts(self) -> None:
        actual_features = tuple(getattr(self.scaler, "feature_names_in_", ()))
        if actual_features != FEATURE_COLUMNS:
            raise ValueError(
                "Scaler feature order does not match the serving schema: "
                f"expected {FEATURE_COLUMNS}, got {actual_features}"
            )
        if self.model.input_shape[-1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Model expects {self.model.input_shape[-1]} features; "
                f"serving schema has {len(FEATURE_COLUMNS)}."
            )

    def _predict_scaled(self, input_tensor):
        return self.model(input_tensor, training=False)

    def predict(self, feature_values: Sequence[float]) -> tuple[float, float]:
        """Return the fraud probability and inference latency in milliseconds."""
        started = time.perf_counter()
        scaled = self._scale(feature_values)
        prediction = self.infer_fn(tf.convert_to_tensor(scaled, dtype=tf.float32))
        probability = float(prediction[0][0].numpy())
        probability = max(0.0001, min(0.9999, probability))
        return round(probability, 4), round((time.perf_counter() - started) * 1000, 2)

    def predict_direct(self, feature_values: Sequence[float]) -> tuple[float, float]:
        """Run the uncompiled model.predict path for a controlled baseline."""
        started = time.perf_counter()
        scaled = self._scale(feature_values)
        prediction = self.model.predict(scaled, verbose=0)
        probability = max(0.0001, min(0.9999, float(prediction[0][0])))
        return round(probability, 4), round((time.perf_counter() - started) * 1000, 2)

    def _scale(self, feature_values: Sequence[float]) -> np.ndarray:
        values = np.asarray(feature_values, dtype=np.float64)
        if values.shape != (len(FEATURE_COLUMNS),):
            raise ValueError(
                f"Expected {len(FEATURE_COLUMNS)} features in order "
                f"{FEATURE_COLUMNS}, got shape {values.shape}."
            )
        feature_frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        return self.scaler.transform(feature_frame).astype(np.float32)
