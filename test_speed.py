import os
import time

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

from fraud_service.scoring.ml.inference import FraudInferenceEngine

engine = FraudInferenceEngine(
    model_path=os.path.join(CURRENT_DIR, "models", "fraud_model.h5"),
    scaler_path=os.path.join(CURRENT_DIR, "models", "scaler.joblib"),
)
features = [0.0] * 28 + [150.0]
engine.predict(features)
started = time.perf_counter()
for _ in range(100):
    engine.predict(features)
elapsed = time.perf_counter() - started
print(f"Average inference time: {(elapsed / 100) * 1000:.2f}ms")
