"""
Scoring Application Configuration
================================
Loads the TensorFlow inference model into memory exactly once on application startup
to eliminate per-request disk I/O and graph compilation latency spikes.
"""

import os
import sys
import logging
from django.apps import AppConfig, apps as django_apps

logger = logging.getLogger("fraud_scoring.apps")


class ScoringConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "scoring"
    
    # Singleton model and compiled inference function held in memory.
    model = None
    infer_fn = None
    backend = "unknown"
    version = "v2.0.0"

    def ready(self):
        """
        Executed once when Django initializes application registry.
        Guarded against re-execution during development autoreload.
        """
        # Skip loading during migration generation or check commands to speed up CLI
        skip_commands = {"makemigrations", "migrate", "check", "collectstatic"}
        if len(sys.argv) > 1 and any(cmd in sys.argv for cmd in skip_commands):
            return

        # Avoid redundant loading in the parent watcher process when using runserver
        if os.environ.get("RUN_MAIN") != "true" and "runserver" in sys.argv:
            return

        if self.infer_fn is None and self.model is None:
            logger.info("Initializing Fraud Scoring Neural Network model in memory...")
            base_dir = os.path.dirname(os.path.abspath(__file__))
            repository_root = os.path.dirname(os.path.dirname(base_dir))
            model_dir = os.path.join(repository_root, "models")
            model_path = os.path.join(model_dir, "fraud_model.h5")
            scaler_path = os.path.join(model_dir, "scaler.joblib")

            try:
                import tensorflow as tf

                # Constrain internal thread pools to prevent CPU core thrashing under concurrent load
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)

                from scoring.ml.inference import FraudInferenceEngine

                self.model = FraudInferenceEngine(model_path, scaler_path)
                self.infer_fn = self.model.infer_fn
                self.version = self.model.version
                self.backend = f"tensorflow_{tf.__version__}"
                logger.info(
                    "Model successfully loaded and warmed up. Version: %s, Backend: %s",
                    self.version,
                    self.backend,
                )
            except Exception as exc:
                logger.exception(
                    "Required fraud model initialization failed; scoring startup "
                    "will stop rather than enable a fallback."
                )
                raise RuntimeError(
                    f"Could not load required fraud model/scaler from {model_dir}."
                ) from exc


def get_model():
    """Helper to access the pre-loaded singleton model instance."""
    app_config = django_apps.get_app_config("scoring")
    if app_config.model is None:
        # Strict initialization for commands/tests that skipped ready().
        from scoring.ml.inference import FraudInferenceEngine

        base_dir = os.path.dirname(os.path.abspath(__file__))
        repository_root = os.path.dirname(os.path.dirname(base_dir))
        model_dir = os.path.join(repository_root, "models")
        app_config.model = FraudInferenceEngine(
            model_path=os.path.join(model_dir, "fraud_model.h5"),
            scaler_path=os.path.join(model_dir, "scaler.joblib"),
        )
        app_config.infer_fn = app_config.model.infer_fn
        app_config.version = app_config.model.version
    return app_config.model
