import unittest

import numpy as np

from train_and_compare import eval_predictions


class EvalPredictionsTests(unittest.TestCase):
    def test_reports_ranking_and_threshold_metrics(self) -> None:
        metrics = eval_predictions(
            np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5
        )

        self.assertAlmostEqual(metrics["pr_auc"], 5 / 6)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_rejects_invalid_threshold_and_array_shapes(self) -> None:
        y_true = np.array([0, 1])
        probs = np.array([0.2, 0.8])
        with self.assertRaises(ValueError):
            eval_predictions(y_true, probs, threshold=1.1)
        with self.assertRaises(ValueError):
            eval_predictions(y_true.reshape(1, 2), probs)


if __name__ == "__main__":
    unittest.main()
