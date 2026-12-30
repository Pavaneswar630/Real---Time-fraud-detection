# Fraud model comparison

The comparison script uses a fixed stratified 70/15/15 train/validation/test split
(`random_state=42`) and a shared decision threshold (default `0.5`). MLflow records
PR-AUC, ROC-AUC, F1, precision, and recall for both validation and test data. The
TensorFlow MLP is optional; install the project's TensorFlow dependency to include it.

## Real-data run

The result below was produced from the Kaggle Credit Card Fraud Detection data in
`data/creditcard.csv` (284,807 rows, 492 fraud examples), using `V1`–`V28` and `Amount`
as features. It is an XGBoost run only; TensorFlow was not installed in the isolated ML
environment, so no MLP result is reported. The downloaded CSV and generated feature
matrix are intentionally not committed.

The run used MLflow 2.22.5, XGBoost 3.5.0, scikit-learn 1.10.0, and NumPy 2.6.0.

| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.8331 | 0.9827 | 0.7895 | 0.8108 | 0.8000 |
| Test | 0.8382 | 0.9671 | 0.8356 | 0.8243 | 0.8299 |

All thresholded metrics use `0.5`. Use the commands below to reproduce the run; install
the project's root requirements as well if you want the optional TensorFlow comparison.

```powershell
python -m pip install -r ml/requirements-ml.txt
python -c "import numpy as np, pandas as pd; df = pd.read_csv('data/creditcard.csv'); cols = [f'V{i}' for i in range(1, 29)] + ['Amount']; np.savez_compressed('data/fraud_features.npz', X=df[cols].to_numpy(dtype=np.float32), y=df['Class'].to_numpy(dtype=np.int32))"
python ml/train_and_compare.py --data-npz data/fraud_features.npz
mlflow ui --backend-store-uri ./mlruns --port 5000
```

The run writes a local metrics summary to `ml/latest_comparison.json`; `mlruns/`, the
summary, and the generated feature matrix are ignored by Git.
