
import json
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"
INFO_PATH = ROOT / "models" / "best_model_info.json"

# Load trained model
model = joblib.load(MODEL_PATH)

# Load best model information
with open(INFO_PATH, "r") as f:
    model_info = json.load(f)

print("Best Model:", model_info["best_model"])
print("Selection Metric:", model_info["selection_metric"])
print("Model Metrics:", model_info["metrics"])

# Load test data
data = pd.read_csv(ROOT / "data" / "processed" / "heart_disease_cleaned.csv")

# Use the same 20% stratified test split as training
from sklearn.model_selection import train_test_split

X = data.drop(columns=["target"])
y = data["target"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Generate predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

results = X_test.copy()
results["actual"] = y_test.values
results["predicted"] = predictions
results["probability"] = probabilities

output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

results.to_csv(output_dir / "predictions.csv", index=False)

print("\nPrediction Results:")
print(results.head(10))
print("\nPredictions saved to outputs/predictions.csv")
