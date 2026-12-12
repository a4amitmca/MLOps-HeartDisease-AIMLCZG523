
import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"
INFO_PATH = ROOT / "models" / "best_model_info.json"

# Load trained model
model = joblib.load(MODEL_PATH)

with open(INFO_PATH, "r") as f:
    model_info = json.load(f)

app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting heart disease using a trained ML model",
    version="1.0.0"
)

# Input schema
class HeartDiseaseInput(BaseModel):
    age: float = Field(..., ge=1, le=120)
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API is running",
        "model": model_info["best_model"]
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: HeartDiseaseInput):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    return {
        "prediction": prediction,
        "prediction_label": (
            "Heart Disease" if prediction == 1 else "No Heart Disease"
        ),
        "probability": round(probability, 4),
        "model": model_info["best_model"]
    }
