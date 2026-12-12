
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/best_model.joblib")

def test_model_file_exists():
    assert MODEL_PATH.exists()

def test_model_can_be_loaded():
    model = joblib.load(MODEL_PATH)
    assert model is not None

def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1
    }])

    prediction = model.predict(sample)

    assert prediction[0] in [0, 1]
