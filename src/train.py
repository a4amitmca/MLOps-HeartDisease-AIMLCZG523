
from pathlib import Path
import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/heart_disease_cleaned.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_DB = ROOT / "mlflow.db"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# 2. Main training function
# --------------------------------------------------

def main():

    print("=" * 65)
    print("HEART DISEASE - MLOPS MODEL TRAINING")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    if "target" not in df.columns:
        raise ValueError("Target column is missing.")

    X = df.drop(columns=["target"])
    y = df["target"].astype(int)

    print("\nDataset shape:", df.shape)
    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    # --------------------------------------------------
    # 3. Feature groups
    # --------------------------------------------------

    categorical = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "ca",
        "thal"
    ]

    numerical = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak"
    ]

    expected_columns = set(categorical + numerical)

    if set(X.columns) != expected_columns:
        raise ValueError(
            f"Unexpected feature columns: {list(X.columns)}"
        )

    # --------------------------------------------------
    # 4. Preprocessing pipeline
    # --------------------------------------------------

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical)
    ])

    # --------------------------------------------------
    # 5. Train-test split
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # --------------------------------------------------
    # 6. Classification algorithms
    # --------------------------------------------------

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=5,
            random_state=RANDOM_STATE
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            random_state=RANDOM_STATE
        ),

        "SVM": SVC(
            probability=True,
            random_state=RANDOM_STATE
        ),

        "GradientBoosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }

    # --------------------------------------------------
    # 7. MLflow configuration
    # --------------------------------------------------

    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        "Heart_Disease_Classification"
    )

    results = []
    trained_models = {}

    # --------------------------------------------------
    # 8. Train and evaluate models
    # --------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 65)
        print(f"TRAINING MODEL: {name}")
        print("=" * 65)

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", model)
        ])

        with mlflow.start_run(run_name=name):

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),
                "precision": float(
                    precision_score(
                        y_test, predictions, zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test, predictions, zero_division=0
                    )
                ),
                "f1_score": float(
                    f1_score(
                        y_test, predictions, zero_division=0
                    )
                ),
                "roc_auc": float(
                    roc_auc_score(y_test, probabilities)
                )
            }

            # Log parameters
            mlflow.log_param("model", name)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("test_size", TEST_SIZE)
            mlflow.log_param("training_records", len(X_train))
            mlflow.log_param("testing_records", len(X_test))

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model with explicitly reviewed trusted types
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree",
                    "numpy.dtype"
                ]
            )

            results.append({
                "model": name,
                **metrics
            })

            trained_models[name] = pipeline

            print("\nEvaluation metrics:")
            print(json.dumps(metrics, indent=4))

            print("\nClassification report:")
            print(
                classification_report(
                    y_test,
                    predictions,
                    zero_division=0
                )
            )

            print("\nConfusion matrix:")
            print(confusion_matrix(y_test, predictions))

    # --------------------------------------------------
    # 9. Model comparison
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False
    ).reset_index(drop=True)

    comparison_file = MODEL_DIR / "model_comparison.csv"

    results_df.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    # --------------------------------------------------
    # 10. Best model selection
    # --------------------------------------------------

    best_model_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    best_model_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(
        best_model,
        best_model_path
    )

    best_model_info = {
        "best_model": best_model_name,
        "selection_metric": "roc_auc",
        "metrics": results_df.iloc[0].drop(
            labels=["model"]
        ).to_dict(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE
    }

    info_file = MODEL_DIR / "best_model_info.json"

    with open(info_file, "w") as file:
        json.dump(best_model_info, file, indent=4)

    # --------------------------------------------------
    # 11. Final summary
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("BEST MODEL SELECTED")
    print("=" * 65)

    print("Model:", best_model_name)
    print("ROC-AUC:", results_df.iloc[0]["roc_auc"])

    print("\nSaved files:")
    print(comparison_file)
    print(best_model_path)
    print(info_file)

    print("\nMLflow database:")
    print(MLFLOW_DB)

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
