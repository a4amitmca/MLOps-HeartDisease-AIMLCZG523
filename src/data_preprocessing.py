
"""
Heart Disease Dataset - Data Cleaning and Preprocessing

Source: UCI Heart Disease Dataset
Subset: Cleveland
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data/raw/processed.cleveland.data"
OUTPUT_FILE = PROJECT_ROOT / "data/processed/heart_disease_cleaned.csv"

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

# Continuous numerical features
NUMERIC_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

# Categorical/discrete coded features
CATEGORICAL_COLUMNS = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]


def preprocess_data():

    print("=" * 60)
    print("HEART DISEASE DATA PREPROCESSING")
    print("=" * 60)

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

    # Load original dataset
    df = pd.read_csv(
        RAW_FILE,
        header=None,
        names=COLUMNS,
        na_values=["?"],
    )

    print("\nOriginal dataset shape:", df.shape)

    # Convert all columns to numeric
    for column in COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Missing value report before cleaning
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Handle missing values
    for column in NUMERIC_COLUMNS:
        df[column] = df[column].fillna(df[column].median())

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].fillna(df[column].mode()[0])

    # Remove duplicate records if present
    duplicates = df.duplicated().sum()
    print("\nDuplicate records:", duplicates)

    df = df.drop_duplicates().copy()

    # Convert target to binary classification
    # 0 = No heart disease
    # 1,2,3,4 = Heart disease present
    df["target"] = (df["num"] > 0).astype(int)

    # Remove original target column
    df = df.drop(columns=["num"])

    # Validate cleaned dataset
    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values remain after preprocessing.")

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError("Invalid target values found.")

    if len(df) == 0:
        raise ValueError("Cleaned dataset is empty.")

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nFinal dataset shape:", df.shape)

    print("\nTarget class distribution:")
    print(df["target"].value_counts().sort_index())

    print("\nTarget percentages:")
    print(
        (df["target"].value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    print("\nCleaned dataset saved to:")
    print(OUTPUT_FILE)

    print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    preprocess_data()
