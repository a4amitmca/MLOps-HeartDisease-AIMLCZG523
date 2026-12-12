
import pandas as pd
import pytest

from src import data_preprocessing as preprocessing


def test_preprocessing_cleans_data_and_creates_binary_target(tmp_path, monkeypatch):
    # Create a small sample dataset with missing values and duplicates
    sample_data = [
        [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1, 0],
        [67, 1, 2, 160, 286, 0, 2, 108, 1, 1.5, 1, 3, 3, 2],
        [55, 0, 1, 130, 250, 0, 1, 160, 0, 1.0, 1, 0, 2, 1],
        [60, 1, 3, 140, 260, 0, 0, 140, 0, 2.0, 1, 1, 2, 4],
        [55, 0, 1, 130, 250, 0, 1, 160, 0, 1.0, 1, 0, 2, 1],
    ]

    raw_file = tmp_path / "sample.data"
    output_file = tmp_path / "cleaned.csv"

    df = pd.DataFrame(sample_data)
    df.iloc[0, 3] = None  # Missing numeric value
    df.iloc[1, 12] = None  # Missing categorical value

    df.to_csv(raw_file, header=False, index=False, na_rep="?")

    monkeypatch.setattr(preprocessing, "RAW_FILE", raw_file)
    monkeypatch.setattr(preprocessing, "OUTPUT_FILE", output_file)

    preprocessing.preprocess_data()

    assert output_file.exists()

    cleaned = pd.read_csv(output_file)

    # Original target column should be replaced
    assert "num" not in cleaned.columns
    assert "target" in cleaned.columns

    # Target must contain only binary values
    assert set(cleaned["target"].unique()).issubset({0, 1})

    # Missing values should be handled
    assert cleaned.isnull().sum().sum() == 0

    # Duplicate records should be removed
    assert len(cleaned) == 4

    # Expected number of features plus target
    assert cleaned.shape[1] == 14
