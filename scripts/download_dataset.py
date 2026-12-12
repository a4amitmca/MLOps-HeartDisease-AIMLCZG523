
"""
Download the official UCI Heart Disease dataset.

Source: https://archive.ics.uci.edu/dataset/45/heart+disease
Dataset ID: 45
"""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

ARCHIVE_PATH = RAW_DIR / "heart_disease.zip"
DATA_FILE = RAW_DIR / "processed.cleveland.data"

def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading official UCI Heart Disease dataset...")

    urlretrieve(URL, ARCHIVE_PATH)

    print(f"Downloaded archive: {ARCHIVE_PATH}")

    with ZipFile(ARCHIVE_PATH, "r") as archive:
        matches = [
            name for name in archive.namelist()
            if name.endswith("processed.cleveland.data")
        ]

        if not matches:
            raise FileNotFoundError(
                "processed.cleveland.data not found in UCI archive"
            )

        with archive.open(matches[0]) as source:
            DATA_FILE.write_bytes(source.read())

    if DATA_FILE.stat().st_size == 0:
        raise ValueError("Downloaded dataset file is empty")

    print(f"Dataset saved: {DATA_FILE}")
    print(f"File size: {DATA_FILE.stat().st_size} bytes")
    print("Dataset acquisition completed successfully.")


if __name__ == "__main__":
    download_dataset()
