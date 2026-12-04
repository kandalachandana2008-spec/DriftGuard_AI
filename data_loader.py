"""CSV input and reproducible sample-data helpers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = PROJECT_ROOT / "data"


def _validate_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(f"{label} has no rows. Upload a CSV with at least one data row.")
    if frame.shape[1] == 0:
        raise ValueError(f"{label} has no columns.")

    cleaned = frame.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    if any(not column for column in cleaned.columns):
        raise ValueError(f"{label} contains a blank column name.")
    duplicated = cleaned.columns[cleaned.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(
            f"{label} contains duplicate column names after trimming whitespace: "
            + ", ".join(duplicated)
        )
    return cleaned


def load_csv(source: str | Path | BinaryIO, label: str = "CSV file") -> pd.DataFrame:
    """Read and validate a CSV path or file-like object."""
    try:
        frame = pd.read_csv(source)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not read {label}: {exc}") from exc
    return _validate_frame(frame, label)


def load_csv_bytes(content: bytes, label: str) -> pd.DataFrame:
    """Read uploaded CSV bytes without relying on a file pointer's current position."""
    return load_csv(BytesIO(content), label)


def load_sample_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the bundled, clearly synthetic demonstration datasets."""
    training_path = SAMPLE_DATA_DIR / "training_dataset.csv"
    incoming_path = SAMPLE_DATA_DIR / "incoming_dataset.csv"
    if not training_path.exists() or not incoming_path.exists():
        raise FileNotFoundError(
            "Bundled sample CSVs are missing. Run "
            "`python data\\generate_sample_data.py` from the project root."
        )
    return (
        load_csv(training_path, "training_dataset.csv"),
        load_csv(incoming_path, "incoming_dataset.csv"),
    )


def generate_sample_datasets(output_dir: Path = SAMPLE_DATA_DIR) -> tuple[Path, Path]:
    """Write deterministic synthetic examples with both shifted and stable features."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20251204)
    training_size = 1200
    incoming_size = 1000

    def make_frame(size: int, incoming: bool) -> pd.DataFrame:
        age = np.clip(rng.normal(39, 12, size), 18, 78).round().astype(int)
        income = rng.lognormal(np.log(54000), 0.42, size)
        amount = rng.lognormal(np.log(78), 0.62, size)
        if incoming:
            income *= 1.22
            amount *= 1.65
        purchase_frequency = rng.poisson(4.0, size)

        gender_probabilities = [0.50, 0.48, 0.02] if not incoming else [0.36, 0.62, 0.02]
        city_probabilities = [0.34, 0.27, 0.23, 0.16] if not incoming else [0.52, 0.20, 0.17, 0.11]
        category_probabilities = [0.42, 0.33, 0.25] if not incoming else [0.04, 0.90, 0.06]

        return pd.DataFrame(
            {
                "Age": age,
                "Income": income.round(2),
                "Transaction_Amount": amount.round(2),
                "Purchase_Frequency": purchase_frequency,
                "Gender": rng.choice(["Female", "Male", "Other"], size, p=gender_probabilities),
                "City": rng.choice(
                    ["Seattle", "Austin", "Chicago", "Boston"], size, p=city_probabilities
                ),
                "Product_Category": rng.choice(
                    ["Electronics", "Home", "Apparel"], size, p=category_probabilities
                ),
            }
        )

    training_path = output_dir / "training_dataset.csv"
    incoming_path = output_dir / "incoming_dataset.csv"
    make_frame(training_size, incoming=False).to_csv(training_path, index=False)
    make_frame(incoming_size, incoming=True).to_csv(incoming_path, index=False)
    return training_path, incoming_path
