"""Generate the bundled, seeded synthetic demonstration datasets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.data_loader import generate_sample_datasets


if __name__ == "__main__":
    for dataset_path in generate_sample_datasets():
        print(f"Generated {dataset_path}")
