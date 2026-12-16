
import json
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "ai-service"
    / "data"
    / "raw"
    / "MS-ASL"
)

FILES = [
    "MSASL_train.json",
    "MSASL_val.json",
    "MSASL_test.json",
]

def load_dataset(filename):
    file_path = DATASET_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def main():
    for filename in FILES:
        data = load_dataset(filename)

        print(f"\nDataset: {filename}")
        print(f"Number of samples: {len(data)}")

        if data:
            print("First sample:")
            print(json.dumps(data[0], indent=4))


if __name__ == "__main__":
    main()
