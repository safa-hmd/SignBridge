
import json
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "ai-service" / "data" / "raw" / "MS-ASL"

SPLITS = {
    "Train": "MSASL_train.json",
    "Validation": "MSASL_val.json",
    "Test": "MSASL_test.json"
}


def load_json(filename):
    file_path = DATASET_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def analyze_split(name, samples):

    labels = Counter()
    signers = set()
    durations = []
    invalid_urls = 0
    video_ids = []

    for sample in samples:

        labels[sample["clean_text"]] += 1

        if sample.get("signer_id") is not None:
            signers.add(sample["signer_id"])

        duration = sample["end_time"] - sample["start_time"]
        durations.append(duration)

        url = sample.get("url", "")
        parsed_url = urlparse(url if "://" in url else "https://" + url)

        if parsed_url.netloc not in ["youtube.com", "www.youtube.com", "youtu.be"]:
            invalid_urls += 1

        video_id = parsed_url.query
        video_ids.append(url)

    average_duration = (
        sum(durations) / len(durations) if durations else 0
    )

    print(f"\n========== {name} ==========")
    print("Samples:", len(samples))
    print("Unique classes:", len(labels))
    print("Unique signers:", len(signers))
    print("Average duration:", round(average_duration, 2), "seconds")
    print("Invalid URL formats:", invalid_urls)

    print("\nTop 10 most frequent signs:")

    for sign, count in labels.most_common(10):
        print(f"{sign}: {count}")

    print("\nTotal unique URL strings:", len(set(video_ids)))


def main():

    total_classes = set()

    for split_name, filename in SPLITS.items():

        samples = load_json(filename)

        analyze_split(split_name, samples)

        for sample in samples:
            total_classes.add(sample["clean_text"])

    print("\n========== GLOBAL SUMMARY ==========")
    print("Total unique classes:", len(total_classes))


if __name__ == "__main__":
    main()
