
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "ai-service" / "data" / "raw" / "MS-ASL"

FILES = {
    "Train": "MSASL_train.json",
    "Validation": "MSASL_val.json",
    "Test": "MSASL_test.json"
}


def load_data(filename):
    with open(DATASET_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def get_video_id(url):
    if not url:
        return None

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)

    if "youtube.com" in parsed.netloc:
        return parse_qs(parsed.query).get("v", [None])[0]

    if "youtu.be" in parsed.netloc:
        return parsed.path.strip("/").split("/")[0]

    return None


def main():
    datasets = {
        name: load_data(filename)
        for name, filename in FILES.items()
    }

    # 1. Investigate ambiguous labels
    label_texts = {}

    for split, samples in datasets.items():
        for sample in samples:
            label = sample["label"]
            text = sample.get("clean_text")

            label_texts.setdefault(label, set()).add(text)

    print("\n========== AMBIGUOUS LABELS ==========")

    ambiguous = {
        label: texts
        for label, texts in label_texts.items()
        if len(texts) > 1
    }

    for label, texts in ambiguous.items():
        print(f"\nLabel: {label}")
        print("Texts:", sorted(texts))

        for split, samples in datasets.items():
            examples = [
                s for s in samples
                if s["label"] == label
            ]

            if examples:
                print(f"\n{split}:")
                for sample in examples[:3]:
                    print(
                        "Text:", sample.get("clean_text"),
                        "| URL:", sample.get("url")
                    )

    # 2. Investigate duplicate videos
    print("\n========== DUPLICATE VIDEOS ==========")

    video_sets = {}

    for split, samples in datasets.items():
        video_sets[split] = {
            get_video_id(s.get("url"))
            for s in samples
            if get_video_id(s.get("url"))
        }

    pairs = [
        ("Train", "Validation"),
        ("Train", "Test"),
        ("Validation", "Test")
    ]

    for first, second in pairs:
        common = video_sets[first] & video_sets[second]

        print(f"\n{first} / {second}: {len(common)} duplicates")

        for video_id in sorted(common):
            print("https://www.youtube.com/watch?v=" + video_id)


if __name__ == "__main__":
    main()
