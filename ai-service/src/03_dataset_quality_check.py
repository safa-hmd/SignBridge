
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT / "ai-service" / "data" / "raw" / "MS-ASL"
)

FILES = {
    "Train": "MSASL_train.json",
    "Validation": "MSASL_val.json",
    "Test": "MSASL_test.json"
}


def load_json(filename):
    path = DATASET_DIR / filename

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_video_id(url):
    if not url:
        return None

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        return parse_qs(parsed.query).get("v", [None])[0]

    if host == "youtu.be":
        return parsed.path.strip("/").split("/")[0]

    return None


def analyze_data(datasets):

    split_classes = {}
    split_video_ids = {}
    split_signers = {}
    label_to_text = defaultdict(set)

    print("\n========== CLASS DISTRIBUTION ==========")

    for split_name, samples in datasets.items():

        class_counts = Counter()
        video_ids = set()
        signers = set()

        for sample in samples:

            label = sample.get("label")
            text = sample.get("clean_text")

            class_counts[label] += 1
            label_to_text[label].add(text)

            video_id = get_video_id(sample.get("url"))

            if video_id:
                video_ids.add(video_id)

            signer = sample.get("signer_id")

            if signer is not None:
                signers.add(signer)

        split_classes[split_name] = set(class_counts.keys())
        split_video_ids[split_name] = video_ids
        split_signers[split_name] = signers

        print(f"\n{split_name}")
        print("Classes:", len(class_counts))
        print("Minimum samples per class:", min(class_counts.values()))
        print("Maximum samples per class:", max(class_counts.values()))
        print("Median samples per class:", sorted(class_counts.values())[len(class_counts) // 2])
        print("Unique video IDs:", len(video_ids))
        print("Unique signers:", len(signers))

    print("\n========== CLASS OVERLAP ==========")

    train_classes = split_classes["Train"]
    val_classes = split_classes["Validation"]
    test_classes = split_classes["Test"]

    print("Train ∩ Validation:", len(train_classes & val_classes))
    print("Train ∩ Test:", len(train_classes & test_classes))
    print("Validation ∩ Test:", len(val_classes & test_classes))
    print("Classes in all splits:", len(train_classes & val_classes & test_classes))

    print("\n========== VIDEO OVERLAP ==========")

    train_videos = split_video_ids["Train"]
    val_videos = split_video_ids["Validation"]
    test_videos = split_video_ids["Test"]

    print("Train ∩ Validation:", len(train_videos & val_videos))
    print("Train ∩ Test:", len(train_videos & test_videos))
    print("Validation ∩ Test:", len(val_videos & test_videos))

    print("\n========== SIGNER OVERLAP ==========")

    train_signers = split_signers["Train"]
    val_signers = split_signers["Validation"]
    test_signers = split_signers["Test"]

    print("Train ∩ Validation:", len(train_signers & val_signers))
    print("Train ∩ Test:", len(train_signers & test_signers))
    print("Validation ∩ Test:", len(val_signers & test_signers))

    print("\n========== LABEL CONSISTENCY ==========")

    inconsistent_labels = {
        label: texts
        for label, texts in label_to_text.items()
        if len(texts) > 1
    }

    print("Labels with multiple clean_text values:", len(inconsistent_labels))

    for label, texts in list(inconsistent_labels.items())[:10]:
        print(label, texts)


def main():

    datasets = {}

    for split_name, filename in FILES.items():
        datasets[split_name] = load_json(filename)

    analyze_data(datasets)


if __name__ == "__main__":
    main()
