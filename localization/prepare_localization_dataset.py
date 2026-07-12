import json
from pathlib import Path

# -----------------------------
# Load merged dataset
# -----------------------------
dataset_path = Path("dataset/merged.json")

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print(f"Total Samples: {len(dataset)}")

# -----------------------------
# Create localization dataset
# -----------------------------
localization_dataset = []

for sample in dataset:

    code = sample["code_smell_code"]

    lines = code.split("\n")

    smelly_lines = sample["smell_location"]["smelly_lines"]

    labels = []

    for i in range(1, len(lines) + 1):

        if i in smelly_lines:
            labels.append(1)
        else:
            labels.append(0)

    localization_dataset.append({

        "smell_type": sample["smell_type"],

        "lines": lines,

        "labels": labels

    })

print("Localization samples created:", len(localization_dataset))
output_path = Path("localization/localization_dataset.json")

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(localization_dataset, f, indent=4)

print("Localization dataset saved successfully!")