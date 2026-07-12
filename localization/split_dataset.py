import json
from pathlib import Path
from sklearn.model_selection import train_test_split

# -----------------------------
# Load Localization Dataset
# -----------------------------

dataset_path = Path("localization/localization_dataset.json")

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print(f"Total Samples: {len(dataset)}")

# -----------------------------
# Extract smell labels
# -----------------------------

labels = [sample["smell_type"] for sample in dataset]

# -----------------------------
# First Split
# -----------------------------

train_data, temp_data = train_test_split(
    dataset,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Labels for remaining data

temp_labels = [sample["smell_type"] for sample in temp_data]

# -----------------------------
# Second Split
# -----------------------------

validation_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

print(f"Training Samples   : {len(train_data)}")
print(f"Validation Samples : {len(validation_data)}")
print(f"Testing Samples    : {len(test_data)}")

# -----------------------------
# Save
# -----------------------------

Path("localization/train.json").write_text(
    json.dumps(train_data, indent=4)
)

Path("localization/validation.json").write_text(
    json.dumps(validation_data, indent=4)
)

Path("localization/test.json").write_text(
    json.dumps(test_data, indent=4)
)

print("Datasets saved successfully!")