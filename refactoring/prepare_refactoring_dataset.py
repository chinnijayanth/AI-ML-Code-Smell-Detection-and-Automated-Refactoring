import json
import random
import os

# ---------------------------------------
# Load merged dataset
# ---------------------------------------

with open("dataset/merged.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total Samples:", len(data))

# ---------------------------------------
# Create Refactoring Dataset
# ---------------------------------------

dataset = []

missing_refactoring = 0

for sample in data:

    # Skip samples that don't have refactoring code
    if "refactoring_code" not in sample:

        missing_refactoring += 1

        print("\nSkipping Sample")
        print("Available Keys:", list(sample.keys()))

        continue

    # Skip if refactoring code is empty
    if sample["refactoring_code"] is None:
        missing_refactoring += 1
        continue

    if str(sample["refactoring_code"]).strip() == "":
        missing_refactoring += 1
        continue

    dataset.append({

        "smell_type": sample.get("smell_type", "Unknown"),

        "input": sample["code_smell_code"],

        "target": sample["refactoring_code"]

    })

print()
print("Valid Refactoring Samples :", len(dataset))
print("Skipped Samples           :", missing_refactoring)

# ---------------------------------------
# Shuffle Dataset
# ---------------------------------------

random.seed(42)

random.shuffle(dataset)

# ---------------------------------------
# Train / Validation / Test Split
# ---------------------------------------

total = len(dataset)

train_size = int(0.8 * total)

validation_size = int(0.1 * total)

train_data = dataset[:train_size]

validation_data = dataset[
    train_size:train_size + validation_size
]

test_data = dataset[
    train_size + validation_size:
]

# ---------------------------------------
# Create Folder
# ---------------------------------------

os.makedirs("refactoring", exist_ok=True)

# ---------------------------------------
# Save Files
# ---------------------------------------

with open(
    "refactoring/train.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(train_data, f, indent=4)

with open(
    "refactoring/validation.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(validation_data, f, indent=4)

with open(
    "refactoring/test.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(test_data, f, indent=4)

# ---------------------------------------
# Summary
# ---------------------------------------

print()
print("========== Dataset Summary ==========")
print()

print("Train Samples      :", len(train_data))
print("Validation Samples :", len(validation_data))
print("Test Samples       :", len(test_data))

print()
print("Refactoring Dataset Created Successfully!")