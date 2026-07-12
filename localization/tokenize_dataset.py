import json
from pathlib import Path
from transformers import AutoTokenizer

# -----------------------------
# Load CodeBERT Tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")

# -----------------------------
# Load Training Dataset
# -----------------------------
dataset_path = Path("localization/train.json")

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print(f"Training Samples: {len(dataset)}")

# -----------------------------
# Take one sample
# -----------------------------
sample = dataset[0]

print("\nSmell Type:", sample["smell_type"])

# Join lines into one code snippet
code = "\n".join(sample["lines"])

print("\nOriginal Code:\n")
print(code)

# -----------------------------
# Tokenize
# -----------------------------
encoding = tokenizer(
    code,
    padding="max_length",
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

print("\nTokenizer Output Keys:")
print(encoding.keys())

print("\nInput IDs Shape:")
print(encoding["input_ids"].shape)

print("\nAttention Mask Shape:")
print(encoding["attention_mask"].shape)

print("\nFirst 30 Token IDs:")
print(encoding["input_ids"][0][:30])