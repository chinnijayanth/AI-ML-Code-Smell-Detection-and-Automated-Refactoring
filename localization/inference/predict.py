import sys
import os

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# ---------------------------------------
# Load Model
# ---------------------------------------

model = AutoModelForTokenClassification.from_pretrained(
    "outputs/localization_model"
)

tokenizer = AutoTokenizer.from_pretrained(
    "microsoft/codebert-base"
)

model.to(device)
model.eval()

print("Localization Model Loaded Successfully")

# ---------------------------------------
# Input Code
# ---------------------------------------

code = """
import pandas as pd

df = pd.read_csv("sample.csv")

for index, row in df.iterrows():
    df.loc[index, "new"] = row["old"] * 2

print(df.head())
"""

print("\n========== Input Code ==========\n")
print(code)

# ---------------------------------------
# Split into lines
# ---------------------------------------

lines = code.strip().split("\n")

print("\n========== Line Predictions ==========\n")

# ---------------------------------------
# Predict line by line
# ---------------------------------------

for line_number, line in enumerate(lines, start=1):

    if line.strip() == "":
        continue

    encoding = tokenizer(
        line,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    predictions = torch.argmax(
        outputs.logits,
        dim=-1
    )

    predictions = predictions.squeeze().cpu().tolist()

    # Ignore special tokens
    predictions = predictions[1:-1]

    # If ANY token is smelly -> line is smelly
    line_prediction = "SMELLY" if 1 in predictions else "CLEAN"

    print(f"Line {line_number:2d} --> {line_prediction}")
    print(f"    {line}")
    print()