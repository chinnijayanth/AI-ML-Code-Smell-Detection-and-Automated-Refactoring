import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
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

model = AutoModelForSeq2SeqLM.from_pretrained(
    "outputs/refactoring_model"
)

tokenizer = AutoTokenizer.from_pretrained(
    "Salesforce/codet5-base"
)

model.to(device)

model.eval()

print("Refactoring Model Loaded Successfully")

# ---------------------------------------
# Input Smelly Code
# ---------------------------------------

smelly_code = """
for index, row in df.iterrows():
    df.loc[index, "new"] = row["old"] * 2
"""

print("\n========== Input Code ==========\n")
print(smelly_code)

# ---------------------------------------
# Tokenize
# ---------------------------------------

encoding = tokenizer(

    smelly_code,

    return_tensors="pt",

    truncation=True,

    padding="max_length",

    max_length=512

)

input_ids = encoding["input_ids"].to(device)

attention_mask = encoding["attention_mask"].to(device)

# ---------------------------------------
# Generate Refactored Code
# ---------------------------------------

with torch.no_grad():

    generated_ids = model.generate(

        input_ids=input_ids,

        attention_mask=attention_mask,

        max_length=512,

        num_beams=4,

        early_stopping=True

    )

refactored_code = tokenizer.decode(

    generated_ids[0],

    skip_special_tokens=True

)

print("\n========== Refactored Code ==========\n")

print(refactored_code)