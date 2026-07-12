import sys
import os

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import torch
from torch.utils.data import DataLoader

from transformers import AutoModelForTokenClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from localization.dataset import LocalizationDataset


# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


# ---------------------------------------
# Validation Dataset
# ---------------------------------------

val_dataset = LocalizationDataset(
    "localization/validation.json"
)

print("Validation Samples:", len(val_dataset))


val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)


# ---------------------------------------
# Load Trained Model
# ---------------------------------------

model = AutoModelForTokenClassification.from_pretrained(
    "outputs/localization_model"
)

model.to(device)

model.eval()

print("Localization Model Loaded Successfully")


# ---------------------------------------
# Lists to Store Results
# ---------------------------------------

all_predictions = []
all_labels = []


# ---------------------------------------
# Evaluation
# ---------------------------------------

with torch.no_grad():

    for batch in val_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits

        predictions = torch.argmax(logits, dim=-1)

        predictions = predictions.cpu().numpy()
        labels = labels.cpu().numpy()

        # Ignore Padding Labels (-100)

        for pred, label in zip(predictions, labels):

            for p, l in zip(pred, label):

                if l != -100:

                    all_predictions.append(p)
                    all_labels.append(l)


# ---------------------------------------
# Metrics
# ---------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions
)

recall = recall_score(
    all_labels,
    all_predictions
)

f1 = f1_score(
    all_labels,
    all_predictions
)

print("\n========== Evaluation Results ==========\n")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")