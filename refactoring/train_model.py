import torch
from torch.utils.data import DataLoader

from transformers import (
    AutoModelForSeq2SeqLM,
    AdamW
)

from dataset import RefactoringDataset


# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


# ---------------------------------------
# Dataset
# ---------------------------------------

train_dataset = RefactoringDataset(
    "refactoring/train.json"
)

print("Training Samples:", len(train_dataset))


# ---------------------------------------
# DataLoader
# ---------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

print("DataLoader Created Successfully")


# ---------------------------------------
# Load CodeT5
# ---------------------------------------

model = AutoModelForSeq2SeqLM.from_pretrained(
    "Salesforce/codet5-base"
)

model.to(device)

print("CodeT5 Loaded Successfully")


# ---------------------------------------
# Optimizer
# ---------------------------------------

optimizer = AdamW(
    model.parameters(),
    lr=5e-5
)

print("Optimizer Created Successfully")


# ---------------------------------------
# Training
# ---------------------------------------

epochs = 3

model.train()

for epoch in range(epochs):

    print(f"\n========== Epoch {epoch+1}/{epochs} ==========\n")

    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(

            input_ids=input_ids,

            attention_mask=attention_mask,

            labels=labels

        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:

            print(
                f"Batch {batch_idx} | Loss = {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print()

    print(
        f"Average Epoch Loss : {avg_loss:.4f}"
    )

# ---------------------------------------
# Save Model
# ---------------------------------------

model.save_pretrained(
    "outputs/refactoring_model"
)

print()

print("Training Completed Successfully!")