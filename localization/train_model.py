import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from dataset import LocalizationDataset
from transformers import AutoModelForTokenClassification

# ---------------------------------------
# Select Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# ---------------------------------------
# Load Dataset
# ---------------------------------------

train_dataset = LocalizationDataset(
    "localization/train.json"
)

print("Training Samples:", len(train_dataset))

# ---------------------------------------
# Create DataLoader
# ---------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

print("DataLoader Created Successfully")

# ---------------------------------------
# Load CodeBERT
# ---------------------------------------

model = AutoModelForTokenClassification.from_pretrained(
    "microsoft/codebert-base",
    num_labels=2
)

model.to(device)

print("CodeBERT Loaded Successfully")

# ---------------------------------------
# Optimizer
# ---------------------------------------

optimizer = AdamW(
    model.parameters(),
    lr=2e-5
)

# Put model into training mode
model.train()

# ---------------------------------------
# Number of Epochs
# ---------------------------------------

epochs = 3

# ---------------------------------------
# Training Loop
# ---------------------------------------

for epoch in range(epochs):

    print(f"\n========== Epoch {epoch+1}/{epochs} ==========\n")

    epoch_loss = 0.0

    for batch_idx, batch in enumerate(train_loader):

        # ---------------------------------------
        # Move batch to device
        # ---------------------------------------

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # ---------------------------------------
        # Clear old gradients
        # ---------------------------------------

        optimizer.zero_grad()

        # ---------------------------------------
        # Forward Pass
        # ---------------------------------------

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        # ---------------------------------------
        # Compute Loss
        # ---------------------------------------

        loss = outputs.loss

        # ---------------------------------------
        # Backpropagation
        # ---------------------------------------

        loss.backward()

        # ---------------------------------------
        # Update Model Parameters
        # ---------------------------------------

        optimizer.step()

        # ---------------------------------------
        # Store Loss
        # ---------------------------------------

        epoch_loss += loss.item()

        # ---------------------------------------
        # Print Progress
        # ---------------------------------------

        if batch_idx % 20 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}] | "
                f"Batch [{batch_idx}/{len(train_loader)}] | "
                f"Loss: {loss.item():.4f}"
            )

    # ---------------------------------------
    # Epoch Summary
    # ---------------------------------------

    avg_loss = epoch_loss / len(train_loader)

    print(f"\nAverage Loss for Epoch {epoch+1}: {avg_loss:.4f}")

# ---------------------------------------
# Save Model
# ---------------------------------------

model.save_pretrained("outputs/localization_model")

print("\nTraining Completed Successfully!")

print("Model saved to outputs/localization_model")