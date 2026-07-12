import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class RefactoringDataset(Dataset):

    def __init__(self, file_path):

        # Force the slow tokenizer (more stable for CodeT5)
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Salesforce/codet5-base",
            use_fast=False
        )

        with open(file_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        input_code = sample["input"]
        target_code = sample["target"]

        # -----------------------------
        # Tokenize Input
        # -----------------------------
        input_encoding = self.tokenizer(
            input_code,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # -----------------------------
        # Tokenize Target
        # -----------------------------
        target_encoding = self.tokenizer(
            target_code,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {

            "input_ids":
                input_encoding["input_ids"].squeeze(0),

            "attention_mask":
                input_encoding["attention_mask"].squeeze(0),

            "labels":
                target_encoding["input_ids"].squeeze(0)

        }


# ---------------------------------------
# Testing
# ---------------------------------------

if __name__ == "__main__":

    train_dataset = RefactoringDataset(
        "refactoring/train.json"
    )

    print("Dataset Size:", len(train_dataset))

    sample = train_dataset[0]

    print()

    print("Input IDs Shape      :", sample["input_ids"].shape)
    print("Attention Mask Shape :", sample["attention_mask"].shape)
    print("Labels Shape         :", sample["labels"].shape)