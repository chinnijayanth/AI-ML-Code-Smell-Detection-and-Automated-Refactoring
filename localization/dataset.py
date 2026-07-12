import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class LocalizationDataset(Dataset):

    def __init__(self, file_path):

        self.tokenizer = AutoTokenizer.from_pretrained(
            "microsoft/codebert-base"
        )

        with open(file_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        lines = sample["lines"]
        labels = sample["labels"]

        all_input_ids = []
        all_attention_masks = []
        all_labels = []

        for line, label in zip(lines, labels):

            encoding = self.tokenizer(
                line,
                add_special_tokens=False
            )

            input_ids = encoding["input_ids"]

            attention_mask = encoding["attention_mask"]

            token_labels = [label] * len(input_ids)

            all_input_ids.extend(input_ids)
            all_attention_masks.extend(attention_mask)
            all_labels.extend(token_labels)

        # -----------------------------
        # Truncate to 512 tokens
        # -----------------------------

        all_input_ids = all_input_ids[:512]
        all_attention_masks = all_attention_masks[:512]
        all_labels = all_labels[:512]

        # -----------------------------
        # Padding
        # -----------------------------

        padding_length = 512 - len(all_input_ids)

        all_input_ids.extend(
            [self.tokenizer.pad_token_id] * padding_length
        )

        all_attention_masks.extend(
            [0] * padding_length
        )

        all_labels.extend(
            [-100] * padding_length
        )

        return {

            "input_ids": torch.tensor(all_input_ids),

            "attention_mask": torch.tensor(all_attention_masks),

            "labels": torch.tensor(all_labels)

        }


# -----------------------------
# Testing
# -----------------------------

if __name__ == "__main__":

    train_dataset = LocalizationDataset("localization/train.json")

    print("Dataset Size:", len(train_dataset))

    sample = train_dataset[0]

    print()

    print("Input IDs Shape      :", sample["input_ids"].shape)
    print("Attention Mask Shape :", sample["attention_mask"].shape)
    print("Labels Shape         :", sample["labels"].shape)