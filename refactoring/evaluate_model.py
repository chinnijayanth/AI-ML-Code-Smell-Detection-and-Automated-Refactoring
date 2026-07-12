import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu import corpus_bleu

from dataset import RefactoringDataset

# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# ---------------------------------------
# Load Dataset
# ---------------------------------------

validation_dataset = RefactoringDataset(
    "refactoring/validation.json"
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=4,
    shuffle=False
)

print("Validation Samples:", len(validation_dataset))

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
# Evaluation
# ---------------------------------------

predictions = []
references = []

print("\nStarting Evaluation...\n")

with torch.no_grad():

    for batch_idx, batch in enumerate(validation_loader):

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"]

        generated_ids = model.generate(

            input_ids=input_ids,

            attention_mask=attention_mask,

            max_length=512

        )

        generated_text = tokenizer.batch_decode(

            generated_ids,

            skip_special_tokens=True

        )

        reference_text = tokenizer.batch_decode(

            labels,

            skip_special_tokens=True

        )

        predictions.extend(generated_text)

        references.extend(reference_text)

        if batch_idx % 20 == 0:

            print(f"Processed Batch {batch_idx}/{len(validation_loader)}")

# ---------------------------------------
# BLEU Score
# ---------------------------------------

bleu = corpus_bleu(

    predictions,

    [references]

)

print("\n========== Evaluation Results ==========\n")

print(f"BLEU Score : {bleu.score:.2f}")