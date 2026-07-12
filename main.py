import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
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
# Load Localization Model
# ---------------------------------------

localization_model = AutoModelForTokenClassification.from_pretrained(
    "outputs/localization_model"
)

localization_tokenizer = AutoTokenizer.from_pretrained(
    "microsoft/codebert-base"
)

localization_model.to(device)
localization_model.eval()

print("Localization Model Loaded Successfully")

# ---------------------------------------
# Load Refactoring Model
# ---------------------------------------

refactoring_model = AutoModelForSeq2SeqLM.from_pretrained(
    "outputs/refactoring_model"
)

refactoring_tokenizer = AutoTokenizer.from_pretrained(
    "Salesforce/codet5-base",
    use_fast=False
)

refactoring_model.to(device)
refactoring_model.eval()

print("Refactoring Model Loaded Successfully")


# ============================================
# LOCALIZATION
# ============================================

def localize_code(code):

    print("\n========== LOCALIZATION ==========\n")

    encoding = localization_tokenizer(

        code,

        truncation=True,

        padding="max_length",

        max_length=512,

        return_tensors="pt"

    )

    input_ids = encoding["input_ids"].to(device)

    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        outputs = localization_model(

            input_ids=input_ids,

            attention_mask=attention_mask

        )

    predictions = torch.argmax(

        outputs.logits,

        dim=-1

    )

    predictions = predictions.squeeze().cpu().tolist()

    tokens = localization_tokenizer.convert_ids_to_tokens(

        input_ids.squeeze()

    )

    smelly_found = False

    for token, pred in zip(tokens, predictions):

        if token in ["<pad>", "<s>", "</s>"]:
            continue

        label = "SMELLY" if pred == 1 else "CLEAN"

        if pred == 1:
            smelly_found = True

        print(f"{token:20} --> {label}")

    if smelly_found:
        print("\nResult : Code smell detected.\n")
    else:
        print("\nResult : No code smell detected.\n")

    return smelly_found

# ============================================
# REFACTORING
# ============================================

def refactor_code(code):

    print("\n========== REFACTORING ==========\n")

    encoding = refactoring_tokenizer(

        code,

        max_length=512,

        truncation=True,

        padding="max_length",

        return_tensors="pt"

    )

    input_ids = encoding["input_ids"].to(device)

    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        generated_ids = refactoring_model.generate(

            input_ids=input_ids,

            attention_mask=attention_mask,

            max_length=512,

            num_beams=5,

            early_stopping=True,

            no_repeat_ngram_size=2

        )

    output = refactoring_tokenizer.decode(

        generated_ids[0],

        skip_special_tokens=True

    )

    return output


# ============================================
# DISPLAY
# ============================================

def print_output(original, refactored):

    print("\n==========================================")
    print("          ORIGINAL CODE")
    print("==========================================\n")

    print(original)

    print("\n==========================================")
    print("        REFACTORED CODE")
    print("==========================================\n")

    print(refactored)

# ============================================
# MAIN
# ============================================

def main():

    print("\n==============================================")
    print("   AI Code Smell Detection & Refactoring")
    print("==============================================")

    print("\nPaste your Python/ML code below.")
    print("Type END on a new line when finished.\n")

    code_lines = []

    while True:

        line = input()

        if line.strip() == "END":
            break

        code_lines.append(line)

    code = "\n".join(code_lines)

    if code.strip() == "":

        print("\nNo code entered.")

        return

    print("\n==========================================")
    print("INPUT CODE")
    print("==========================================\n")

    print(code)

    # ---------------------------------------
    # Localization
    # ---------------------------------------

    smell_found = localize_code(code)

    # ---------------------------------------
    # Refactoring
    # ---------------------------------------

    refactored_code = refactor_code(code)

    # ---------------------------------------
    # Final Output
    # ---------------------------------------

    print_output(code, refactored_code)

    print("\n==========================================")

    if smell_found:
        print("Localization Model : Code Smell Detected")
    else:
        print("Localization Model : No Code Smell Detected")

    print("Refactoring Model  : Executed Successfully")

    print("Pipeline Status    : SUCCESS")

    print("==========================================\n")


# ============================================
# ENTRY POINT
# ============================================

if __name__ == "__main__":
    main()