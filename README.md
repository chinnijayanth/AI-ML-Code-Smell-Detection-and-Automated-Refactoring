# AI-Based ML Code Smell Detection and Automated Refactoring

## Overview

This project presents an AI-powered system for detecting Machine Learning (ML) code smells and automatically generating refactored code.

The system combines two transformer-based models:

- **CodeBERT** for ML code smell localization.
- **CodeT5** for automated code refactoring.

The pipeline accepts Python/ML code, detects code smells, and generates improved code.

---

## Features

- Machine Learning code smell detection
- Automated code refactoring
- Transformer-based architecture
- End-to-end inference pipeline
- Fine-tuned CodeBERT
- Fine-tuned CodeT5

---

## Models Used

### CodeBERT

Task:

- Token Classification

Purpose:

- Detect code smells inside ML code.

Backbone:

- microsoft/codebert-base

---

### CodeT5

Task:

- Sequence-to-Sequence Generation

Purpose:

- Generate refactored code.

Backbone:

- Salesforce/codet5-base

---

## Dataset

The dataset contains multiple ML-specific code smell categories including:

- Broadcasting Feature Not Used
- TensorArray Not Used
- Empty Column Misinitialization
- DataFrame Conversion API Misused
- NaN Handling Issues
- Unnecessary Iteration
- Tensor Misuse

Each sample contains:

- smell_type
- smell_location
- code_smell_code
- refactoring_code

---

## Project Pipeline

Merged Dataset

↓

Localization Dataset

↓

CodeBERT Localization

↓

Smell Detection

↓

CodeT5 Refactoring

↓

Refactored Code

---

## Folder Structure

ML_CodeSmell_Project/

dataset/

localization/

refactoring/

outputs/

evaluation/

main.py

README.md

requirements.txt

---

## Results

### Localization

Accuracy : 98.46%

Precision : 91.45%

Recall : 83.59%

F1 Score : 87.34%

---

### Refactoring

BLEU Score : 97.49

---

## Installation

```bash
git clone <repository>

cd ML_CodeSmell_Project

pip install -r requirements.txt
```

---

## Run

```bash
python main.py
```

Paste your Python/ML code.

Type

```
END
```

to finish.

---

## Technologies

Python

PyTorch

Transformers

CodeBERT

CodeT5

HuggingFace

JSON

---

## Trained Models

The trained CodeBERT and CodeT5 model weights are not included in this repository because they exceed GitHub's file size limit.

To regenerate the models:

```bash
python localization/train_model.py
python refactoring/train_model.py
```

## Future Work

- Improve localization using offset mapping.
- Support multiple code smell types simultaneously.
- Integrate IDE plugin.
- Real-time code analysis.
- Support larger codebases.

---

## Author

Chinni Jayanth

B.Tech Computer Science and Engineering

RVR & JC College of Engineering