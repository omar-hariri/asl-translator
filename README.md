# ASL Alphabet Recognition

A Computer Vision project for recognizing American Sign Language (ASL) alphabet gestures using deep learning.

# Setup Guide

## Requirements

- Python 3.12
- Git
- Kaggle account (required for dataset download)

## 1. Clone the repository

```bash
git clone <REPO_URL>
cd <FOLDER_NAME>
```

## 2. Create a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install the libraries

```bash
pip install -r requirements.txt
```

## 4. Download the Datasets from Kaggle

The datasets are not included in this GitHub repository because of their large size.

Each team member must download the datasets locally before running the project.

### 4.1 Install Kaggle API

```bash
pip install kaggle
```

### 4.2 Configure Kaggle API Authentication

1. Create a Kaggle account at https://www.kaggle.com/
2. Open https://www.kaggle.com/settings
3. Navigate to the API section.
4. Generate a new API token.
5. Configure the token using the method supported by your installed Kaggle CLI.

For the current Kaggle API token method, open PowerShell and run:

```powershell
$env:KAGGLE_API_TOKEN="YOUR_KAGGLE_TOKEN"
```

Replace `YOUR_KAGGLE_TOKEN` with your personal token.

**Important:** Never share your API token or upload it to GitHub.

### 4.3 Download the Training Dataset

Dataset: ASL Alphabet Dataset

Source: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

Run:

```bash
kaggle datasets download -d grassknoted/asl-alphabet -p data/raw --unzip
```

The training dataset contains:

- 87,000 images.
- 29 classes.
- 3,000 images per class.
- Classes A–Z, del, nothing, and space.

### 4.4 Download the External Test Dataset

Dataset: ASL Alphabet Test

Source: https://www.kaggle.com/datasets/danrasband/asl-alphabet-test

Create the destination directory:

```bash
mkdir -p data/raw/external_test
```

**Windows PowerShell:**

```powershell
New-Item -ItemType Directory -Force -Path data/raw/external_test
```

Download the dataset:

```bash
kaggle datasets download -d danrasband/asl-alphabet-test -p data/raw/external_test --unzip
```

This external dataset contains 870 images (30 images per class across 29 classes).

It is intended for independent external evaluation and must not be used during model training or augmentation.

### 4.5 Original Test Images

The original ASL Alphabet dataset also includes a small test set containing one image per class.

Keep these images separate from the training data. They can be used for basic prediction demonstrations, but they are not sufficient for reliable performance evaluation.

## 5. Expected Dataset Structure

After downloading and organizing the datasets, the project structure should look like this:

```text
project/
│
├── data/
│   ├── raw/
│   │   ├── asl_alphabet_train/
│   │   │   ├── A/
│   │   │   ├── B/
│   │   │   ├── C/
│   │   │   ├── ...
│   │   │   ├── Z/
│   │   │   ├── del/
│   │   │   ├── nothing/
│   │   │   └── space/
│   │   │
│   │   ├── asl_alphabet_test/
│   │   │
│   │   └── external_test/
│   │
│   └── cropped/
│       ├── train/
│       └── test/
│
├── preprocessing/
├── training/
├── evaluation/
├── models/
├── app/
├── tests/
├── docs/
├── requirements.txt
└── README.md
```

Note: The actual extracted folder names may differ depending on the Kaggle archive structure. Organize the extracted files to match the expected structure before running the notebooks.

## 6. Git Ignore

Dataset files should not be uploaded to GitHub.

Add the following entries to `.gitignore`:

```gitignore
.venv/
__pycache__/
*.pyc

data/raw/
data/cropped/

models/*.keras
```

## Notes

- Activate `.venv` every time before working.
- Add new libraries to `requirements.txt` with a fixed version.
- Each team member must download the datasets locally.
- Never commit Kaggle credentials or API tokens.
- Never use external test images for training or augmentation.
- Keep training, validation, and testing data separated.
- Follow the documented dataset folder structure to ensure compatibility between project components.