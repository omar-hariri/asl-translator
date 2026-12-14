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

## 6. Crop the Hands (Preprocessing)

The model is trained on cropped hand images, not the raw images. The crops are not on GitHub, so each team member must create them locally after downloading the dataset.

Run from the project folder with `.venv` activated:

```bash
python -m preprocessing.process_dataset --split train
python -m preprocessing.process_dataset --split test
```

The training split takes about 50 minutes. The crops are saved to `data/cropped/train/` and `data/cropped/test/`, and the failure reports to `reports/`. If the run stops, run the same command again and it continues from where it stopped.

To load the crops for training, use `preprocessing/augment.py`:

```python
from preprocessing.augment import load_datasets, class_weights

train_ds, val_ds, class_names = load_datasets()
model.fit(train_ds, validation_data=val_ds, class_weight=class_weights(), epochs=10)
```

`load_datasets()` splits the crops into 85% training and 15% validation and applies augmentation to the training set only. `class_weights()` balances the letters that lost more images during cropping (N, M, X).

Only the 26 letters A–Z are used. The `del`, `space` and `nothing` classes are skipped, because the app uses buttons for space and delete, and "nothing" is when MediaPipe finds no hand.

### Hand landmarks

For the landmark classifier, save the 21 MediaPipe hand points of every image (about 45 minutes for the training split):

```bash
python -m preprocessing.extract_landmarks --split train
python -m preprocessing.extract_landmarks --split test
```

The landmarks are saved to `data/processed/landmarks_train.csv` and `data/processed/landmarks_test.csv` (x, y, z for each of the 21 points). Pass each row through `landmark_features()` from `preprocessing/crop_hand.py` before training, and use the same function in the app.

See `notebooks/02_preprocessing.ipynb` for details and results.

### Landmark classifier (Random Forest)

The 26-letter landmark classifier is trained with:

```bash
python -m training.landmark.random_forest.train
python -m training.landmark.random_forest.evaluate
```

The outputs are `models/landmark/random_forest/landmark_rf.joblib`, `reports/landmark/random_forest/validation.csv`, `reports/landmark/random_forest/test_report.csv`, `reports/landmark/random_forest/confusion_matrix.png`, and `reports/landmark/random_forest/summary.json`. It recognizes only the 26 letters A-Z.

### Image classifiers (CNN and MobileNetV2)

The image pipelines are trained with:

```bash
python -m training.image.train --preset baseline_cnn
python -m training.image.train --preset mobilenetv2
python -m training.image.train --preset all
python -m training.image.export --run mobilenetv2
```

The exported image model is `models/image/mobilenet_v2/model.keras`, with labels and metadata in `models/image/mobilenet_v2/labels.json` and `models/image/mobilenet_v2/model_info.json`.

## 7. Text to Speech

`app/tts.py` turns the final text into audio. It tries Google's voice first (gTTS, needs internet) and falls back to the offline Windows voice (pyttsx3) if Google fails or takes more than 4 seconds, so the app always speaks.

```python
from app.tts import speak

audio, fmt = speak("HELLO MY NAME IS ABBAS")
st.audio(audio, format=fmt)
```

`speak()` returns the audio bytes and their format (`audio/mp3` from Google, `audio/wav` offline), or `(None, None)` for empty text. Use `speak(text, offline=True)` to skip Google and use only the offline voice.

To hear both voices, run:

```bash
python -m app.tts HELLO MY NAME IS ABBAS
```

It saves `tts_test.mp3` and `tts_test.wav` in your temp folder and prints where they are and how long each took.

## 8. Run the App

On Windows, run this from the project folder:

```powershell
.\Start-ASL.cmd
```

It starts a local server and opens the app in Chrome or Edge. You can also run `python run.py` with the virtual environment activated, and add `--port 8877` if the default port (8765) is busy.

1. Choose the model: Random Forest (v2) or MobileNetV2.
2. Press **Allow cameras**, choose your camera, then press **Start**.
3. Hold each sign still inside the dashed box. A letter is typed when at least 6 of the last 7 frames agree and you hold it for about one second.
4. To type the same letter twice, relax your hand for a moment, then make the sign again.
5. To press Space, Delete, Clear all or Speak, hold your index finger over the button. Clear all must be pressed twice.
6. Press **Restart** with the mouse to go back and change the model or camera. Your text is kept.

The app uses the offline Windows voice, so it works without internet. The Arabic guide is in `docs/ASL-AR.md`.

## 9. Tests

Run all tests from the project folder:

```bash
python -m pytest tests -q
```

## 10. Git Ignore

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