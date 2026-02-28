# Plant Disease Classifier

A deep-learning project that classifies plant leaf images into **Healthy** or **Diseased** using a TensorFlow/Keras model, with a custom **Streamlit UI** for upload and interactive prediction results.

## Features

- Binary leaf health classification: `Healthy` vs `Diseased`
- Dataset preparation pipeline from PlantVillage folders
- CNN training script (TensorFlow/Keras)
- Streamlit web app with:
  - upload flow
  - prediction result screen
  - confidence score + probability breakdown
  - restart / back-to-upload actions
- Inference stability improvements:
  - EXIF-safe image loading
  - normalization + resizing
  - test-time augmentation (TTA)
  - automatic healthy/diseased label-direction calibration using local test data

---

## Project Structure

```text
plant-disease-classifier/
├── PlantVillage/                  # Source dataset (expected)
├── data/
│   ├── train/
│   │   ├── healthy/
│   │   └── diseased/
│   └── test/
│       ├── healthy/
│       └── diseased/
├── models/
│   └── plant_model.h5             # Trained model used by UI
├── src/
│   ├── prepare_dataset.py         # Builds train/test healthy/diseased folders
│   ├── train.py                   # Trains binary CNN and saves model
│   ├── predict.py                 # (currently empty)
│   └── utils.py                   # (currently empty)
├── ui/
│   ├── app.py                     # Streamlit app + inference logic
│   ├── app.css                    # UI styling
│   └── assets/                    # UI icons and visual assets
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Requirements

- Python 3.10+ (3.11 also works)
- pip
- Optional: virtual environment (`.venv` recommended)

Dependencies (from `requirements.txt`):

- `tensorflow`
- `numpy`
- `opencv-python`
- `pillow`
- `streamlit`
- `matplotlib`
- `scikit-learn`

---

## Installation

### 1. Clone and enter project

```bash
git clone <your-repo-url>
cd plant-disease-classifier
```

### 2. Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

This project expects the PlantVillage source data in:

```text
PlantVillage/color/
```

The script `src/prepare_dataset.py` creates:

- `data/train/healthy`
- `data/train/diseased`
- `data/test/healthy`
- `data/test/diseased`

and performs an 80/20 split.

### Run dataset preparation

```bash
cd src
python3 prepare_dataset.py
```

---

## Model Training

`src/train.py` trains a small CNN with binary output (`sigmoid`) on 128x128 images.

### Run training

```bash
cd src
python3 train.py
```

After training, move/save model to:

```text
models/plant_model.h5
```

> Note: The current training script saves to `../plant_model.h5`. For UI compatibility, ensure the final model file is at `models/plant_model.h5`.

---

## Run the UI

From project root:

```bash
.venv/bin/streamlit run ui/app.py
```

Open the local URL shown by Streamlit (usually `http://localhost:8501`).

---

## Inference Pipeline (UI)

When you upload and click **Classify Disease**:

1. image is EXIF-corrected and converted to RGB
2. resized to `128x128`
3. normalized to `[0, 1]`
4. scored with TTA variants (flip/rotation/contrast)
5. healthy/diseased mapping is auto-resolved from local test folders
6. UI shows:
   - predicted label
   - confidence
   - healthy vs diseased probabilities

---

## Troubleshooting

### 1. `Missing model file: .../models/plant_model.h5`
- Train a model and place it at `models/plant_model.h5`.

### 2. Streamlit command not found
- Use venv executable:

```bash
.venv/bin/streamlit run ui/app.py
```

### 3. UI not updating after style/code edits
- Hard refresh browser (`Cmd/Ctrl + Shift + R`)
- Restart app from terminal

### 4. Label seems flipped
- Ensure `data/test/healthy` and `data/test/diseased` contain valid representative images.
- The app calibrates label direction from these folders.

---

## Current Limitations

- Binary classification only (`Healthy` vs `Diseased`), not per-disease type.
- `src/predict.py` and `src/utils.py` are placeholders.
- Model architecture is baseline CNN; performance can be improved with transfer learning.

---

## Suggested Next Improvements

- Add multiclass disease prediction
- Add confusion matrix/reporting script
- Add model versioning and metrics logging
- Add API endpoint (FastAPI) for production deployment
- Add automated tests for preprocessing and inference

---

## License

Use and modify freely for learning/research unless your repository applies a specific license.
