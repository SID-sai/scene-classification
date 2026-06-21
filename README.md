# Scene Classification with Transfer Learning

A two-phase transfer learning pipeline that classifies natural scene images into 6 categories using a pretrained EfficientNetV2B2 backbone, fine-tuned on the Intel Image Classification dataset.

## What it does

1. **Loads** the Intel Image Classification dataset (buildings, forest, glacier, mountain, sea, street) via the Kaggle API.
2. **Builds** a model using EfficientNetV2B2 (pretrained on ImageNet) as a frozen feature extractor, with a custom classification head and light data augmentation.
3. **Trains in two phases**:
   - Phase 1: only the new classification head is trained, with the pretrained backbone frozen — this avoids letting noisy gradients from the randomly-initialized head destroy the pretrained ImageNet features.
   - Phase 2: the last 80 layers of the backbone are unfrozen and fine-tuned at a much lower learning rate, gently adapting the pretrained features to this specific dataset.
4. **Quantizes** the trained model to TFLite for a smaller deployment footprint.
5. **Evaluates** with a confusion matrix, classification report, and a grid of sample predictions.

## Tech stack

- `tensorflow` / `keras` — EfficientNetV2B2 backbone, training, TFLite quantization
- `scikit-learn` — confusion matrix, classification report
- `matplotlib` / `seaborn` — training curves, confusion matrix heatmap, prediction grid
- `kaggle` — dataset download

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/SID-sai/scene-classification-efficientnet.git
cd scene-classification-efficientnet
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get your Kaggle API credentials

Go to https://www.kaggle.com/settings → API → **Create New Token**, which downloads `kaggle.json`.

### 4. Run it

Open `scene_classification.ipynb` in Jupyter or Google Colab and run top to bottom. It will prompt for `kaggle.json` upload if not already present, download the dataset (~346 MB), train both phases, and produce the full evaluation output.

> Built and run on Google Colab — adjust paths if running locally.

## Project structure

```
scene-classification-efficientnet/
├── scene_classification.ipynb   # Full pipeline: data → model → two-phase training → evaluation
├── requirements.txt
├── .gitignore
└── README.md
```

## Design notes

- **Augmentation kept mild** (`RandomRotation(0.2)`, `RandomZoom(0.2)`) rather than aggressive — for classes like `sea`, `mountain`, and `glacier`, the horizon line carries real class signal, so heavy rotation would distort a cue the model relies on.
- **Two-phase training over single-phase**: training the whole network at once with the default learning rate risks catastrophic forgetting — large early gradients from the untrained head would overwrite the pretrained backbone's features before the head has learned anything useful.

## Status

Functional, complete pipeline including quantized export. Built with AI-assisted scaffolding during initial development, then restructured and annotated by hand after working through the architecture and training rationale in detail.
