# Deep Learning — Projet de fin de module

Four practical works (TPs) covering the main families of deep learning models, from
image classification to natural language processing.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-TP1%20%7C%20TP2%20%7C%20TP4-ee4c2c)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-TP3-ff6f00)
![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-f9ab00)

---

## Overview

Each notebook is a self-contained, end-to-end pipeline (data loading → preprocessing →
model → training → evaluation). Together they form a progression: **images** (CNN) →
**time series** (LSTM) → **tabular regression** (LSTM) → **language** (Transformer).
A recurring theme is **transfer learning / fine-tuning** (TP1 and TP4).

| TP | Task | Model | Dataset | Key result |
|----|------|-------|---------|-----------|
| **TP1** | Image classification | Custom CNN, DenseNet, transfer learning (AlexNet / ResNet18 / VGG16) | FashionMNIST | Accuracy **92.3 %** (CNN), **90.1 %** (ResNet18 progressive fine-tuning) |
| **TP2** | Time-series forecasting | Stacked LSTM (3 layers) | UCI Household Electric Power | R² **0.61**, MAE **0.32 kW** |
| **TP3** | Regression (+ TinyML) | LSTM | Vehicle Fuel Consumption | R² **0.95**, MAE **0.41 L/100 km** |
| **TP4** | Text classification | DistilBERT (fine-tuning) | emotion (6 classes) | Accuracy **91.9 %**, weighted F1 **92.0 %** |

---

## Repository structure

```
.
├── tp1_fashionmnist.ipynb     # CNN + DenseNet + transfer learning
├── tp2_lstm.ipynb             # Stacked LSTM — electricity consumption
├── tp3_fuel_lstm.ipynb        # LSTM regression — fuel consumption (TinyML)
├── tp4_transformers.ipynb     # DistilBERT fine-tuning — emotion classification
└── README.md
```

---

## The four practical works

### TP1 — FashionMNIST (CNN, DenseNet, Transfer Learning)
Classifies 10 clothing categories. Implements a custom CNN trained from scratch, then
adapts ImageNet-pretrained models (DenseNet121, AlexNet, ResNet18, VGG16) to the
grayscale 28×28 images (conversion to 3 channels, resize to 224×224, ImageNet
normalization, new 10-class head). Compares **freezing strategies**: feature extraction,
partial freezing, and progressive fine-tuning.

### TP2 — Electricity consumption (Stacked LSTM)
Multivariate one-step-ahead forecasting of household active power. Resamples the
minute-level series to **hourly**, engineers cyclic time features, and trains a 3-layer
stacked LSTM. Evaluated with MAE / RMSE / R².

### TP3 — Vehicle fuel consumption (LSTM, TinyML)
Predicts fuel consumption from vehicle attributes with a tiny LSTM (~2,300 parameters).
Includes EDA (pairplot, Spearman correlation), residual analysis, and an optional
**TinyML export** to C code for microcontroller deployment.

### TP4 — Emotion classification (Transformers)
Fine-tunes **DistilBERT** on the `emotion` dataset (sadness, joy, love, anger, fear,
surprise). Demonstrates the pretrain → fine-tune paradigm in NLP, with accuracy /
weighted-F1 evaluation and a confusion matrix.

---

## Running the notebooks

All notebooks are designed for **Google Colab** (or Kaggle) and install their own
dependencies in the first cells.

1. Open a notebook in Colab.
2. For TP1 and TP4, set a GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run all cells top to bottom.

| Notebook | GPU | Dataset access |
|----------|-----|----------------|
| TP1 | Recommended | Auto (torchvision downloads FashionMNIST) |
| TP2 | Optional | Auto (downloads from UCI) |
| TP3 | Not needed | **Upload `FuelConsumption.csv`** to the working directory (Kaggle: `krupadharamshi/fuelconsumption`) |
| TP4 | Recommended | Auto (Hugging Face `datasets`) |

> Tip — to open directly in Colab, use:
> `https://colab.research.google.com/github/abdellah-darni/Deep-Lerning-proj/blob/main/tp1_fashionmnist.ipynb`.

---

## Tech stack

- **PyTorch** — TP1, TP2, TP4
- **TensorFlow / Keras** — TP3 (kept in TF to enable the TinyML export)
- **Hugging Face** `transformers` + `datasets` — TP4
- scikit-learn, pandas, matplotlib, seaborn — preprocessing, metrics, visualization

---

## Notes

- The TP4 notebook uses a custom `collate_fn` instead of `datasets.set_format("torch")`
  to avoid a known `datasets` ↔ `torchvision` incompatibility on Colab.
- TP2 resamples to hourly and fits the scaler on the training split only (no leakage).
- TP3's high R² largely reflects the ~0.99 correlation between fuel consumption and CO₂
  emissions, which is used as an input — see the notebook discussion.
