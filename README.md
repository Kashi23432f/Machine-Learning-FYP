# Multi-Model ML Pipeline & NeuroStack-3B Architecture 🧠📈

An end-to-end Machine Learning ecosystem designed to solve complex classification/regression challenges on imbalanced datasets. This project evaluates five classic ML algorithms alongside a custom-engineered, multi-tier stacking ensemble called **NeuroStack-3B**, validated via **Explainable AI (XAI)** frameworks.

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![Imbalanced-Learn](https://shields.io)

## ✨ Core Features

*   **Diverse Algorithm Suite:** Training and evaluation of Decision Trees (DT), Linear Regression (LR), Neural Networks (NN), Random Forests (RF), and K-Nearest Neighbors (KNN).
*   **Imbalance Resolution Suite:** Resampling data using advanced techniques: **SMOTE**, **SMOTEENN**, Random Over-Sampling (**ROS**), and Random Under-Sampling (**RUS**).
*   **NeuroStack-3B Architecture:** A robust, custom 3-tier ensemble layout:
    *   *Base Layer:* Linear Regression, Decision Tree, and Random Forest.
    *   *Meta-Layer:* Multi-Layer Perceptron Neural Network (NN) to synthesize base model outputs.
*   **Explainable AI (XAI):** Interpretability layer utilizing SHAP/LIME to map feature importances and unlock model transparency.
*   **Production Serialization:** Automated serialization of trained architectures into optimized `.pkl` (Pickle) formats.

## 🏗️ NeuroStack-3B Design Architecture

```text
[ Input Features ] ---> [ Base Layer: LR / DT / RF ]
                               │
                               ▼  (Predictions / Probabilities)
                        [ Meta-Layer: Neural Network ]
                               │
                               ▼
                        [ Final Output ]
```

## 🛠️ Tech Stack & Libraries

*   **Core ML Framework:** `scikit-learn`
*   **Sampling Libraries:** `imbalanced-learn` (imblearn)
*   **Deep Learning/NN:** `keras` / `tensorflow` or `scikit-learn MLP`
*   **Explainable AI:** `shap` / `lime`
*   **Model Persistence:** `pickle`

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.10 or higher installed.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd neurostack-ml-pipeline
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.dev.txt
   ```

### Running the Pipeline

1. **Preprocess & Balance Data:**
   ```bash
   python src/preprocess.py --technique smoteen
   ```
2. **Train NeuroStack-3B & Baseline Models:**
   ```bash
   python src/train.py --model neurostack3b
   ```
3. **Generate XAI Explanations:**
   ```bash
   python src/explain.py
   ```

## 📂 Project Structure

```text
├── data/               # Raw and resampled datasets
├── models/             # Exported .pkl (Pickle) model binaries
├── notebooks/          # Exploratory Data Analysis & XAI plots
├── src/
│   ├── balancing.py    # SMOTE, SMOTEENN, ROS, RUS pipelines
│   ├── neurostack.py   # Custom NeuroStack-3B model definition
│   ├── train.py        # Model training loop and evaluation
│   └── explain.py      # SHAP/LIME interpretation script
└── requirements.txt
```

