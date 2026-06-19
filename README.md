# Optimizing Lithological Classification in the Comunidad de Madrid using Machine Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)

This repository contains the code and data associated with the manuscript submitted to
**Computers & Geosciences** (Elsevier, ISSN 0098-3004).

> **Title:** Optimizing Lithological Classification in the Comunidad de Madrid using Machine Learning

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Dataset](#dataset)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Scripts Description](#scripts-description)
7. [Results](#results)
8. [Dependencies](#dependencies)
9. [License](#license)

---

## Overview

This project applies and compares machine learning (ML) approaches — both classical supervised
algorithms and Graph Neural Networks (GNNs) — to classify lithological units from geochemical
multi-element data collected across the Comunidad de Madrid region (Spain).

**Key contributions:**

- Baseline comparison of six classical ML classifiers (Logistic Regression, SVM, Random Forest,
  Decision Tree, KNN, MLP) with hyperparameter optimisation via grid search.
- Feature selection analysis (Random Forest importance, permutation importance, F-score, RFE)
  to identify the most discriminative geochemical elements.
- Graph Attention Network (GAT) model that leverages the spatial proximity of sampling points
  through a k-nearest-neighbour graph, achieving competitive classification performance.
- Data augmentation and iterative re-labelling strategy for contact-zone samples to improve
  model generalisation.

---

## Repository Structure

```
.
├── data/
│   ├── final_Coordenadasl.csv       # Main input dataset (geochemical + spatial, UTF-8)
│   ├── final_Coordenadasl.xls       # Same dataset in XLS format
│   └── final_Coordenadasl.xlsx      # Same dataset in XLSX format
│
├── 001_ML_basics_predictions.py     # Step 1 – Baseline ML models + feature selection
├── 002_optimizacion_3ml.py          # Step 2 – GAT/GNN hyperparameter optimisation
├── 003_data_augumentation.py        # Step 3 – Data augmentation + final model training
├── helpers.py                       # Shared utility functions (plotting, evaluation, etc.)
├── metales_NN.py                    # Neural network architecture definitions
│
├── best_hyperparams_20250705_193918.json    # Best hyperparameters (optimisation output)
├── optimization_results.pkl                 # Full optimisation results (pickle)
├── optimization_results_20250705_193918.csv # Optimisation results in CSV format
├── resultados_metales.csv                   # Final model performance metrics
├── scatter_feature_selection_fixed_scale.png # Feature selection visualisation
│
├── requirements.txt    # Pinned Python dependencies
├── README.md           # This file
└── LICENSE             # MIT License
```

---

## Dataset

The dataset is located in `data/final_Coordenadasl.csv`.

| Column | Type | Description |
|--------|------|-------------|
| `X` | float | UTM Easting coordinate (ETRS89, Zone 30N) |
| `Y` | float | UTM Northing coordinate (ETRS89, Zone 30N) |
| `Litología` | string | **Target variable** — lithological unit label |
| `Secuencia` | string | Stratigraphic sequence identifier |
| `Ref. IGME` | string | IGME geological map reference |
| `Localización` | string | Sampling location name |
| `Etiqueta` | string | Sample label |
| `Ag`–`Zn` | float | Concentrations of 33 geochemical elements (ppm): Ag, Al, As, Au, Ba, Bi, Ca, Cd, Co, Cr, Cu, Fe, Ga, Hg, K, La, Mg, Mn, Mo, Na, Ni, P, Pb, Sb, Sc, Se, Sr, Th, Ti, Tl, U, V, Zn |

**Dataset size:** ~346 samples, 33 geochemical features, multiple lithological classes.

Values recorded as `< .1` (below detection limit) are treated as 0.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ML_Optimizing_Lithological_Classification_Comunidad_Madrid.git
cd ML_Optimizing_Lithological_Classification_Comunidad_Madrid
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on PyTorch Geometric:** `torch-geometric` requires a version of PyTorch that matches
> your CUDA/CPU build. If the default install fails, follow the official installation guide at
> <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>.

---

## Usage

Run the scripts **in order** to reproduce all results:

```bash
# Step 1: Train and evaluate baseline ML classifiers + feature selection analysis
python 001_ML_basics_predictions.py

# Step 2: Hyperparameter optimisation for the GAT/GNN model
python 002_optimizacion_3ml.py

# Step 3: Data augmentation and final model training
python 003_data_augumentation.py
```

All scripts must be executed from the repository root directory (they load data with relative
paths, e.g. `data/final_Coordenadasl.csv`).

Output files (CSV results, figures, pickle files) are written to the working directory or to
`figuras_paper/` (created automatically if it does not exist).

---

## Scripts Description

### `001_ML_basics_predictions.py` — Baseline ML models and feature selection

1. **Data loading and preprocessing** — reads the CSV, replaces below-detection values, performs
   stratified train/test split (80/20, `random_state=42`), scales features with `StandardScaler`.
2. **Baseline classifiers** — trains Logistic Regression (softmax), linear SVM, and Random Forest;
   evaluates accuracy, precision, recall, F1, and ROC-AUC.
3. **Voting classifier** — combines the three classifiers with soft voting.
4. **Hyperparameter optimisation** — `GridSearchCV` with 5-fold stratified cross-validation over
   a predefined grid for each model.
5. **Feature selection analysis** — compares four ranking methods (RF importance, permutation
   importance, F-score ANOVA, recursive feature elimination with CV) across subsets of 5–33
   elements; includes a cost-benefit analysis to decide whether feature reduction is justified.
6. **Output:** `resultados_metales.csv`, `scatter_feature_selection_fixed_scale.png`, and
   confusion-matrix figures saved to `figuras_paper/`.

---

### `002_optimizacion_3ml.py` — GAT/GNN hyperparameter optimisation

1. **Graph construction** — builds a k-nearest-neighbour spatial graph (k=5) from the UTM
   coordinates using `sklearn.neighbors.NearestNeighbors`; edge indices are made undirected.
2. **Node masks** — 60% train / 20% validation / 20% test via stratified splits (no physical
   data splitting; masks preserve the full graph structure).
3. **Architecture** — `GATClassifier`: two-layer Graph Attention Network with 4 attention heads
   in the first layer.
4. **Hyperparameter search** — grid search over hidden channels, number of layers, attention
   heads, dropout rate, learning rate, weight decay, activation function, and optimiser type.
5. **Output:** `best_hyperparams_<timestamp>.json`, `optimization_results_<timestamp>.csv`,
   `optimization_results.pkl`.

---

### `003_data_augumentation.py` — Data augmentation and final training

1. **Enhanced GAT architecture** — `EnhancedGATClassifier`: 3-layer GAT with residual
   connections, batch normalisation, configurable heads, and adaptive dropout.
2. **Advanced training** — AdamW optimiser, learning-rate warm-up (15 epochs), ReduceLROnPlateau
   scheduler, gradient clipping, L2 regularisation, and early stopping (patience = 30 epochs).
3. **Spatial analysis** — identifies contact-zone nodes (samples where the k-nearest neighbours
   belong to more than two different lithologies) and visualises the spatial distribution of
   classification errors.
4. **Iterative re-labelling** — proposes and evaluates boundary-node label reassignments guided
   by distance-weighted neighbourhood voting; accepts changes only when they improve test accuracy.
5. **Final evaluation** — confusion matrices, per-class classification report, ROC curves,
   spatial maps of true labels vs. predictions.

---

### `helpers.py` — Shared utility functions

| Function | Description |
|----------|-------------|
| `DataFrameSelector` | sklearn-compatible transformer to extract a subset of DataFrame columns as a NumPy array |
| `evaluacion_logistica` | 5-fold cross-validated accuracy, precision, recall, F1, MSE, MAE |
| `matriz_confusion` | Normalised confusion matrix via cross-validated predictions |
| `calculate_roc_auc` | One-vs-Rest ROC/AUC for multi-class models |
| `optimizar_grid` / `optimizar_rand` | Wrappers for `GridSearchCV` / `RandomizedSearchCV` |
| `representar_CDF` | Cumulative distribution plots for train/test label balance check |
| `representar_martriz_correlacion` | Seaborn heatmap of the feature correlation matrix |
| `representar_matrices` | Grid of normalised confusion matrices |
| `representar_roc_auc` | Multi-panel ROC curve plots |
| `representar_metales` | Spatial pie-chart map of top-3 geochemical elements per sample |
| `representar_metales_datos` | Scatter map of predicted/true lithology classes on UTM coordinates |
| `guardar_grafica` | Save a matplotlib figure to disk and close it |

---

## Results

Main performance metrics are saved to `resultados_metales.csv`. Pre-computed hyperparameter
optimisation results are available in `best_hyperparams_20250705_193918.json` and
`optimization_results_20250705_193918.csv`, allowing users to inspect or re-use the best
configuration without re-running the full search.

---

## Dependencies

See `requirements.txt` for pinned versions. The main libraries are:

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical computation |
| `scikit-learn` | Classical ML models, preprocessing, evaluation |
| `torch` (PyTorch) | Deep learning backend |
| `torch-geometric` | Graph Neural Network layers (GATConv) |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualisation |
| `scienceplots` | Publication-quality plot styles |
| `scipy` | Statistical distributions for hyperparameter search |

**Minimum Python version:** 3.9

---

## Reproducibility

All random states are fixed to `seed=42` throughout the codebase:

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
```

Data splits use `StratifiedShuffleSplit` or `train_test_split(..., stratify=y, random_state=42)`
to ensure class-balanced partitions in every run.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Citation

If you use this code or dataset in your research, please cite the associated manuscript
(reference to be updated upon publication):


