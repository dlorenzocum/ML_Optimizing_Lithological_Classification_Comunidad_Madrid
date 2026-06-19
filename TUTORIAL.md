# Tutorial: Lithological Classification with Machine Learning and Graph Neural Networks

## Introduction

This tutorial walks you through a complete end-to-end workflow for lithological
classification using geochemical stream-sediment data from the Comunidad de Madrid
(Spain). You will learn how to reproduce the full pipeline described in the associated
manuscript: starting from raw geochemical measurements, training baseline machine
learning classifiers, optimizing a Graph Attention Network (GAT) with hyperparameter
search, and finally improving performance through spatial data augmentation.

---

## Prerequisites

| Item | Requirement |
|------|-------------|
| Python | >= 3.9 (3.10 or 3.11 recommended) |
| RAM | >= 8 GB |
| GPU (optional) | CUDA-compatible GPU accelerates script 002 and 003, but CPU-only execution is supported |
| Disk space | ~500 MB (including dependencies) |

**Estimated runtimes (CPU only):**

| Script | Estimated time |
|--------|---------------|
| `001_ML_basics_predictions.py` | 5–15 minutes |
| `002_optimizacion_3ml.py` | 10–30 minutes |
| `003_data_augumentation.py` | 5–20 minutes |

Times vary with hardware. A CUDA GPU can reduce script 002 runtime by a factor of 3–5.

---

## Step 0: Prepare the Environment

### 0.1 Clone the repository

```bash
git clone https://github.com/<your-username>/ML_Optimizing_Lithological_Classification_Comunidad_Madrid.git
cd ML_Optimizing_Lithological_Classification_Comunidad_Madrid
```

### 0.2 Create and activate a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 0.3 Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on `torch-geometric`:** The `torch-geometric` package and its sparse
> extensions (`torch-scatter`, `torch-sparse`) must match the installed PyTorch
> version. The `requirements.txt` file pins the exact versions used in the original
> experiments (PyTorch 2.4.0). If you install a different PyTorch version, consult
> the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
> to obtain matching wheels.

### 0.4 Create the output figures directory

Script `001` saves figures to a sub-folder called `figuras_paper`. Create it before
running the scripts:

```bash
mkdir -p figuras_paper
```

### 0.5 Verify the setup

```python
python - <<'EOF'
import torch, torch_geometric, sklearn, pandas, numpy
print("PyTorch:", torch.__version__)
print("torch-geometric:", torch_geometric.__version__)
print("scikit-learn:", sklearn.__version__)
print("CUDA available:", torch.cuda.is_available())
EOF
```

---

## Step 1: Explore the Dataset

The dataset is located at `data/final_Coordenadasl.csv`. It contains geochemical
measurements of 33 elements at approximately 346 sampling points, together with
spatial coordinates (UTM Zone 30N, ETRS89) and the lithological label.

### 1.1 Load and inspect the data

```python
import pandas as pd

df = pd.read_csv('data/final_Coordenadasl.csv', index_col=0)
df.replace('< .1', 0, inplace=True)   # detection-limit values treated as zero

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nFirst rows:")
print(df.head(3))
```

### 1.2 Inspect the target variable

The target column `Litología` encodes lithological units with single-letter codes:

```python
print("Class distribution:")
print(df['Litología'].value_counts())

print("\nUnique classes:", df['Litología'].unique())
```

### 1.3 Check feature ranges

```python
geochemical_elements = [
    'Ag', 'Al', 'As', 'Au', 'Ba', 'Bi', 'Ca', 'Cd', 'Co', 'Cr', 'Cu',
    'Fe', 'Ga', 'Hg', 'K', 'La', 'Mg', 'Mn', 'Mo', 'Na', 'Ni', 'P',
    'Pb', 'Sb', 'Sc', 'Se', 'Sr', 'Th', 'Ti', 'Tl', 'U', 'V', 'Zn'
]

print(df[geochemical_elements].describe().T[['mean', 'std', 'min', 'max']])
```

> **Tip:** Values stored as `'< .1'` (i.e., below the instrument detection limit)
> are replaced with `0` throughout the pipeline. This is handled automatically at
> the start of each script.

### 1.4 Spatial distribution

The columns `X` and `Y` contain UTM Easting and Northing coordinates. A quick
scatter plot shows the spatial coverage:

```python
import matplotlib.pyplot as plt

plt.scatter(df['X'], df['Y'], c=df['Litología'].astype('category').cat.codes,
            cmap='tab10', s=20, alpha=0.8)
plt.xlabel('UTM Easting (m)')
plt.ylabel('UTM Northing (m)')
plt.title('Sampling locations coloured by lithological class')
plt.colorbar(label='Lithology code')
plt.tight_layout()
plt.show()
```

---

## Step 2: Run Baseline Machine Learning Classifiers

Script `001_ML_basics_predictions.py` trains and evaluates six classical ML
classifiers, including Logistic Regression (softmax), a linear Support Vector
Machine, and a Random Forest, together with a soft-voting ensemble.

### 2.1 Run the script

```bash
python 001_ML_basics_predictions.py
```

The script performs the following steps automatically:

1. Loads `data/final_Coordenadasl.csv` and replaces detection-limit entries.
2. Applies stratified 80/20 train/test splitting (random seed 42) to preserve the
   class proportions in both subsets.
3. Scales the 33 geochemical features with `StandardScaler`.
4. Trains Logistic Regression, SVM (linear kernel), and Random Forest (500 trees).
5. Assembles a soft-voting ensemble from the three base models.
6. Evaluates each model with 5-fold cross-validation and reports accuracy, precision,
   recall, F1-score, MSE, and MAE.
7. Generates feature-importance and feature-selection plots (permutation importance,
   RFE/RFECV).

### 2.2 Expected output files

| File | Contents |
|------|----------|
| `figuras_paper/cdf1.*` | CDF comparison of stratified train/test splits |
| `figuras_paper/correration_matrix_2.*` | Pearson correlation matrix of the 33 elements |
| `figuras_paper/matirx.*` | Confusion matrices for all classifiers (grid layout) |
| Additional figures | ROC-AUC curves, feature-selection scatter plots |

### 2.3 Console output to watch for

```
Training softmax_reg...
Training svm_clf...
Training rnd_clf...
```

Once training completes, accuracy and cross-validation results for each model are
printed to the terminal.

---

## Step 3: Run GAT Hyperparameter Optimisation

Script `002_optimizacion_3ml.py` searches for the best hyperparameter configuration
of a 3-layer Graph Attention Network (GAT). The GAT operates on a spatial k-NN graph
built from the UTM coordinates of the sampling points (k = 5 nearest neighbours).

### 3.1 Run the script

```bash
python 002_optimizacion_3ml.py
```

> **Runtime warning:** This script performs a grid search over many hyperparameter
> combinations and may take **10–30 minutes** on a CPU. On a CUDA GPU the runtime
> is significantly shorter. Progress is printed to the terminal for each configuration
> evaluated.

### 3.2 What the script does internally

1. Constructs the spatial graph: for each of the ~346 sampling nodes, five edges are
   added to its nearest neighbours in UTM space using a ball-tree algorithm.
2. Splits data into train (60%), validation (20%), and test (20%) subsets using
   stratified sampling.
3. Explores combinations of: hidden channels, number of attention heads, dropout rate,
   learning rate, weight decay, batch normalisation, activation function, and optimiser
   type.
4. Compares the best found configuration against the default baseline and, if the
   optimised model does not outperform it, expands the search space automatically.

### 3.3 Expected output files

| File | Contents |
|------|----------|
| `optimization_results.pkl` | Full results dictionary (loadable with `pickle`) |
| `best_hyperparams_<timestamp>.json` | Best hyperparameter configuration in JSON format |
| `optimization_results_<timestamp>.csv` | Per-configuration results table |

### 3.4 Inspecting the optimisation results

```python
import pickle, pandas as pd

with open('optimization_results.pkl', 'rb') as f:
    results = pickle.load(f)

print("Best configuration:", results['best_config'])
print(f"Baseline accuracy:   {results['baseline_accuracy']:.4f}")
print(f"Optimised accuracy:  {results['optimized_accuracy']:.4f}")
print(f"Improvement:         {results['improvement']:+.4f}")

# Tabular view of all configurations
df_results = results['results_dataframe']
print(df_results.sort_values('test_acc', ascending=False).head(10))
```

---

## Step 4: Run Final Model with Spatial Data Augmentation

Script `003_data_augumentation.py` trains the optimised GAT model and then
applies a spatial data-augmentation strategy that targets boundary nodes — sampling
points where the neighbourhood in the graph contains nodes from multiple lithological
classes.

### 4.1 Run the script

```bash
python 003_data_augumentation.py
```

### 4.2 What the script does internally

1. **Step 1 — Train the optimised GAT:** the model identified in Step 3 is trained
   on the original dataset with early stopping.
2. **Step 2 — Identify boundary nodes:** nodes whose k-NN neighbourhood spans more
   than one lithological class are flagged as boundary nodes.
3. **Step 3 — Augment at boundaries:** synthetic geochemical profiles are generated
   near each boundary node (interpolation between the node and its neighbours),
   tripling the number of training samples in the most uncertain regions.
4. **Step 4 — Reassignment analysis:** candidate nodes are evaluated for possible
   label reassignment based on neighbourhood majority vote.
5. **Step 5 — Evaluate without re-training:** the augmented labels are applied and
   the final accuracy is reported without additional training epochs.

### 4.3 Key console output

```
PASO 1: ENTRENAR MODELO GAT 3 LAYERS OPTIMIZADO
...
Accuracy inicial del modelo: 0.XXXX

PASO 2: IDENTIFICAR NODOS FRONTERA
Nodos frontera encontrados: XX de 346 (XX.X%)

PASO 3: AUMENTAR DATOS EN FRONTERAS x3
Generados XX puntos sintéticos para XX nodos frontera

RESULTADOS FINALES:
Accuracy inicial:  0.XXXX
Accuracy final:    0.XXXX
Mejora total:     +0.XXXX
```

### 4.4 Expected output

The script prints a full `classification_report` (per-class precision, recall, and
F1-score) for both the initial model and the augmented model. Figures illustrating
the spatial distribution of predictions and the accuracy improvement bar chart are
displayed inline.

---

## Step 5: Interpret the Results

### 5.1 Confusion matrices (script 001)

Confusion matrices saved in `figuras_paper/` show the true versus predicted
lithological class for each classifier. The rows represent the true class and the
columns the predicted class. A well-performing classifier has large values on the
main diagonal and near-zero values off-diagonal.

- **Macro F1-score** is the primary metric to compare classifiers because the class
  distribution is imbalanced (some lithological units have very few sampling points).
- **Cross-validation accuracy** (5-fold, stratified) is reported as mean ± standard
  deviation. A small standard deviation indicates stable generalisation.

### 5.2 GAT optimisation curves (script 002)

The scatter plots in the optimisation output show how test accuracy varies with each
individual hyperparameter. If a parameter plot shows no clear trend, that parameter
has limited impact on this dataset and the default value is acceptable.

### 5.3 Augmentation improvement (script 003)

Compare `Accuracy inicial` and `Accuracy final` in the console output. The spatial
augmentation is expected to yield the greatest improvement when many boundary nodes
exist (i.e., when lithological contacts are spatially dense relative to the sampling
network).

The per-class `classification_report` shows which lithological units benefit most
from augmentation. Classes with low recall in the initial model typically show the
greatest improvement.

---

## Troubleshooting

### Issue 1: `CUDA not available` or model runs on CPU only

This is not an error. All three scripts automatically fall back to CPU if no
CUDA-compatible GPU is detected. To explicitly force CPU execution you can add the
following line at the top of the script (after the imports):

```python
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

### Issue 2: `torch-geometric` installation fails

`torch-geometric` wheel compatibility depends on the PyTorch version and platform.
Install it with the explicit index URL that matches your PyTorch version:

```bash
# Example for PyTorch 2.4.0, CPU only
pip install torch-geometric==2.6.1 \
    torch-scatter==2.1.2 \
    torch-sparse==0.6.18 \
    -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
```

Replace `cpu` with `cu118` or `cu121` for CUDA 11.8 or CUDA 12.1, respectively.
Consult <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>
for the correct URL for your configuration.

### Issue 3: `FileNotFoundError: figuras_paper` directory not found

Script `001` saves all figures to the `figuras_paper/` directory. If this directory
does not exist, the `guardar_grafica` helper function raises a `FileNotFoundError`.
Create the directory before running the scripts:

```bash
mkdir -p figuras_paper
```

### Issue 4: `'< .1'` causes type conversion errors

The raw dataset contains the string `'< .1'` for measurements below the instrument
detection limit. Each script replaces these with `0` at load time:

```python
datos.replace('< .1', 0, inplace=True)
```

If you encounter `ValueError` during `float` conversion, ensure this line executes
before any numerical operations. The replacement must occur before column selection
and scaling.

---

## Summary of the Full Pipeline

```
data/final_Coordenadasl.csv
        │
        ▼
001_ML_basics_predictions.py
  ├── Baseline classifiers: LR, SVM, RF, Ensemble
  ├── 5-fold cross-validation evaluation
  └── Figures → figuras_paper/
        │
        ▼
002_optimizacion_3ml.py
  ├── Spatial k-NN graph construction (k=5, UTM coordinates)
  ├── Grid search over GAT hyperparameters
  ├── Best config → best_hyperparams_<timestamp>.json
  └── All results → optimization_results.pkl / .csv
        │
        ▼
003_data_augumentation.py
  ├── Train optimised GAT model
  ├── Identify and augment boundary nodes (×3)
  ├── Reassignment analysis
  └── Final accuracy + per-class classification report
```

---

*For further details on data provenance, model architecture, and experimental
results, refer to the associated manuscript submitted to Computers & Geosciences
(Elsevier).*
