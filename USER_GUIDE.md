# User Guide

## Overview

This repository implements a machine learning pipeline for lithological classification of geochemical samples collected in the Comunidad de Madrid (Spain). The workflow consists of three sequential scripts. The first script (`001_ML_basics_predictions.py`) establishes baseline performance using classical classifiers and performs feature selection. The second script (`002_optimizacion_3ml.py`) carries out hyperparameter optimisation of a three-layer Graph Attention Network (GAT), treating the spatial distribution of samples as a graph. The third script (`003_data_augumentation.py`) applies geospatially-aware data augmentation at lithological boundary zones and an iterative node relabelling strategy to improve classification accuracy. A shared utility module (`helpers.py`) provides common preprocessing classes, evaluation functions, and plotting routines used by all three scripts.

---

## Script 001_ML_basics_predictions.py

### Purpose

Trains and evaluates six classical classifiers (Logistic Regression, SVM, Random Forest, and a soft-voting ensemble) on the full 33-element geochemical feature set. Applies grid-search hyperparameter optimisation to each model. Performs an extensive feature selection analysis using four complementary methods (Random Forest importance, permutation importance, F-score, and recursive feature elimination with cross-validation) to determine the optimal subset of geochemical elements for classification.

### Inputs

| Item | Details |
|---|---|
| **Data file** | `data/final_Coordenadasl.csv` — comma-separated, first column used as index |
| **Required columns** | `Litología` (target label), `X`, `Y` (UTM coordinates), `Secuencia`, `Ref. IGME`, `Localización`, `Etiqueta` (metadata dropped before modelling), and the 33 geochemical element columns listed below |
| **Geochemical columns** | `Ag`, `Al`, `As`, `Au`, `Ba`, `Bi`, `Ca`, `Cd`, `Co`, `Cr`, `Cu`, `Fe`, `Ga`, `Hg`, `K`, `La`, `Mg`, `Mn`, `Mo`, `Na`, `Ni`, `P`, `Pb`, `Sb`, `Sc`, `Se`, `Sr`, `Th`, `Ti`, `Tl`, `U`, `V`, `Zn` |
| **Expected format** | Values below detection limit are encoded as the string `'< .1'`; the script replaces these with `0` automatically |
| **helper dependency** | `helpers.py` must be present in the same directory |

### Key Configurable Parameters

| Parameter | Location | Default | Description |
|---|---|---|---|
| `test_size` | `StratifiedShuffleSplit` call (line 44) | `0.2` | Fraction of samples reserved for testing |
| `random_state` | `StratifiedShuffleSplit` and `train_test_split` (lines 44, 49) | `42` | Random seed for reproducibility |
| `n_splits` | `StratifiedShuffleSplit` (line 44) | `1` | Number of train/test splits |
| `num_attribs` | List definition (lines 84–87) | 33 elements | Geochemical columns used as features; edit this list to add or remove elements |
| `param_grid` (classifiers) | Dictionary (lines 150–170) | See source | Hyperparameter search space for SVM, Logistic Regression, and Random Forest |
| `k_values` | List (line 350) | `[5, 8, 10, 12, 15, 18, 20, 25, 30, 33]` | Numbers of top-ranked features evaluated during performance vs. feature-count analysis |
| `n_repeats` | `permutation_importance` call (line 233) | `10` | Number of permutation repeats for permutation importance |
| `cost_benefit_threshold` | Inline variable (line 723) | `20` (percent) | Minimum feature reduction (%) required to recommend dimensionality reduction |
| `accuracy_threshold` | Inline variable (line 724) | `0.005` | Minimum accuracy improvement required to recommend reduction |

### Outputs

| File | Description |
|---|---|
| `resultados_metales.csv` | Test-set metrics (accuracy, std, MSE, MAE, precision, recall, F1) for each optimised classifier |
| `scatter_feature_selection_fixed_scale.png` | Three-panel scatter plot of train and test accuracy vs. number of features for the three feature-selection methods, colour-coded by overfitting magnitude |
| `figuras_paper/cdf1`, `figuras_paper/cdf2` | Cumulative distribution plots comparing the class distribution in the stratified and non-stratified train/test splits |
| `figuras_paper/correration_matrix_2` | Heatmap of the pairwise Pearson correlation matrix of the geochemical features |
| `figuras_paper/matirx` | Normalised confusion matrices for all baseline classifiers and the voting ensemble (6 panels) |
| `figuras_paper/matrices_optimizadas` | Normalised confusion matrices for the grid-search-optimised classifiers (3 panels) |

> **Note:** the `figuras_paper/` directory must exist before running the script; the helper function `guardar_grafica` saves all figures there without creating the directory automatically.

### Expected Behaviour and Console Output

On a standard desktop CPU the script completes in 15–45 minutes, depending largely on the grid-search over SVM and the RFECV step. Typical console output includes:

- Data type summary from `datos.dtypes`
- Per-model training progress messages (`"Training <name>..."`)
- Grid-search verbose output for each parameter combination (`verbose=5`)
- Feature importance rankings from all four methods
- Per-k-value accuracy table (train / test / difference)
- Consensus metals list
- Cost-benefit analysis and final recommendation
- Final comparison table of original vs. reduced feature sets

Typical test accuracy for Logistic Regression is in the range 0.55–0.70, for SVM 0.60–0.72, and for Random Forest 0.65–0.75. The voting ensemble generally matches or marginally exceeds the best single classifier.

### Modifying the Model Set

The classifiers trained in the baseline phase are defined in the `modelos_probados` dictionary (lines 116–120):

```python
modelos_probados = {
    'softmax_reg': LogisticRegression(...),
    'svm_clf':     SVC(...),
    'rnd_clf':     RandomForestClassifier(...),
}
```

To **add a classifier** (e.g., a K-Nearest Neighbours model):

1. Import the class at the top of the file (e.g., `from sklearn.neighbors import KNeighborsClassifier`).
2. Add an entry to `modelos_probados`:
   ```python
   'knn_clf': KNeighborsClassifier(n_neighbors=5),
   ```
3. Add a corresponding entry to `param_grid` with the parameters to optimise:
   ```python
   'knn_clf': {'n_neighbors': [3, 5, 7, 11]},
   ```

To **remove a classifier**, delete its entry from both `modelos_probados` and `param_grid`. The voting classifier is built automatically from `modelos_probados`, so it will update accordingly.

---

## Script 002_optimizacion_3ml.py

### Purpose

Performs systematic hyperparameter optimisation of a three-layer Graph Attention Network (GAT) for lithological classification. Each geochemical sample is treated as a node; edges connect each node to its *k* nearest spatial neighbours, encoding geological proximity. The script evaluates up to `max_configs` randomly sampled configurations from a user-defined hyperparameter grid, reports the top configurations, trains a final model with extended epochs using the best configuration found, and optionally runs an expanded search if the optimised model does not outperform the baseline.

### Inputs

| Item | Details |
|---|---|
| **Data file** | `data/final_Coordenadasl.csv` — same format as described for script 001 |
| **Required columns** | `Litología`, `X`, `Y`, `Secuencia`, `Ref. IGME`, `Localización`, `Etiqueta` |
| **No pre-computed inputs required** | This script builds the graph and trains from scratch |

### Key Configurable Parameters

| Parameter | Location | Default | Description |
|---|---|---|---|
| `k` (spatial graph) | Line 56 | `5` | Number of nearest spatial neighbours used to construct graph edges |
| `GLOBAL_SEED` | Line 32 | `42` | Global random seed applied to Python, NumPy, and PyTorch |
| `test_size` | `train_test_split` (line 63) | `0.2` | Fraction of nodes reserved for the test set |
| `val_size` | Second `train_test_split` (line 65) | `0.25` of 80% = 20% total | Fraction of training nodes used for validation |
| `param_grid` (GAT) | Dictionary in `optimize_gat3_hyperparameters()` (lines 526–535) | See source | Search space for `hidden_channels`, `heads`, `dropout`, `learning_rate`, `weight_decay`, `optimizer`, `use_batch_norm`, `activation` |
| `max_configs` | Argument to `optimizer.grid_search()` (line 541) | `30` | Maximum number of hyperparameter configurations evaluated; increase for a more thorough search at higher computational cost |
| `max_epochs` (fast training) | `train_model_fast()` default (line 166) | `150` | Maximum training epochs during the optimisation search |
| `patience` (fast training) | `train_model_fast()` default (line 166) | `15` | Early-stopping patience during the optimisation search |
| `max_epochs` (final model) | Training loop in `optimize_gat3_hyperparameters()` (line 584) | `300` | Extended training epochs for the final model |
| `patience` (final model) | Inline variable (line 604) | `25` | Early-stopping patience for the final model |
| `expanded_param_grid` | Dictionary in `expand_search_space()` (lines 781–790) | See source | Wider search space used if the optimised model does not beat the baseline |
| `max_configs` (expanded) | Argument in `expand_search_space()` (line 794) | `50` | Configurations evaluated in the expanded search |

### Outputs

| File | Description |
|---|---|
| `optimization_results.pkl` | Python pickle containing a dictionary with keys: `best_config`, `baseline_accuracy`, `optimized_accuracy`, `improvement`, `all_results`, `results_dataframe` |
| Console output | Top-5 configurations, parameter impact correlations, best configuration summary, baseline vs. optimised comparison table |
| Inline matplotlib figures | Test-accuracy distribution, scatter plots of each hyperparameter vs. accuracy, parameter correlation heatmap (displayed interactively; not saved to disk by default) |

> **Note:** The pre-computed file `best_hyperparams_20250705_193918.json` in the repository root was produced by a separate optimisation run (see `metales_NN.py`) and contains the best configuration actually used in the paper. It is not written by `002_optimizacion_3ml.py` itself.

### Expected Behaviour and Runtime

With `max_configs=30` and default parameters on a CPU, one full run takes approximately 20–60 minutes. On a CUDA-capable GPU, runtime drops to a few minutes. The console prints progress for each configuration (`"--- Configuration i/N ---"`), followed by test accuracy, validation accuracy, F1, parameter count, and elapsed time. After all configurations are evaluated, a summary table is printed and the final model is trained.

### How to Reuse Saved Hyperparameters

To skip re-running the optimisation and use the pre-computed best configuration directly:

```python
import json

with open('best_hyperparams_20250705_193918.json', 'r') as f:
    saved = json.load(f)

best_config = saved['best_hyperparams']

# Instantiate the model directly with the saved configuration
model = OptimizedGAT3Layers(
    in_channels=data.num_node_features,
    hidden_channels=best_config['hidden_channels'],
    num_classes=len(torch.unique(data.y)),
    heads=best_config['heads'],
    dropout=best_config['dropout'],
    use_batch_norm=False,
    activation=best_config['activation']
)
```

The JSON file includes the keys `hidden_channels`, `heads`, `dropout`, `learning_rate`, `weight_decay`, `activation`, `max_epochs`, `patience`, `num_layers`, and several augmentation-related parameters. Use only the architecture keys (`hidden_channels`, `heads`, `dropout`, `activation`) when instantiating `OptimizedGAT3Layers`.

Similarly, the full optimisation results can be restored from the pickle file:

```python
import pickle

with open('optimization_results.pkl', 'rb') as f:
    results = pickle.load(f)

print(results['best_config'])
print(f"Best accuracy: {results['optimized_accuracy']:.4f}")
```

---

## Script 003_data_augumentation.py

### Purpose

Applies geospatially-aware data augmentation and iterative node relabelling to improve the performance of the GAT classifier on boundary zones (lithological contacts). The pipeline consists of five sequential steps:

1. Train a baseline `OptimalGAT3Model` (three-layer GAT, fixed architecture).
2. Identify boundary nodes where the spatial neighbourhood contains samples from more than two different lithologies.
3. Generate synthetic samples at boundary zones by interpolating feature vectors of same-class neighbours, with small controlled spatial and geochemical noise.
4. Analyse all original nodes as candidates for relabelling using neighbourhood consistency criteria.
5. Apply relabellings that improve test accuracy (without re-training the model), then produce final confusion matrices and ROC curves.

### Inputs

| Item | Details |
|---|---|
| **Data file** | `data/final_Coordenadasl.csv` — same format as described for script 001 |
| **Required columns** | `Litología`, `X`, `Y`, and the same geochemical element columns; columns `Secuencia`, `Ref. IGME`, `Localización`, `Etiqueta` are dropped automatically |
| **Optional pre-computed hyperparameters** | `best_hyperparams_20250705_193918.json` — if the user wishes to load the optimised configuration rather than using the script's hard-coded values, the JSON file must be loaded manually before instantiating the model (see the section above) |
| **Background image** | `download.png` — a map image used by `representar_metales()` to overlay pie charts of metal concentrations; must be present in the working directory if that function is called |

### Key Configurable Parameters

| Parameter | Location | Default | Description |
|---|---|---|---|
| `k` (spatial graph) | Line 64 | `5` | Nearest neighbours for graph edge construction |
| `random_state` | `train_test_split` calls (lines 69, 72) | `42` | Reproducibility seed |
| `hidden_channels` | `OptimalGAT3Model.__init__` (line 100) | `32` | Hidden feature dimensionality of each GAT layer |
| `heads` | `OptimalGAT3Model.__init__` (line 101) | `4` | Number of attention heads per GAT layer |
| `dropout` | `OptimalGAT3Model.__init__` (line 102) | `0.25` | Dropout probability applied after each GAT layer |
| `max_epochs` (Step 1) | Training loop (line 150) | `200` | Maximum training epochs for the initial model |
| `patience` (Step 1) | Inline variable (line 147) | `20` | Early-stopping patience for the initial model |
| `k` (boundary detection) | `find_boundary_zones` call (line 201) | `6` | Neighbourhood size for identifying boundary nodes |
| `augmentation_factor` | `augment_boundary_nodes_x3` (line 248) | `3` | Number of synthetic samples generated per boundary node |
| `max_relabeling_iterations` | `iterative_relabeling` call (line 1401) | `3` | Maximum number of relabelling iterations |
| `max_proposals` | `evaluate_relabeling_batch` (line 1370) | `5` | Maximum relabelling proposals tested per iteration |
| `confidence_threshold` | `propose_relabeling` (line 1246) | `1.5` (ratio) | Minimum weight ratio between the most and second most probable neighbour class to consider a relabelling candidate |

### Outputs

| Output | Description |
|---|---|
| `figuras_paper/litos` | Spatial scatter map of the original lithological classes (UTM coordinates, colour by class) |
| Multiple `plt.show()` calls | Interactive figures displayed but not saved by default: training curves, confusion matrices (before and after relabelling), boundary-zone maps, accuracy comparison bar charts, ROC curves for each class |
| Console metrics | Per-class confusion matrix in percent, `classification_report` (precision, recall, F1 per class), boundary error statistics, relabelling statistics (candidates identified, changes applied, per-class gain) |

> **Note:** Most figures in `003_data_augumentation.py` are shown interactively via `plt.show()` and are not written to disk. To persist them, replace each `plt.show()` call with `plt.savefig('figuras_paper/<name>.png', dpi=300, bbox_inches='tight')`.

### Expected Behaviour

On a CPU, the full script takes approximately 30–90 minutes due to repeated neighbourhood searches during augmentation and relabelling. On a CUDA GPU, training steps are significantly faster, though neighbourhood computations remain CPU-bound. The target test accuracy is ≥ 0.75; the script explicitly reports whether this threshold is met. If the relabelling step does not improve accuracy for a given candidate, the change is reverted, so the procedure is conservative by design.

---

## helpers.py — Utility Functions

| Function / Class | Signature | Description |
|---|---|---|
| `DataFrameSelector` | `(atribute_names: list)` → scikit-learn transformer | Sklearn-compatible transformer that selects named columns from a DataFrame and returns a NumPy array; used inside `Pipeline` objects |
| `guardar_grafica` | `(fig, carpeta: str, name: str)` → None | Saves a matplotlib `Figure` to `os.path.join(carpeta, name)` with `bbox_inches='tight'` and closes the figure |
| `evaluacion_logistica` | `(modelo, x: ndarray, y: ndarray)` → `pd.Series` | Computes 5-fold cross-validated accuracy (mean and std), MSE, MAE, macro precision, macro recall, and macro F1 for a fitted sklearn estimator |
| `matriz_confusion` | `(modelo, x: ndarray, y: ndarray, label_encoder)` → `ndarray` | Returns a row-normalised confusion matrix (float, values 0–1) computed by 5-fold cross-validated predictions |
| `representar_CDF` | `(datos_train_labels, datos_test_labels, index: str)` → None | Plots and saves the cumulative distribution of class labels for the train and test sets to `figuras_paper/cdf<index>` |
| `representar_martriz_correlacion` | `(corr_matrix: DataFrame)` → None | Plots and saves a lower-triangle heatmap of a Pearson correlation matrix to `figuras_paper/correration_matrix_2` |
| `representar_metales` | `(df: DataFrame)` → None | Plots a spatial map of the study area where each sample location is shown as a pie chart of the top-3 most abundant elements; requires `download.png` in the working directory |
| `representar_metales_datos` | `(x, y, yy, title: str, encoder)` → None | Plots a UTM scatter map coloured by encoded class labels with a legend showing lithology names; saves to `figuras_paper/<title>` |
| `calculate_roc_auc` | `(model, x_train, y_train_binarized, x_test, y_test_binarized)` → `(fpr: dict, tpr: dict, roc_auc: dict)` | Trains a One-vs-Rest wrapper around the model and computes per-class ROC curves and AUC values |
| `plot_roc_auc` | `(model, fpr, tpr, roc_auc, n_classes: int)` → None | Plots per-class ROC curves in a grid layout (shown interactively) |
| `optimizar_grid` | `(model, x, y, param_grid: dict)` → `dict` | Runs `GridSearchCV` with 5-fold cross-validation scored by weighted F1 (`verbose=5`) and returns the best hyperparameters |
| `optimizar_rand` | `(model, x, y, param_grid: dict)` → `dict` | Runs `RandomizedSearchCV` with 5-fold cross-validation scored by weighted F1 (`verbose=2`) and returns the best hyperparameters |
| `representar_matrices` | `(ncol, nrow, matrices_confusion: dict, cmap, vmin, vmax, label_encoder, filename: str)` → None | Plots a grid of normalised confusion matrices (one per classifier) and saves to `figuras_paper/<filename>` |
| `representar_roc_auc` | `(fpr, tpr, roc_auc, modelos: dict)` → None | Plots per-class ROC curves for multiple models in a 3×2 subplot grid (shown interactively) |

---

## Data Format Requirements

### Required CSV Structure

The input file `data/final_Coordenadasl.csv` must satisfy the following requirements:

- **Encoding:** UTF-8 or ASCII
- **Delimiter:** comma (`,`)
- **First column:** row index (read with `index_col=0`)
- **Mandatory columns:**

| Column name | Type | Description |
|---|---|---|
| `Litología` | string | Target lithological class label |
| `X` | float | UTM easting coordinate (ETRS89 zone 30N recommended) |
| `Y` | float | UTM northing coordinate |
| `Secuencia` | any | Metadata column; dropped before modelling |
| `Ref. IGME` | any | Metadata column; dropped before modelling |
| `Localización` | any | Metadata column; dropped before modelling |
| `Etiqueta` | any | Metadata column; dropped before modelling |
| 33 element columns | numeric or `'< .1'` | Geochemical concentrations for Ag, Al, As, Au, Ba, Bi, Ca, Cd, Co, Cr, Cu, Fe, Ga, Hg, K, La, Mg, Mn, Mo, Na, Ni, P, Pb, Sb, Sc, Se, Sr, Th, Ti, Tl, U, V, Zn |

Values encoded as the string `'< .1'` (below detection limit) are automatically replaced with `0`.

### Adapting the Scripts to a New Dataset

**Changing the target column name.** If the lithology column is named differently (e.g., `"Lithology"`), update the following in each script:

- `datos["Litología"]` → `datos["Lithology"]`
- In the `split.split()` call and wherever `datos["Litología"]` is referenced for labels.

**Changing the geochemical feature list.** Edit the `num_attribs` list in `001_ML_basics_predictions.py` to include only the element columns present in the new dataset:

```python
num_attribs = ['Fe', 'Al', 'Ca', ...]  # Replace with your column names
```

In `002_optimizacion_3ml.py` and `003_data_augumentation.py`, the features are selected by dropping non-feature columns:

```python
x = datos.drop(columns=['Litología', 'Secuencia', 'Ref. IGME', 'Localización', 'Etiqueta'])
```

Edit this `drop` call to match the metadata column names in the new dataset. All remaining columns are treated as features.

**Changing the coordinate columns.** Update the references to `datos[['X', 'Y']]` in the graph-construction sections of scripts 002 and 003 to use the new coordinate column names.

---

## Common Adjustments

### Changing the Train/Test Split Ratio

In `001_ML_basics_predictions.py`, the split is controlled by `StratifiedShuffleSplit`:

```python
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
```

Change `test_size` to the desired fraction (e.g., `0.3` for a 70/30 split). The same ratio is used in `train_test_split` on the next line for the non-stratified comparison; update both for consistency.

In scripts 002 and 003, the split is performed with:

```python
train_val_indices, test_indices = train_test_split(
    range(len(x)), test_size=0.2, stratify=y, random_state=42
)
```

Change `test_size` here and in the subsequent validation split accordingly.

### Disabling GPU (CPU-only Run)

Scripts 002 and 003 use PyTorch but do not explicitly move tensors or models to a specific device. If a CUDA GPU is available, PyTorch will use it automatically for tensor operations where device-placement calls are present. To force CPU execution, add the following after the import block in either script:

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Disable all GPUs
```

Alternatively, explicitly set the device and move data:

```python
device = torch.device('cpu')
data.x = data.x.to(device)
data.y = data.y.to(device)
data.edge_index = data.edge_index.to(device)
model = model.to(device)
```

Note that on CPU the optimisation in script 002 may take significantly longer (30–90 minutes per run).

### Skipping Feature Selection (Running Only the Classification Part of 001)

The feature selection analysis (lines 203 onward in `001_ML_basics_predictions.py`) is computationally intensive due to RFECV and repeated model training across k-values. To run only the baseline classification and optimisation steps, execute the script up to and including line 201 (where `resultados_final.to_csv('resultados_metales.csv')` is called) and then stop. In an interactive environment (Spyder, Jupyter, VS Code with Jupyter cells), this corresponds to running only the cells up to and including the `# Imprimir los resultados optimizados` cell.

If running the script non-interactively, you can comment out the feature selection block or use the following guard at the top of the feature selection section:

```python
RUN_FEATURE_SELECTION = False  # Set to True to enable

if RUN_FEATURE_SELECTION:
    # === ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS ===
    ...
```
