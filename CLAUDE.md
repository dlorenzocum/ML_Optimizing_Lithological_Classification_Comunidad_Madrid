# CLAUDE.md — Context for AI Assistants

## Project Overview

This repository contains the code and data associated with the manuscript submitted to
**Computers & Geosciences** (Elsevier, ISSN 0098-3004).

**Title:** Optimizing Lithological Classification in the Comunidad de Madrid using Machine Learning

**Authors:** [add authors here]

**Objective:** Apply and optimize machine learning models (classical ML + Graph Neural Networks)
for lithological classification using geochemical and spatial data from the
Comunidad de Madrid region (Spain).

---

## Repository Structure
├── data/
│   ├── final_Coordenadasl.csv       # Main input dataset (geochemical + spatial data)
│   ├── final_Coordenadasl.xls       # Same dataset in Excel format
│   └── final_Coordenadasl.xlsx      # Same dataset in Excel format (newer)
│
├── 001_ML_basics_predictions.py     # Script 1: Baseline ML models (LR, SVM, RF, DT, KNN, MLP)
├── 002_optimizacion_3ml.py          # Script 2: Hyperparameter optimization (GAT + GNN)
├── 003_data_augumentation.py        # Script 3: Data augmentation + optimized model training
├── helpers.py                       # Shared utility functions used across scripts
├── metales_NN.py                    # Neural network architecture definition
│
├── best_hyperparams_20250705_193918.json    # Best hyperparameters found by optimization
├── optimization_results.pkl                 # Optimization results (binary, load with pickle)
├── optimization_results_20250705_193918.csv # Optimization results in CSV format
├── resultados_metales.csv                   # Final model results
├── scatter_feature_selection_fixed_scale.png # Feature selection visualization
│
├── requirements.txt    # Python dependencies        [PENDING CREATION]
├── TUTORIAL.md         # Step-by-step usage example [PENDING CREATION]
├── USER_GUIDE.md       # Inputs/outputs per script  [PENDING CREATION]
├── README.md           # Project documentation      [NEEDS COMPLETION]
└── LICENSE             # MIT License

---

## Scripts Execution Order

Run scripts in this order to reproduce the main results:

```bash
# Step 1: Baseline ML models
python 001_ML_basics_predictions.py

# Step 2: Hyperparameter optimization (GAT + GNN)
python 002_optimizacion_3ml.py

# Step 3: Data augmentation and final optimized training
python 003_data_augumentation.py
```

---

## Dependencies

Main libraries used (see `requirements.txt` for pinned versions):

- Python >= 3.9
- pandas
- numpy
- scikit-learn
- torch (PyTorch)
- torch-geometric
- matplotlib
- seaborn
- scienceplots
- scipy

---

## Journal Requirements (Computers & Geosciences)

This repository must comply with the journal's Aims & Scope GitHub policy.
The following items are **mandatory** for acceptance:

- [x] Public repository
- [x] Open source code (MIT License)
- [x] Data available in `data/` folder
- [x] No compressed files (.zip, .rar, .7z)
- [ ] Complete README with installation and usage instructions (English)
- [ ] `requirements.txt` with all pinned dependency versions
- [ ] Tutorial or how-to example for a typical use case
- [ ] User guide describing inputs, outputs, options and expected behaviour
- [ ] All code comments in English
- [ ] Link to this repository included in the manuscript text

---

## Pending Tasks

1. **Complete `README.md`** — installation, usage, reproducibility instructions, data description
2. **Create `requirements.txt`** — pin all dependency versions (use `pip freeze`)
3. **Create `TUTORIAL.md`** — step-by-step example with the provided dataset
4. **Create `USER_GUIDE.md`** — document inputs/outputs/options for each script
5. **Add GitHub "About" description** — add short description and topics to the repo
6. **Translate code comments to English** — review `001_ML_basics_predictions.py` and `helpers.py`

---

## Notes for the AI Assistant

- All documentation must be written in **English** (journal requirement)
- All code comments must also be in **English**
- The goal is full reproducibility by an independent researcher
- Do not modify the core scientific logic of the scripts unless explicitly asked
- The target audience is geoscientists with computational skills
- When editing scripts, preserve the numbered prefix convention (001_, 002_, 003_)
- The `helpers.py` module contains shared functions — changes there affect all scripts