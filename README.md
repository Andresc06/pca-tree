# PCA and Trees (Wine Quality & Wheat Seeds)

## Overview

This repository compares two contrasting machine learning workflows using two datasets:

* Wine Quality (UCI) — regression-style quality scores converted to a binary label for classification and PCA experiments.
* Wheat Seeds (Kaggle/UCI) — seed measurements used for multi-class classification with tree-based models.

The goal is to illustrate the trade-offs between dimensionality reduction (PCA) and interpretable tree models (Random Forest / XGBoost): how PCA produces compact, low-dimensional features that aid modeling but reduce interpretability, while tree-based models keep original features and are human-understandable.

## What this project does

* Load raw datasets (download scripts included).
* Clean and preprocess data (missing values, duplicates, scaling, target encoding).
* Perform exploratory analysis and correlation inspection (CSV + heatmap).
* Compare approaches:
    - Baseline regression/classification.
	- PCA + logistic regression.
	- Feature selection + logistic regression.
	- Random Forest and XGBoost for tree-based classification.
* Save cleaned, train, and test CSVs and produce plots (PCA scatter, explained variance, confusion matrices, tree visualizations).

## Structure

```
├── README.md
├── pca_config.py          # PCA workflow config (wine quality)
├── pca_dataload.py        # Download/load wine quality dataset
├── pca_dataprocess.py     # Preprocessing, scaling, correlation, split
├── pca_functions.py       # Helper utilities (visualization, scaling, correlation)
├── pca_main.py            # Run PCA experiments and compare models
├── tree_config.py         # Tree workflow config (wheat seeds)
├── tree_dataload.py       # Download/load wheat seeds dataset
├── tree_dataprocess.py    # Preprocessing, encoding, correlation, split
├── tree_functions.py      # Helper utilities (visualization, correlation)
└── tree_main.py           # Train/evaluate Random Forest and XGBoost
```

---

## ⚙️ Installation

### Dependencies

* Python 3.8+
* Libraries:
  * pandas
  * numpy
  * scikit-learn
  * matplotlib
  * seaborn
  * ucimlrepo (for wine dataset)
  * kagglehub (for wheat dataset)
  * xgboost (for gradient boosting)
  * graphviz (optional, for tree plots)

_NOTE: You may need to install Graphviz system package separately for tree visualization by using `sudo install graphviz` (Debian/Ubuntu)_

### Setup Instructions

1. Clone the repository:
    ```bash
    git clone <repo_url>
    cd assignment6
    ```

2. Create virtual environment (optional) and install dependencies:

   ```bash
   python3 -m venv .venv/     # Optional
   source .venv/bin/activate  # Optional
   pip install pandas numpy scikit-learn matplotlib seaborn ucimlrepo kagglehub xgboost graphviz
    ```

3. Run preprocessing and modeling scripts for either dataset:

- PCA (Wine quality):

    ```bash
    python pca_dataload.py        # (optional) fetches wine dataset
    python pca_dataprocess.py     # cleans, scales, splits -> creates train_/test_ CSVs
    python pca_main.py            # runs PCA experiments and saves plots/results
    ```

- Trees (Wheat seeds):

    ```bash
    python tree_dataload.py       # (optional) fetches wheat seeds dataset
    python tree_dataprocess.py    # cleans, encodes, splits -> creates train_/test_ CSVs
    python tree_main.py           # trains RandomForest + XGBoost and saves plots/results
    ```

## Configuration

Modify parameters in config files to experiment:

pca_config.py:

```bash
# Parameters for PCA workflow
SCALER = 'standard'            # Class balancing strategy
CORRELATION_THRESHOLD = 0.8    # Feature correlation threshold
N_COMPONENTS = 2               # Number of PCA components
CLASSWEIGHT = 'balanced'       # Class balancing strategy
```

tree_config.py:

```bash
# Parameters for Tree workflow
CORRELATION_THRESHOLD = 0.98    # Feature correlation threshold
N_ESTIMATOR = 200               # Number of trees in Random Forest
MAX_DEPTH = 4                   # Max depth of trees
CRITERION = 'gini'              # Split criterion
N_ESTIMATORS = [100, 200]       # Trees in Random Forest for hyperparameter tuning
MAX_DEPTHS = [3, 6]             # Max depths for hyperparameter tuning
EVAL_METRIC = 'error'           # Evaluation metric for XGBoost
SCORING = 'accuracy'            # Scoring metric for model evaluation
```

## Results

* **PCA outputs**:
  * Cleaned CSVs: `cleaned_*.csv`.
  * Train/test splits: `train_*.csv`, `test_*.csv`.
  * Correlation matrices: `*_correlation_matrix.csv` and heatmap PNGs.
  * PCA visuals: `pca_test_scatter.png`, `pca_test_scatter_3d.png`, `explained_variance.png`.
  * Console output: classification reports, accuracy scores, and feature importances.
* **Tree outputs**:
    * Cleaned CSVs: `cleaned_*.csv`.
    * Train/test splits: `train_*.csv`, `test_*.csv`.
    * Correlation matrices: `*_correlation_matrix.csv` and heatmap PNGs.
    * Tree visuals: `random_forest_tree.png`, `xgboost_tree.png`.
    * Console output: classification reports, accuracy scores, and feature importances.

---

##  Author

* **Andres Contreras Alvarez**

---

## References

* [UCI Machine Learning Repository – Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality)
* [Kaggle – Wheat Seeds Dataset](https://www.kaggle.com/datasets/uciml/wheat-seeds-dataset)

---

## 📜 License

This project is for **educational purposes only**. Not licensed for commercial use.

