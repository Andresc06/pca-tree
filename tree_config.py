# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

DATAFILE = "wheat_seed.csv"
CORRELATIONFILE = "wheat_seed_correlation_matrix.csv"
HEATMAPFILE = "wheat_seed_correlation_heatmap.png"
SHOWHEATMAP = False
CORRELATIONTHRESHOLD = 0.98
TESTSIZE = 0.2
RANDOMSTATE = 42
MAXDEPTH = 4
CRITERION = 'gini'  # options: 'gini', 'entropy'
N_ESTIMATOR = 200
N_ESTIMATORS = [100, 200]
MAXDEPTH = 4
MAXDEPTHS = [3, 6]
EVAL_METRIC = 'error'  # options: 'mlogloss', 'logloss', 'error', etc.
SCORING = 'accuracy'  # options: 'accuracy', 'f1_macro', 'roc_auc', etc.