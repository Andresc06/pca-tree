# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

DATAFILE = "wine_quality.csv"
SCALER = "standard"  # options: 'standard', 'minmax01', 'minmax-11'
CORRELATIONFILE = "wine_quality_correlation_matrix.csv"
HEATMAPFILE = "wine_quality_correlation_heatmap.png"
SHOWHEATMAP = False
TESTSIZE = 0.2
RANDOMSTATE = 42
MAXITER = 1000
N_COMPONENTS = 4
CORRELATIONTHRESHOLD = 0.8
CLASSWEIGHT = None  # options: None, 'balanced'

