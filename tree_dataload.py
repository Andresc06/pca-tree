# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import kagglehub
from kagglehub import KaggleDatasetAdapter
import tree_config as cfg

"""
Load the wheat seeds dataset from Kaggle 
and save it as a CSV file named 'wheat_seed.csv'.
"""
# Wheat seeds dataset on Kaggle
# URL: https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci
# The dataset contains measurements of wheat seeds from three different varieties.
# The task is to classify the variety of wheat seed based on its features.

# load dataset
print("Fetching wheat seeds dataset...", end="")
df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "jmcaro/wheat-seedsuci",
    "seeds.csv",
)
print("Done.")
# Save to CSV
df.to_csv(cfg.DATAFILE, index=False)
print("Wheat seeds dataset saved as:", cfg.DATAFILE)