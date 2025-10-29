# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import pca_config as cfg
import pandas as pd
from ucimlrepo import fetch_ucirepo

"""
Load the wine quality dataset from UCI Machine Learning Repository
and save it as a CSV file named 'winequality-white.csv'.
"""
# Wine quality dataset ID in UCI ML Repository
# URL: https://archive.ics.uci.edu/dataset/186/wine+quality
# ID: 186
# The dataset contains information about wine samples and their quality ratings.
# The task is to predict the quality of the wine based on its features.

# fetch dataset
print("Fetching wine quality dataset...", end="")
wine_quality = fetch_ucirepo(id=186)
print("Done.")

# Combine features and target(s)
df = pd.concat([wine_quality['data']['features'], wine_quality['data']['targets']], axis=1)
df.columns = list(wine_quality['data']['features'].columns) + list(wine_quality['data']['targets'].columns)
# Save to CSV
df.to_csv(cfg.DATAFILE, index=False)
print("Wine quality dataset saved as:", cfg.DATAFILE)
