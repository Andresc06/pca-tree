# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import pca_config as cfg
import pca_functions as fns
import pandas as pd
from sklearn.model_selection import train_test_split

# load the dataset
print("\nLoading dataset", cfg.DATAFILE , "...", end="")
df = pd.read_csv(cfg.DATAFILE)
print("done", end="\n\n")

# report missing values
df = df.replace("?", pd.NA) # replace '?' with NaN if any
fns.nan_report(df)
print()

# drop duplicates if any
print('Dropping duplicated values...')
df.drop_duplicates(keep='first', inplace=True)
# print the count of unique rows after dropping duplicates
print(f"Number of unique rows after dropping duplicates: {df.shape[0]}\n")

# print summary statistics for numerical features
print("Summary statistics for numerical features:")
print(df.describe())
print()

# visualize data distributions and relationships
fns.visualize_data(df, 'data_stats')

# get correlation matrices
correlation_matrix = df.corr()

# save correlation matrix to CSV
correlation_matrix.to_csv(cfg.CORRELATIONFILE)

# make and save a heatmap of the feature-only correlation matrix
fns.correlation_heatmap(correlation_matrix, show_plot=cfg.SHOWHEATMAP)
print("Correlation matrix heatmap saved as:", cfg.HEATMAPFILE, end="\n\n")

# show top correlated features with quality label using the full matrix (includes target)
top_feats = correlation_matrix['quality'].abs().sort_values(ascending=False)
print("Top features by absolute correlation with quality:\n", top_feats.drop('quality').head(5))
print()

# show top less correlated features with quality label using the full matrix (includes target)
print("Less correlated features by absolute correlation with quality:\n", top_feats.drop('quality').tail(5).sort_values(ascending=True))
print()

print("Scaling numerical features using", cfg.SCALER, "scaler...")
# we take out the quality column to avoid scaling it
numeric_df = df.drop(columns=['quality'])
if cfg.SCALER == 'standard':
    print("Using StandardScaler to standardize features.")
elif cfg.SCALER == 'minmax01':
    print("Using Min-Max scaling to be in the range 0,1.")
elif cfg.SCALER == 'minmax-11':
    print("Using Min-Max scaling to be in the range -1,1.")
df = fns.scaler(numeric_df, df)
print("After scaling numerical features, showing mins and maxs:")
print(df[numeric_df.columns].agg(['min', 'max']).T, end="\n\n")

# print summary statistics for quality label
print("Summary statistics for quality label:")
print(df['quality'].value_counts(normalize=True))
print()

# create a binary target column, keep the original numeric quality
# quality > 5 is good (1), else bad (0)
df['quality_rate'] = [1 if x > 5 else 0 for x in df['quality']]
print()

# print summary statistics for quality rate label
print("Summary statistics for quality rate label:")
print(df['quality_rate'].value_counts(normalize=True))
print()

# drop highly correlated features (correlation > cfg.CORRELATIONTHRESHOLD) using feature-only correlations
shape_before = df.shape
dropped, df = fns.remove_highly_correlated_features(df, correlation_matrix, threshold=cfg.CORRELATIONTHRESHOLD)
print("Identified highly correlated features (correlation >", cfg.CORRELATIONTHRESHOLD, "):", end="")
if not dropped:
    print("None", end="\n\n")
else:
    print("\nDropping highly correlated features:", dropped, end="\n\n")
    print("Shape before dropping highly correlated features:", shape_before)
    print("Shape after dropping highly correlated features:", df.shape, end="\n\n")

# move quality column to the end (if it's not already there)
target = df.pop('quality')
df['quality'] = target

# save the cleaned dataset
df.to_csv("cleaned_" + cfg.DATAFILE, index=False)
print("Cleaned dataset saved as 'cleaned_" + cfg.DATAFILE + "'.", end="\n\n")

train_df, test_df = train_test_split(df, test_size=cfg.TESTSIZE, random_state=cfg.RANDOMSTATE, stratify=df['quality_rate'])
train_df.to_csv("train_" + cfg.DATAFILE, index=False)
test_df.to_csv("test_" + cfg.DATAFILE, index=False)
print("Train and test datasets saved as 'train_" + cfg.DATAFILE + "' and 'test_" + cfg.DATAFILE + "'.")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape, end="\n\n")
print("Train target distribution:")
print(train_df['quality_rate'].value_counts(normalize=True), end="\n\n")
print("Test target distribution:")
print(test_df['quality_rate'].value_counts(normalize=True), end="\n\n")
print()