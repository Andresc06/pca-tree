# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tree_config as cfg
import tree_functions as fns
import pandas as pd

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

# print summary statistics for Type (target) label
print("Summary statistics for Type (target) label:")
print(df['Type'].value_counts(normalize=True))
print()

# print summary statistics for numerical features
print("Summary statistics for numerical features:")
numerical_features = df.drop(columns=['Type'])
print(numerical_features.describe())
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

# show top correlated features with Type label using the full matrix (includes target)
top_feats = correlation_matrix['Type'].abs().sort_values(ascending=False)
print("Top features by absolute correlation with Type:\n", top_feats.drop('Type').head(5))
print()

# show top less correlated features with Type label using the full matrix (includes target)
print("Less correlated features by absolute correlation with Type:\n", top_feats.drop('Type').tail(5).sort_values(ascending=True))
print()

#drop highly correlated features (correlation > cfg.CORRELATIONTHRESHOLD)
shape_before = df.shape
dropped, df = fns.remove_highly_correlated_features(df, correlation_matrix, threshold=cfg.CORRELATIONTHRESHOLD)
print("Identified highly correlated features (correlation >", cfg.CORRELATIONTHRESHOLD, "):", end="")
if not dropped:
    print("None", end="\n\n")
else:
    print("\nDropping highly correlated features:", dropped, end="\n\n")
    print("Shape before dropping highly correlated features:", shape_before)
    print("Shape after dropping highly correlated features:", df.shape, end="\n\n")

# Encode target labels with value between 0 and n_classes-1
le = LabelEncoder()
df['Type'] = le.fit_transform(df['Type'])   # returns 0 = 'Kama', 1 = 'Rosa', 2 = 'Canadian'

# Move target column to the end
target = df.pop('Type')
df['Type'] = target

# save the cleaned dataset
df.to_csv("cleaned_" + cfg.DATAFILE, index=False)
print("Cleaned dataset saved as 'cleaned_" + cfg.DATAFILE + "'.", end="\n\n")

# split into train and test sets
train_df, test_df = train_test_split(df, test_size=cfg.TESTSIZE, random_state=cfg.RANDOMSTATE, stratify=df['Type'])
train_df.to_csv("train_" + cfg.DATAFILE, index=False)
test_df.to_csv("test_" + cfg.DATAFILE, index=False)
print("Train and test datasets saved as 'train_" + cfg.DATAFILE + "' and 'test_" + cfg.DATAFILE + "'.")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape, end="\n\n")
print("Train target distribution:")
print(train_df['Type'].value_counts(normalize=True), end="\n\n")
print("Test target distribution:")
print(test_df['Type'].value_counts(normalize=True), end="\n\n")
print()