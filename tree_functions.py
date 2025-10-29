# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import pandas as pd
import numpy as np
import tree_config as cfg
import matplotlib.pyplot as plt
import seaborn as sns

def nan_report(df):
    """
    Report the number of missing and non-missing values for each column in the dataframe.
    
    @param df: the dataframe to report on
    @return: na
    @exception None
    """
    print("Missing values report:")
    summary = pd.DataFrame({
        "total": len(df),
        "missing": df.isna().sum(),
        "non_missing": df.notna().sum()
    })
    print(summary)

def visualize_data(df, filename):
    """
    This function generates and saves visualizations for the given dataset and
    it saves them as PNG files with the specified filename prefix. It includes:
        - Histogram of a feature
        - Boxplot of a feature by label
        - Pairplot of selected features

    @param df (DataFrame) : The input DataFrame containing the dataset.
    @param filename (str) : The filename to save the visualizations.

    @return na : na

    @exception na : na

    @note na
    """

    # Histogram of Type
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Type'], bins=10, kde=True)
    plt.title('Distribution of Wheat Seed Type')
    plt.xlabel('Type')
    plt.ylabel('Frequency')
    plt.savefig(f"{filename}_histogram.png")
    plt.close()

    # Boxplot of a feature by Type
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Type', y='Area', data=df)
    plt.title('Boxplot of Area by Wheat Seed Type')
    plt.xlabel('Type')
    plt.ylabel('Area')
    plt.savefig(f"{filename}_boxplot.png")
    plt.close()

    # Boxplot of all features that contribute to Type
    plt.figure(figsize=(10, 6))
    dfs = df.drop(columns=['Type'])
    dfs.plot.box(rot=45, figsize=(14,6))
    plt.title('Boxplots for all features that contribute to Type')
    plt.savefig(f"{filename}_boxplots.png")
    plt.close()

    # Pairplot of selected features
    selected_features = ['Area', 'Perimeter', 'Compactness', 'Kernel.Length', 'Kernel.Width', 'Type']
    sns.pairplot(df[selected_features], hue='Type')
    plt.savefig(f"{filename}_pairplot.png")
    plt.close()

def correlation_heatmap(correlation_matrix, show_plot=False):
    """
    Plot a heatmap of the correlation matrix for numerical features in the dataframe.
    @param df:
    @return: na
    @exception None
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', fmt=".2f", cbar=True)
    plt.title("Correlation Matrix Heatmap from wheat seed dataset")
    # save the heatmap
    plt.savefig(cfg.HEATMAPFILE)
    plt.close()
    return

def remove_highly_correlated_features(df, correlation_matrix, threshold=0.80):
    """
    Remove highly correlated features from the dataframe based on the correlation matrix and threshold.
    @param df: the original dataframe
    @param correlation_matrix: the correlation matrix of the dataframe
    @param threshold: the correlation threshold for dropping features
    @return: to_drop: list of dropped features
             df: modified dataframe with highly correlated features removed
    @exception None
    13. Note: This function assumes that the input dataframe and correlation matrix are valid
    and that the correlation matrix is symmetric and has the same columns as the dataframe.
    """
    upper = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column].abs() > cfg.CORRELATIONTHRESHOLD)]
    return to_drop, df.drop(columns=to_drop)