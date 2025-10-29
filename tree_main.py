# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import tree_config as cfg
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree as sk_plot_tree
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import xgboost

# 1. Load Data
train = pd.read_csv("train_" + cfg.DATAFILE)
test = pd.read_csv("test_" + cfg.DATAFILE)

# 2. Split features and target (label)
X_train = train.drop(columns=['Type'])
y_train = train['Type']

X_test = test.drop(columns=['Type'])
y_test = test['Type']

# 3. Define and train a Decision Tree

# === Decision Tree / Random Forest ===
clf = RandomForestClassifier(n_estimators=cfg.N_ESTIMATOR, random_state=cfg.RANDOMSTATE, criterion=cfg.CRITERION, max_depth=cfg.MAXDEPTH)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# === XGBoost (Extreme Gradient Boosting) using the same GridSearch approach ===
xgb_param_grid = {
    'n_estimators': cfg.N_ESTIMATORS,
    'max_depth': cfg.MAXDEPTHS
}
xgb = xgboost.XGBClassifier(eval_metric=cfg.EVAL_METRIC, random_state=cfg.RANDOMSTATE)
grid_xgb = GridSearchCV(xgb, xgb_param_grid, scoring=cfg.SCORING)
grid_xgb.fit(X_train, y_train)
best_xgb = grid_xgb.best_estimator_
y_pred_xgb = best_xgb.predict(X_test)
acc_xgb = accuracy_score(y_test, y_pred_xgb)

# 4. Evaluate both tuned models
print("\n=== Evaluation: Decision Tree / Random Forest ===\n")
print("Decision Tree / Random Forest accuracy: {:.3f}".format(acc))
print("Classification report:\n", classification_report(y_test, y_pred, target_names=['Kama', 'Rosa', 'Canadian']))
print("\n=== Evaluation: XGBoost (best) ===\n")
print("XGBoost accuracy: {:.3f}".format(acc_xgb))
print("Classification report:\n", classification_report(y_test, y_pred_xgb, target_names=['Kama', 'Rosa', 'Canadian']))

# 5. Plot and save confusion matrices for both models
disp_dt = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=['Kama', 'Rosa', 'Canadian'],
    cmap='Blues',
    values_format='d'
)
plt.title('Decision Tree / Random Forest - Confusion Matrix (Wheat Seed)')
plt.tight_layout()
plt.savefig("decision_tree_confusion_matrix.png", dpi=150)
plt.close()

disp_xgb = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_xgb,
    display_labels=['Kama', 'Rosa', 'Canadian'],
    cmap='Greens',
    values_format='d'
)
plt.title('XGBoost - Confusion Matrix (Wheat Seed)')
plt.tight_layout()
plt.savefig("xgboost_confusion_matrix.png", dpi=150)
plt.close()

# 6. Feature importance from both models
importances_dt = clf.feature_importances_
print("Feature Importances from Decision Tree / Random Forest:\n")
for feature, importance in zip(X_train.columns, importances_dt):
    print(f"{feature}: {importance:.4f}")

importances_xgb = best_xgb.feature_importances_
print("\nFeature Importances from XGBoost:\n")
for feature, importance in zip(X_train.columns, importances_xgb):
    print(f"{feature}: {importance:.4f}")

# 7 Visualize the trained Decision Tree (from Random Forest)
plt.figure(figsize=(20,10))
sk_plot_tree(clf.estimators_[0], feature_names=X_train.columns, class_names=['Kama', 'Rosa', 'Canadian'], filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree Visualization (one tree from Random Forest)')
plt.tight_layout()
plt.savefig("decision_tree_visualization.png", dpi=150)
plt.close()

# 8 Visualize the trained XGBoost model (one tree)
# XGBoost tree plotting (matplotlib-based). This REQUIRES Graphviz.
plt.figure(figsize=(20,10))
# plot the first tree (num_trees=0) using the Booster object
xgboost.plot_tree(best_xgb.get_booster(), tree_idx=0)
plt.title('XGBoost Visualization (tree 0)')
plt.tight_layout()
plt.savefig("xgboost_visualization.png", dpi=150)
plt.close()