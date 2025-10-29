# ################################################################################################
# Name: Andres Contreras Alvarez
# Assignment: PCA and Trees
# Purpose: Compare PCA and tree-based workflows by loading, cleaning, visualizing, modeling, and 
#          evaluating datasets to illustrate dimensionality reduction vs interpretability. In this 
#          case, for the PCA analysis, we focus on the wine quality dataset from the UCI Repository. 
#          And for the decision tree analysis, the wheat seeds dataset from Kaggle will be used. 
# ################################################################################################

import pandas as pd
import pca_config as cfg
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load Data
train = pd.read_csv("train_" + cfg.DATAFILE)
test = pd.read_csv("test_" + cfg.DATAFILE)

# 2. Split features and target (label)
X_train = train.drop(columns=['quality', 'quality_rate'])
y_train = train['quality_rate']

X_test = test.drop(columns=['quality', 'quality_rate'])
y_test = test['quality_rate']

# 3. Baseline model (no PCA)
clf = LogisticRegression(max_iter=cfg.MAXITER, random_state=cfg.RANDOMSTATE, class_weight=cfg.CLASSWEIGHT)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc_base = accuracy_score(y_test, y_pred)
print("Baseline model (no PCA) accuracy: {:.4f}".format(acc_base))
print("Classification report:\n", classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print()

# 4. Apply PCA
pca = PCA(n_components=cfg.N_COMPONENTS, random_state=cfg.RANDOMSTATE)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

logreg_pca = LogisticRegression(max_iter=cfg.MAXITER, random_state=cfg.RANDOMSTATE, class_weight=cfg.CLASSWEIGHT)
logreg_pca.fit(X_train_pca, y_train)
y_pred_pca = logreg_pca.predict(X_test_pca)
acc_pca = accuracy_score(y_test, y_pred_pca)

explained = pca.explained_variance_ratio_
print("PCA (4 components) model accuracy: {:.4f}".format(acc_pca))
print("Classification report:\n", classification_report(y_test, y_pred_pca))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_pca))
print()

# 5. Simple feature selection: drop one feature
# choose chlorides since it has low correlation with the target and domain knowledge
drop_col = 'chlorides'
X_train_fs = X_train.drop(columns=[drop_col])
X_test_fs = X_test.drop(columns=[drop_col])

clf_fs = LogisticRegression(max_iter=cfg.MAXITER, random_state=cfg.RANDOMSTATE, class_weight=cfg.CLASSWEIGHT)
clf_fs.fit(X_train_fs, y_train)
y_pred_fs = clf_fs.predict(X_test_fs)
acc_sel = accuracy_score(y_test, y_pred_fs)
print("Feature selection (drop '{}') model accuracy: {:.4f}".format(drop_col, acc_sel))
print("Classification report:\n", classification_report(y_test, y_pred_fs))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_fs))
print()

# 6. Summarize results
results = pd.DataFrame({
    "Setup": [
        "Baseline (no PCA)",
        "PCA (4 components)",
        f"Feature selection (drop '{drop_col}')"
    ],
    "Test Accuracy": [acc_base, acc_pca, acc_sel]
}).sort_values("Test Accuracy", ascending=False)

print("\n=== PCA vs Baseline vs Feature Selection - Results ===")
print(results.to_string(index=False))

print("\nExplained variance ratio (PCA 4 components):")
for i, r in enumerate(explained, start=1):
    print(f"  PC{i}: {r:.3f}")
print(f"  Total (PC1+PC2+PC3+PC4): {explained.sum():.3f}")

# 7. Plot: Test set in PCA space (2D)
plt.figure()
plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1], c=y_test.to_numpy())
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Test Set (2D)")
plt.tight_layout()
plt.savefig("pca_test_scatter.png", dpi=150)
plt.close()

# Plot: Test set in PCA space (3D)
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_test_pca[:, 0], X_test_pca[:, 1], X_test_pca[:, 2], c=y_test.to_numpy())
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title("PCA Test Set (3D)")
plt.tight_layout()
plt.savefig("pca_test_scatter_3d.png", dpi=150)
plt.close()

# 8. Plot: Explained variance ratio
plt.figure()
components = np.arange(1, len(explained) + 1)
plt.bar(components, explained)
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Explained Variance by PC (top 4)")
plt.xticks(components)
plt.tight_layout()
plt.savefig("explained_variance.png", dpi=150)
plt.close()