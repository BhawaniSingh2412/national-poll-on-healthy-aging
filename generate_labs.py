#!/usr/bin/env python3
"""Generate all 12 lab notebooks for National Poll on Healthy Aging dataset."""

import nbformat as nbf
import os

DATA_PATH = "national_poll_on_healthy_aging_dataset.csv"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {"display_name":"Python 3","language":"python","name":"python3"}
    for ctype, src in cells:
        if ctype == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src.strip()))
        else:
            nb.cells.append(nbf.v4.new_code_cell(src.strip()))
    return nb

def save(nb, name):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        nbf.write(nb, f)
    print(f"Created {name}")

# ============================================================
# LAB 1
# ============================================================
save(make_nb([
("md", "# Lab 1: Python, NumPy & Pandas for Basic Data Analysis\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import numpy as np
import pandas as pd

# Load dataset
df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
print("Shape:", df.shape)
df.head()"""),
("md", "## Basic NumPy Operations"),
("code", """arr = df['Age'].values
print("Mean Age:", np.mean(arr))
print("Std Age:", np.std(arr))
print("Min:", np.min(arr), "Max:", np.max(arr))
print("Unique values:", np.unique(arr))"""),
("code", """# Matrix operations
mat = df.iloc[:5, :5].values
print("Matrix:\\n", mat)
print("Transpose:\\n", mat.T)
print("Sum along rows:", np.sum(mat, axis=1))"""),
("md", "## Pandas Operations"),
("code", """print("Data Types:\\n", df.dtypes)
print("\\nInfo:")
df.info()"""),
("code", """print("Statistical Summary:\\n")
df.describe()"""),
("code", """# Filtering
high_doctors = df[df['Number of Doctors Visited'] == 3]
print(f"Patients visiting 3+ doctor categories: {len(high_doctors)}")
print(f"\\nGender distribution:\\n{df['Gender'].value_counts()}")
print(f"\\nRace distribution:\\n{df['Race'].value_counts()}")"""),
("code", """# GroupBy operations
print("Mean Physical Health by Gender:\\n")
print(df.groupby('Gender')['Phyiscal Health'].mean())
print("\\nMean Mental Health by Employment:\\n")
print(df.groupby('Employment')['Mental Health'].mean())"""),
("md", "## Conclusion\nWe explored the NPHA dataset using NumPy for numerical computations and Pandas for data manipulation, filtering, grouping, and descriptive statistics.")
]), "Lab1_Python_NumPy_Pandas.ipynb")

# ============================================================
# LAB 2
# ============================================================
save(make_nb([
("md", "# Lab 2: Data Cleaning, Preprocessing & Visualization\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
print("Shape:", df.shape)
df.head()"""),
("md", "## Data Cleaning"),
("code", """# Check for missing / sentinel values (-1 used as missing)
print("Values equal to -1 per column:")
print((df == -1).sum())
# Replace -1 with NaN
df.replace(-1, np.nan, inplace=True)
print("\\nNull values after replacement:")
print(df.isnull().sum())"""),
("code", """# Fill missing values with column median
df.fillna(df.median(numeric_only=True), inplace=True)
print("Null values after imputation:", df.isnull().sum().sum())"""),
("code", """# Check for duplicates
dups = df.duplicated().sum()
print(f"Duplicate rows: {dups}")
df.drop_duplicates(inplace=True)
print(f"Shape after removing duplicates: {df.shape}")"""),
("md", "## Data Visualization"),
("code", """fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes[0,0].hist(df['Phyiscal Health'], bins=10, color='steelblue', edgecolor='black')
axes[0,0].set_title('Physical Health Distribution')
axes[0,1].hist(df['Mental Health'], bins=10, color='salmon', edgecolor='black')
axes[0,1].set_title('Mental Health Distribution')
df['Gender'].value_counts().plot.bar(ax=axes[1,0], color=['#4C72B0','#DD8452'])
axes[1,0].set_title('Gender Distribution')
df['Number of Doctors Visited'].value_counts().sort_index().plot.bar(ax=axes[1,1], color='teal')
axes[1,1].set_title('Number of Doctors Visited')
plt.tight_layout(); plt.show()"""),
("code", """plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout(); plt.show()"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(x='Gender', y='Phyiscal Health', data=df, ax=axes[0], palette='Set2')
axes[0].set_title('Physical Health by Gender')
sns.countplot(x='Trouble Sleeping', hue='Gender', data=df, ax=axes[1], palette='Set2')
axes[1].set_title('Trouble Sleeping by Gender')
plt.tight_layout(); plt.show()"""),
("md", "## Feature Scaling (Min-Max Normalization)"),
("code", """from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
df_scaled.describe()"""),
("md", "## Conclusion\nWe cleaned the dataset by handling missing sentinel values (-1), removed duplicates, visualized distributions and correlations, and applied feature scaling.")
]), "Lab2_Data_Cleaning_Visualization.ipynb")

# ============================================================
# LAB 3
# ============================================================
save(make_nb([
("md", "# Lab 3: Descriptive Statistical Techniques\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)
df.head()"""),
("md", "## Measures of Central Tendency"),
("code", """for col in ['Phyiscal Health', 'Mental Health', 'Dental Health']:
    print(f"--- {col} ---")
    print(f"  Mean  : {df[col].mean():.3f}")
    print(f"  Median: {df[col].median():.3f}")
    print(f"  Mode  : {df[col].mode()[0]}")
    print()"""),
("md", "## Measures of Dispersion"),
("code", """for col in ['Phyiscal Health', 'Mental Health', 'Dental Health']:
    print(f"--- {col} ---")
    print(f"  Variance: {df[col].var():.3f}")
    print(f"  Std Dev : {df[col].std():.3f}")
    print(f"  Range   : {df[col].max() - df[col].min()}")
    print(f"  IQR     : {df[col].quantile(0.75) - df[col].quantile(0.25)}")
    print()"""),
("md", "## Skewness & Kurtosis"),
("code", """print("Skewness:\\n", df.skew(numeric_only=True))
print("\\nKurtosis:\\n", df.kurtosis(numeric_only=True))"""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(['Phyiscal Health', 'Mental Health', 'Dental Health']):
    sns.histplot(df[col], kde=True, ax=axes[i], color=['steelblue','salmon','green'][i])
    axes[i].set_title(f'{col} Distribution')
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', label='Mean')
    axes[i].axvline(df[col].median(), color='black', linestyle='-', label='Median')
    axes[i].legend()
plt.tight_layout(); plt.show()"""),
("md", "## Five-Number Summary & Box Plots"),
("code", """health_cols = ['Phyiscal Health', 'Mental Health', 'Dental Health']
print(df[health_cols].describe())
plt.figure(figsize=(8, 5))
df[health_cols].boxplot()
plt.title('Five-Number Summary Box Plot')
plt.show()"""),
("md", "## Cross Tabulation"),
("code", """ct = pd.crosstab(df['Gender'], df['Number of Doctors Visited'], margins=True)
print(ct)"""),
("md", "## Conclusion\nApplied descriptive statistics including central tendency, dispersion, skewness, kurtosis, five-number summary, and cross-tabulation to summarize the NPHA dataset.")
]), "Lab3_Descriptive_Statistics.ipynb")

# ============================================================
# LAB 4
# ============================================================
save(make_nb([
("md", "# Lab 4: Linear & Logistic Regression\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)
print(df.shape); df.head()"""),
("md", "## Part A: Linear Regression\nPredict **Physical Health** score from other features."),
("code", """X = df.drop(columns=['Phyiscal Health'])
y = df['Phyiscal Health']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print(f"R² Score  : {r2_score(y_test, y_pred):.4f}")
print(f"RMSE      : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"MAE       : {np.mean(np.abs(y_test - y_pred)):.4f}")"""),
("code", """plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.5, color='steelblue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('Actual'); plt.ylabel('Predicted')
plt.title('Linear Regression: Actual vs Predicted')
plt.show()

coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': lr.coef_}).sort_values('Coefficient', key=abs, ascending=False)
print("\\nFeature Coefficients:\\n", coef_df)"""),
("md", "## Part B: Logistic Regression\nClassify **Gender** (binary classification)."),
("code", """X = df.drop(columns=['Gender'])
y = df['Gender']
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_s, y_train)
y_pred = log_reg.predict(X_test_s)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred))"""),
("code", """cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot(cmap='Blues')
plt.title('Logistic Regression - Confusion Matrix')
plt.show()"""),
("md", "## Conclusion\nLinear regression was used for predicting Physical Health and Logistic regression for Gender classification, both evaluated with appropriate metrics.")
]), "Lab4_Linear_Logistic_Regression.ipynb")

# ============================================================
# LAB 5
# ============================================================
save(make_nb([
("md", "# Lab 5: Naïve Bayes & Decision Tree Classification\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

X = df.drop(columns=['Number of Doctors Visited'])
y = df['Number of Doctors Visited']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")"""),
("md", "## Naïve Bayes Classifier"),
("code", """nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_nb))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_nb)).plot(cmap='Greens')
plt.title('Naïve Bayes - Confusion Matrix'); plt.show()"""),
("md", "## Decision Tree Classifier"),
("code", """dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_dt))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_dt)).plot(cmap='Oranges')
plt.title('Decision Tree - Confusion Matrix'); plt.show()"""),
("code", """plt.figure(figsize=(20, 8))
plot_tree(dt, feature_names=X.columns.tolist(), filled=True, rounded=True, fontsize=7, max_depth=3)
plt.title('Decision Tree Visualization (depth=3)'); plt.tight_layout(); plt.show()"""),
("code", """feat_imp = pd.Series(dt.feature_importances_, index=X.columns).sort_values(ascending=True)
feat_imp.plot.barh(figsize=(8,5), color='coral')
plt.title('Decision Tree - Feature Importance'); plt.xlabel('Importance'); plt.show()"""),
("md", "## Comparison"),
("code", """print(f"Naïve Bayes Accuracy : {accuracy_score(y_test, y_pred_nb):.4f}")
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")"""),
("md", "## Conclusion\nBoth Naïve Bayes and Decision Tree classifiers were built to predict the number of doctor visits, with evaluation through accuracy, classification reports, and confusion matrices.")
]), "Lab5_NaiveBayes_DecisionTree.ipynb")

# ============================================================
# LAB 6
# ============================================================
save(make_nb([
("md", "# Lab 6: KNN & SVM Classification\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

X = df.drop(columns=['Number of Doctors Visited'])
y = df['Number of Doctors Visited']
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)"""),
("md", "## K-Nearest Neighbors (KNN)"),
("code", """# Find optimal K
k_range = range(1, 21)
scores = [KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train).score(X_test_s, y_test) for k in k_range]
best_k = k_range[np.argmax(scores)]
plt.figure(figsize=(8, 4))
plt.plot(k_range, scores, 'bo-'); plt.xlabel('K'); plt.ylabel('Accuracy')
plt.title(f'KNN Accuracy vs K (best K={best_k})'); plt.grid(True); plt.show()"""),
("code", """knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_s, y_train)
y_pred_knn = knn.predict(X_test_s)
print(f"KNN Accuracy (K={best_k}): {accuracy_score(y_test, y_pred_knn):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_knn))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_knn)).plot(cmap='Blues')
plt.title('KNN - Confusion Matrix'); plt.show()"""),
("md", "## Support Vector Machine (SVM)"),
("code", """svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_model.fit(X_train_s, y_train)
y_pred_svm = svm_model.predict(X_test_s)
print(f"SVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_svm))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_svm)).plot(cmap='Purples')
plt.title('SVM - Confusion Matrix'); plt.show()"""),
("code", """# Compare different SVM kernels
for kernel in ['linear', 'poly', 'rbf', 'sigmoid']:
    s = SVC(kernel=kernel, random_state=42).fit(X_train_s, y_train)
    print(f"SVM ({kernel:>7s}): {s.score(X_test_s, y_test):.4f}")"""),
("md", "## Comparison"),
("code", """print(f"KNN Accuracy: {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"SVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")"""),
("md", "## Conclusion\nKNN and SVM classifiers were implemented, with optimal K selection for KNN and kernel comparison for SVM.")
]), "Lab6_KNN_SVM.ipynb")

# ============================================================
# LAB 7
# ============================================================
save(make_nb([
("md", "# Lab 7: Bagging, Boosting & Stacking\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

X = df.drop(columns=['Number of Doctors Visited'])
y = df['Number of Doctors Visited']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)"""),
("md", "## Bagging (Random Forest)"),
("code", """bag = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)
bag.fit(X_train, y_train)
y_pred_bag = bag.predict(X_test)
print(f"Bagging Accuracy: {accuracy_score(y_test, y_pred_bag):.4f}")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("\\nRandom Forest Classification Report:\\n", classification_report(y_test, y_pred_rf))"""),
("md", "## Boosting"),
("code", """ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
y_pred_ada = ada.predict(X_test)
print(f"AdaBoost Accuracy: {accuracy_score(y_test, y_pred_ada):.4f}")

gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
print(f"Gradient Boosting Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
print("\\nGradient Boosting Classification Report:\\n", classification_report(y_test, y_pred_gb))"""),
("md", "## Stacking"),
("code", """estimators = [
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=50, random_state=42))
]
stack = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000), cv=5)
stack.fit(X_train_s, y_train)
y_pred_stack = stack.predict(X_test_s)
print(f"Stacking Accuracy: {accuracy_score(y_test, y_pred_stack):.4f}")
print("\\nStacking Classification Report:\\n", classification_report(y_test, y_pred_stack))"""),
("md", "## Model Comparison"),
("code", """results = {'Bagging': accuracy_score(y_test, y_pred_bag),
           'Random Forest': accuracy_score(y_test, y_pred_rf),
           'AdaBoost': accuracy_score(y_test, y_pred_ada),
           'Gradient Boost': accuracy_score(y_test, y_pred_gb),
           'Stacking': accuracy_score(y_test, y_pred_stack)}
pd.Series(results).plot.bar(figsize=(8,4), color=['#4C72B0','#55A868','#C44E52','#8172B2','#CCB974'], edgecolor='black')
plt.title('Ensemble Methods Comparison'); plt.ylabel('Accuracy'); plt.xticks(rotation=45); plt.tight_layout(); plt.show()
for k,v in results.items(): print(f"{k:>16s}: {v:.4f}")"""),
("md", "## Conclusion\nBagging, Boosting (AdaBoost, Gradient Boosting), and Stacking ensemble methods were implemented and compared.")
]), "Lab7_Bagging_Boosting_Stacking.ipynb")

# ============================================================
# LAB 8
# ============================================================
save(make_nb([
("md", "# Lab 8: K-Means & Hierarchical Clustering\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
print("Scaled data shape:", X_scaled.shape)"""),
("md", "## K-Means Clustering"),
("code", """# Elbow Method
inertias = []
sil_scores = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(K_range, inertias, 'bo-'); axes[0].set_xlabel('K'); axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method'); axes[0].grid(True)
axes[1].plot(K_range, sil_scores, 'rs-'); axes[1].set_xlabel('K'); axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score vs K'); axes[1].grid(True)
plt.tight_layout(); plt.show()
best_k = K_range[np.argmax(sil_scores)]
print(f"Best K (by silhouette): {best_k}")"""),
("code", """km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['KMeans_Cluster'] = km.fit_predict(X_scaled)
print(f"Silhouette Score: {silhouette_score(X_scaled, df['KMeans_Cluster']):.4f}")
print("\\nCluster sizes:\\n", df['KMeans_Cluster'].value_counts().sort_index())

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['KMeans_Cluster'], cmap='viridis', alpha=0.6, s=20)
plt.title(f'K-Means Clusters (K={best_k}) - PCA Projection')
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.colorbar(label='Cluster'); plt.show()"""),
("md", "## Hierarchical Clustering"),
("code", """# Dendrogram (sample for readability)
sample = X_scaled[:100]
Z = linkage(sample, method='ward')
plt.figure(figsize=(14, 6))
dendrogram(Z, truncate_mode='lastp', p=30)
plt.title('Hierarchical Clustering Dendrogram (Ward)')
plt.xlabel('Sample Index'); plt.ylabel('Distance'); plt.show()"""),
("code", """hc = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
df['HC_Cluster'] = hc.fit_predict(X_scaled)
print(f"Silhouette Score: {silhouette_score(X_scaled, df['HC_Cluster']):.4f}")
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['HC_Cluster'], cmap='plasma', alpha=0.6, s=20)
plt.title('Hierarchical Clusters - PCA Projection')
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.colorbar(label='Cluster'); plt.show()"""),
("md", "## Conclusion\nK-Means and Hierarchical clustering were applied with optimal cluster selection via elbow method and silhouette scores.")
]), "Lab8_KMeans_Hierarchical_Clustering.ipynb")

# ============================================================
# LAB 9
# ============================================================
save(make_nb([
("md", "# Lab 9: Artificial Neural Network (ANN)\n**Dataset:** National Poll on Healthy Aging (NPHA)"),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

X = df.drop(columns=['Number of Doctors Visited']).values
y = df['Number of Doctors Visited'].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")"""),
("md", "## Building ANN from Scratch (NumPy)"),
("code", """# One-hot encode targets
lb = LabelBinarizer()
y_train_oh = lb.fit_transform(y_train)
y_test_oh = lb.transform(y_test)
n_classes = y_train_oh.shape[1]
n_features = X_train.shape[1]

# Network architecture
np.random.seed(42)
W1 = np.random.randn(n_features, 64) * 0.1
b1 = np.zeros((1, 64))
W2 = np.random.randn(64, 32) * 0.1
b2 = np.zeros((1, 32))
W3 = np.random.randn(32, n_classes) * 0.1
b3 = np.zeros((1, n_classes))

def relu(x): return np.maximum(0, x)
def relu_deriv(x): return (x > 0).astype(float)
def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

lr = 0.01; epochs = 200; losses = []
for epoch in range(epochs):
    # Forward
    z1 = X_train @ W1 + b1; a1 = relu(z1)
    z2 = a1 @ W2 + b2; a2 = relu(z2)
    z3 = a2 @ W3 + b3; a3 = softmax(z3)
    loss = -np.mean(y_train_oh * np.log(a3 + 1e-8))
    losses.append(loss)
    # Backward
    dz3 = a3 - y_train_oh
    dW3 = a2.T @ dz3 / len(X_train)
    db3 = dz3.mean(axis=0, keepdims=True)
    dz2 = (dz3 @ W3.T) * relu_deriv(z2)
    dW2 = a1.T @ dz2 / len(X_train)
    db2 = dz2.mean(axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * relu_deriv(z1)
    dW1 = X_train.T @ dz1 / len(X_train)
    db1 = dz1.mean(axis=0, keepdims=True)
    W3 -= lr*dW3; b3 -= lr*db3
    W2 -= lr*dW2; b2 -= lr*db2
    W1 -= lr*dW1; b1 -= lr*db1

plt.plot(losses); plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('ANN Training Loss'); plt.grid(True); plt.show()"""),
("code", """# Predict
z1 = X_test @ W1 + b1; a1 = relu(z1)
z2 = a1 @ W2 + b2; a2 = relu(z2)
z3 = a2 @ W3 + b3; a3 = softmax(z3)
y_pred = lb.classes_[np.argmax(a3, axis=1)]

print(f"ANN Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(cmap='Blues')
plt.title('ANN - Confusion Matrix'); plt.show()"""),
("md", "## Using sklearn MLPClassifier"),
("code", """from sklearn.neural_network import MLPClassifier
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)
print(f"MLP Accuracy: {accuracy_score(y_test, y_pred_mlp):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_mlp))
plt.plot(mlp.loss_curve_); plt.xlabel('Iteration'); plt.ylabel('Loss')
plt.title('MLPClassifier Training Loss'); plt.grid(True); plt.show()"""),
("md", "## Conclusion\nAn ANN was implemented from scratch using NumPy and also using sklearn's MLPClassifier, demonstrating forward/backward propagation and performance evaluation.")
]), "Lab9_ANN.ipynb")

# ============================================================
# LAB 10
# ============================================================
save(make_nb([
("md", "# Lab 10: Convolutional Neural Network (CNN)\n**Dataset:** National Poll on Healthy Aging (NPHA)\n\n> Since our dataset is tabular (not image data), we demonstrate a 1D-CNN approach treating each row's features as a 1D signal."),
("code", """import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True); df.fillna(df.median(numeric_only=True), inplace=True)

X = df.drop(columns=['Number of Doctors Visited']).values
y = df['Number of Doctors Visited'].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lb = LabelBinarizer()
y_train_oh = lb.fit_transform(y_train)
y_test_oh = lb.transform(y_test)
n_classes = y_train_oh.shape[1]
n_features = X_train.shape[1]
print(f"Features: {n_features}, Classes: {n_classes}")"""),
("md", "## 1D CNN Implementation (NumPy)"),
("code", """np.random.seed(42)
# Conv layer: 3 filters of size 3
n_filters = 8; filter_size = 3
filters = np.random.randn(n_filters, filter_size) * 0.1
conv_bias = np.zeros(n_filters)

def conv1d(x, filters, bias):
    n_f, f_size = filters.shape
    out_size = len(x) - f_size + 1
    out = np.zeros((n_f, out_size))
    for i in range(n_f):
        for j in range(out_size):
            out[i, j] = np.sum(x[j:j+f_size] * filters[i]) + bias[i]
    return out

def relu(x): return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

# Dense layer after flattening conv output
conv_out_size = n_filters * (n_features - filter_size + 1)
W_fc = np.random.randn(conv_out_size, n_classes) * 0.1
b_fc = np.zeros(n_classes)

lr = 0.001; epochs = 100; losses = []
for epoch in range(epochs):
    total_loss = 0
    for i in range(len(X_train)):
        # Forward
        conv_out = relu(conv1d(X_train[i], filters, conv_bias))
        flat = conv_out.flatten()
        logits = flat @ W_fc + b_fc
        probs = softmax(logits)
        loss = -np.sum(y_train_oh[i] * np.log(probs + 1e-8))
        total_loss += loss
        # Backward (simplified gradient descent)
        dlogits = probs - y_train_oh[i]
        dW_fc = np.outer(flat, dlogits)
        db_fc = dlogits
        W_fc -= lr * dW_fc
        b_fc -= lr * db_fc
    losses.append(total_loss / len(X_train))
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {losses[-1]:.4f}")

plt.plot(losses); plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('1D CNN Training Loss'); plt.grid(True); plt.show()"""),
("code", """# Predict
y_pred_list = []
for i in range(len(X_test)):
    conv_out = relu(conv1d(X_test[i], filters, conv_bias))
    flat = conv_out.flatten()
    logits = flat @ W_fc + b_fc
    probs = softmax(logits)
    y_pred_list.append(lb.classes_[np.argmax(probs)])

y_pred_cnn = np.array(y_pred_list)
print(f"1D CNN Accuracy: {accuracy_score(y_test, y_pred_cnn):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_cnn))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_cnn)).plot(cmap='Reds')
plt.title('1D CNN - Confusion Matrix'); plt.show()"""),
("md", "## Using sklearn MLPClassifier as Deep Network baseline"),
("code", """from sklearn.neural_network import MLPClassifier
mlp = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42)
mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)
print(f"Deep MLP Accuracy: {accuracy_score(y_test, y_pred_mlp):.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred_mlp))"""),
("md", "## Conclusion\nA 1D Convolutional Neural Network was implemented from scratch for tabular classification, demonstrating convolution, activation, and dense layer operations.")
]), "Lab10_CNN.ipynb")

# ============================================================
# LAB 11
# ============================================================
save(make_nb([
("md", "# Lab 11: Natural Language Processing (NLP)\n**Applying text preprocessing techniques to health-related text from NPHA context**"),
("code", """import numpy as np
import pandas as pd
import re
import nltk
from collections import Counter
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer"""),
("md", "## Sample Health-related Text Corpus"),
("code", """corpus = [
    \"The National Poll on Healthy Aging surveys adults aged 50 to 80 about their health and healthcare experiences.\",
    \"Sleep problems are common among older adults. Stress, pain, and medications can keep patients from sleeping well.\",
    \"Regular doctor visits help monitor physical and mental health conditions in aging populations.\",
    \"Dental health is often overlooked but plays a critical role in overall wellbeing of senior citizens.\",
    \"Employment status affects access to healthcare services and prescription medications for older adults.\",
    \"Mental health awareness has improved but many elderly patients still do not seek professional help.\",
    \"Preventive care and healthy lifestyle choices can significantly reduce the number of doctor visits needed.\",
    \"The survey collects data on race, gender, and various health indicators to study aging patterns.\",
    \"Prescription sleep medication use varies significantly across different demographic groups.\",
    \"Physical activity and proper nutrition are key factors in maintaining good health during aging.\"
]
for i, text in enumerate(corpus):
    print(f"Doc {i+1}: {text[:80]}...")"""),
("md", "## Text Preprocessing Pipeline"),
("code", """# Tokenization
tokens_list = [word_tokenize(doc.lower()) for doc in corpus]
print("Tokens (Doc 1):", tokens_list[0][:15])

# Sentence tokenization
sentences = sent_tokenize(corpus[1])
print("\\nSentences (Doc 2):", sentences)"""),
("code", """# Stop word removal
stop_words = set(stopwords.words('english'))
filtered = [[w for w in tokens if w.isalpha() and w not in stop_words] for tokens in tokens_list]
print("Filtered (Doc 1):", filtered[0])"""),
("code", """# Stemming
stemmer = PorterStemmer()
stemmed = [[stemmer.stem(w) for w in doc] for doc in filtered]
print("Stemmed (Doc 1):", stemmed[0])

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized = [[lemmatizer.lemmatize(w) for w in doc] for doc in filtered]
print("\\nLemmatized (Doc 1):", lemmatized[0])"""),
("md", "## Bag of Words & TF-IDF"),
("code", """from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Bag of Words
bow = CountVectorizer(stop_words='english')
bow_matrix = bow.fit_transform(corpus)
print(f"BoW Shape: {bow_matrix.shape}")
bow_df = pd.DataFrame(bow_matrix.toarray(), columns=bow.get_feature_names_out())
print(bow_df.iloc[:3, :10])"""),
("code", """# TF-IDF
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(corpus)
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out())
print(f"TF-IDF Shape: {tfidf_matrix.shape}")
print(tfidf_df.iloc[:3, :10])"""),
("md", "## Word Frequency Analysis"),
("code", """all_words = [w for doc in filtered for w in doc]
freq = Counter(all_words).most_common(20)
words, counts = zip(*freq)
plt.figure(figsize=(10, 5))
plt.barh(words, counts, color='teal')
plt.xlabel('Frequency'); plt.title('Top 20 Most Frequent Words')
plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()"""),
("md", "## Sentiment Polarity (simple rule-based)"),
("code", """positive = {'good','healthy','help','improved','proper','care','regular','key','significantly'}
negative = {'problems','pain','overlooked','not'}
for i, doc in enumerate(filtered):
    pos = sum(1 for w in doc if w in positive)
    neg = sum(1 for w in doc if w in negative)
    sentiment = 'Positive' if pos > neg else ('Negative' if neg > pos else 'Neutral')
    print(f"Doc {i+1}: Pos={pos}, Neg={neg} -> {sentiment}")"""),
("md", "## Conclusion\nDemonstrated NLP preprocessing: tokenization, stopword removal, stemming, lemmatization, BoW, TF-IDF, and basic sentiment analysis.")
]), "Lab11_NLP.ipynb")

# ============================================================
# LAB 12
# ============================================================
save(make_nb([
("md", "# Lab 12: Generative AI & Prompt Engineering\n**Understanding fundamentals and experimenting with prompt-based techniques**"),
("md", """## 1. What is Generative AI?

Generative AI refers to AI systems that can create new content — text, images, code, music — by learning patterns from training data. Key architectures include:

| Model Type | Examples | Output |
|-----------|---------|--------|
| Large Language Models (LLMs) | GPT-4, Gemini, LLaMA | Text |
| Diffusion Models | DALL-E, Stable Diffusion | Images |
| GANs | StyleGAN | Images |
| VAEs | Various | Data synthesis |

### Key Concepts
- **Pre-training**: Learning from large unlabeled datasets
- **Fine-tuning**: Adapting to specific tasks with labeled data
- **Prompt Engineering**: Crafting inputs to guide model outputs
- **Token**: Basic unit of text processing for LLMs"""),
("md", """## 2. Prompt Engineering Techniques

### 2.1 Zero-Shot Prompting
Ask the model to perform a task without examples.

### 2.2 Few-Shot Prompting
Provide examples before the actual query.

### 2.3 Chain-of-Thought (CoT)
Ask the model to reason step by step.

### 2.4 Role-Based Prompting
Assign a persona to the model."""),
("code", """# Simulating prompt engineering techniques with template functions

def zero_shot_prompt(task, query):
    return f\"\"\"Task: {task}
Input: {query}
Output:\"\"\"

def few_shot_prompt(task, examples, query):
    prompt = f"Task: {task}\\n"
    for inp, out in examples:
        prompt += f"Input: {inp}\\nOutput: {out}\\n\\n"
    prompt += f"Input: {query}\\nOutput:"
    return prompt

def chain_of_thought_prompt(question):
    return f\"\"\"Question: {question}
Let's think step by step:
Step 1:\"\"\"

def role_prompt(role, task):
    return f\"\"\"You are a {role}.
{task}\"\"\"

# Examples
print("=== Zero-Shot ===")
print(zero_shot_prompt("Classify sentiment", "The patient reported improved sleep quality"))
print()
print("=== Few-Shot ===")
print(few_shot_prompt("Classify health status",
    [("Physical health: 5, Mental health: 4", "Good"),
     ("Physical health: 1, Mental health: 1", "Poor")],
    "Physical health: 3, Mental health: 3"))
print()
print("=== Chain-of-Thought ===")
print(chain_of_thought_prompt("If a patient visits 3 doctors and has poor sleep, what might be the cause?"))
print()
print("=== Role-Based ===")
print(role_prompt("geriatric health analyst", "Analyze the relationship between sleep quality and doctor visits in adults aged 50-80."))"""),
("md", """## 3. Applying Prompt Patterns to NPHA Dataset Analysis"""),
("code", """import pandas as pd
import numpy as np

df = pd.read_csv('national_poll_on_healthy_aging_dataset.csv')
df.replace(-1, np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)

# Generate data-driven prompts
def generate_analysis_prompt(df, column):
    stats = df[column].describe()
    return f\"\"\"You are a health data analyst. Analyze the following statistics for '{column}':
- Count: {stats['count']:.0f}
- Mean: {stats['mean']:.2f}
- Std: {stats['std']:.2f}
- Min: {stats['min']:.0f}, Max: {stats['max']:.0f}
- Median: {stats['50%']:.0f}

Provide insights about the distribution and health implications.\"\"\"

for col in ['Phyiscal Health', 'Mental Health', 'Dental Health']:
    print(generate_analysis_prompt(df, col))
    print("=" * 60)"""),
("code", """# Automated report generation prompt template
def create_report_prompt(df):
    n = len(df)
    avg_doctors = df['Number of Doctors Visited'].mean()
    sleep_trouble_pct = (df['Trouble Sleeping'] < 3).mean() * 100
    return f\"\"\"Generate a health report summary based on the following survey results:

Survey: National Poll on Healthy Aging
Sample Size: {n} respondents (ages 50-80)

Key Findings:
- Average doctor visit category: {avg_doctors:.2f}
- Respondents with sleep trouble: {sleep_trouble_pct:.1f}%
- Average physical health score: {df['Phyiscal Health'].mean():.2f} / 5
- Average mental health score: {df['Mental Health'].mean():.2f} / 5
- Average dental health score: {df['Dental Health'].mean():.2f} / 6

Demographics:
- Gender split: {(df['Gender']==1).mean()*100:.1f}% Group 1, {(df['Gender']==2).mean()*100:.1f}% Group 2
- Employment categories: {df['Employment'].nunique()} groups

Please provide:
1. Executive summary
2. Key health concerns
3. Recommendations for public health policy\"\"\"

print(create_report_prompt(df))"""),
("md", """## 4. Ethical Considerations in Generative AI

| Concern | Description |
|---------|-------------|
| **Bias** | Models may reflect biases present in training data |
| **Hallucination** | Models may generate plausible but incorrect information |
| **Privacy** | Health data requires strict confidentiality |
| **Transparency** | AI decisions in healthcare must be explainable |
| **Accountability** | Clear responsibility for AI-generated health insights |"""),
("md", """## 5. Prompt Engineering Best Practices

1. **Be Specific**: Clearly define the task and expected output format
2. **Provide Context**: Include relevant background information
3. **Use Constraints**: Specify length, format, and tone
4. **Iterate**: Refine prompts based on outputs
5. **Validate**: Always verify AI-generated content with domain expertise
6. **Chain Prompts**: Break complex tasks into sequential prompts"""),
("md", "## Conclusion\nExplored Generative AI fundamentals including prompt engineering techniques (zero-shot, few-shot, chain-of-thought, role-based) and applied them to health data analysis context.")
]), "Lab12_Generative_AI.ipynb")

print("\n✅ All 12 lab notebooks generated successfully!")
