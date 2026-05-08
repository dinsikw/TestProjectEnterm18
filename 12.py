import pandas as pd
import numpy as np

# 9
df = pd.read_csv('iris_like.csv')
X_raw = df.values
means = np.mean(X_raw, axis=0)
X = X_raw - means

# 10
n = X.shape[0]
cov_matrix = (X.T @ X) / (n - 1)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# 11
eigenvalues = eigenvalues[::-1]
eigenvectors = eigenvectors[:, ::-1]
V = eigenvectors[:, :2]
pc = X @ V
pc1 = pc[:, 0]
pc2 = pc[:, 1]

# 12
total_var = np.sum(eigenvalues)
variance_ratio = eigenvalues[:2] / total_var

var_series = pd.Series(variance_ratio, index=['PC1', 'PC2'])
var_series.to_csv('variance_ratio.csv')

print("Доля дисперсии сохранена в variance_ratio.csv:")
print(var_series)