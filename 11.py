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

print("Размерность новой матрицы:", pc.shape)
print("Первые 5 значений PC1:", pc1[:5])
print("Первые 5 значений PC2:", pc2[:5])