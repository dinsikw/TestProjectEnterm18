import numpy as np
import pd

# 9
df = pd.read_csv('iris_like.csv')
X_raw = df.values
means = np.mean(X_raw, axis=0)
X = X_raw - means

# 10
n = X.shape[0]
cov_matrix = (X.T @ X) / (n - 1)

eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

print("Ковариационная матрица:\n", cov_matrix)
print("Собственные значения:\n", eigenvalues)
print("Собственные векторы:\n", eigenvectors)