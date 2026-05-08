import pandas as pd
import numpy as np

df = pd.read_csv('iris_like.csv')

X_raw = df.values

# 9
means = np.mean(X_raw, axis=0)
X = X_raw - means

print("Средние значения по столбцам:", means)
print("Первые 3 строки центрированной матрицы X:\n", X[:3])