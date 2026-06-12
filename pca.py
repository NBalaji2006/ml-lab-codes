import pandas as pd
from sklearn.decomposition import PCA
df = pd.read_csv('pca.csv')
X = df.values
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X)
print("Principal Components:\n")
for row in principal_components:
    print(row)
print("\nExplained Variance Ratio:\n")
print(pca.explained_variance_ratio_)