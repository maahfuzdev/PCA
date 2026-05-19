import numpy as np
X = np.array([
    [2, 0],
    [0, 2],
    [3, 1],
    [1, 3]
])
# Step 1: Standardize the data
mean = np.mean(X, axis=0)
print("Mean:", mean)

# Center the data
X_centered = X - mean
# Step 2: Compute the covariance matrix
cov_matrix = np.cov(X_centered, rowvar=False)
print("Covariance Matrix:\n", cov_matrix)
# Step 3: Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
print("Eigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)
# Step 4: Sort eigenvalues and eigenvectors
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]
print("Sorted Eigenvalues:", eigenvalues)
print("Sorted Eigenvectors:\n", eigenvectors)
# Step 5: Select top k eigenvectors
k = 1  # Number of principal components
top_k_eigenvectors = eigenvectors[:, :k]
print("Top k Eigenvectors:\n", top_k_eigenvectors)
# Step 6: Project the data
X_pca = X_centered.dot(top_k_eigenvectors)
print("Projected Data:\n", X_pca)

