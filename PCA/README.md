# 🌸 Iris PCA Visualization

A simple yet powerful demonstration of **Principal Component Analysis (PCA)** applied to the classic Iris dataset using Python's `scikit-learn` and `matplotlib`.

---

## 📌 Overview

This project reduces the 4-dimensional Iris flower dataset down to 2 principal components and visualizes the result as a 2D scatter plot — making it easy to see how well the three flower species separate from each other in a lower-dimensional space.

---

## 📂 Dataset

The **Iris dataset** contains 150 samples from three species of Iris flowers:

| Label | Species |
|-------|---------|
| 0 | *Iris setosa* |
| 1 | *Iris versicolor* |
| 2 | *Iris virginica* |

Each sample has **4 features**:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

---

## ⚙️ How It Works

### Step 1 — Load the Data
```python
from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data   # Shape: (150, 4)
y = iris.target # Labels: 0, 1, 2
```

### Step 2 — Standardize Features
Features are scaled to zero mean and unit variance so PCA isn't biased by scale differences.
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Step 3 — Apply PCA
Reduces 4 features → 2 principal components.
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

### Step 4 — Visualize
```python
import matplotlib.pyplot as plt
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.show()
```

---

## 📊 Output

The scatter plot color-codes the three species, showing how well PCA separates them in 2D space. The `explained_variance_ratio_` printed to the console tells you how much of the original variance each component captures.

**Typical output:**
```
[0.7296 0.2285]
```
> PC1 + PC2 together explain ~**95.8%** of the total variance.

---

## 🛠️ Requirements

Install dependencies with:

```bash
pip install numpy pandas matplotlib scikit-learn
```

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data handling |
| `matplotlib` | Plotting |
| `scikit-learn` | PCA, scaling, dataset |

---

## ▶️ Run

```bash
python pca_iris.py
```

---

## 📖 What is PCA?

**Principal Component Analysis (PCA)** is a dimensionality reduction technique that transforms data into a new coordinate system where:
- **PC1** captures the most variance
- **PC2** captures the second most variance
- And so on...

It's widely used for visualization, noise reduction, and preprocessing before machine learning.

---

## 📄 License

This project is open-source and free to use for educational purposes.
