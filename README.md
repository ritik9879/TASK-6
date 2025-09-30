# KNN Classification — Iris Dataset

This repository implements K-Nearest Neighbors (KNN) classification on the Iris dataset.

## Contents
- `knn_classification.py` — script to run KNN and save metrics.
- `metrics.json` — accuracy results for different K, best K, confusion matrix.
- `REPORT.txt` — summary report.
- `images/` — accuracy_vs_k.png, confusion_matrix.png, decision_boundaries.png.

## Steps
1. Normalize features using StandardScaler.
2. Train KNN with different K values.
3. Evaluate using accuracy and confusion matrix.
4. Visualize decision boundaries (2D).

## Interview Prep
- **How does KNN work?** Classifies a point based on majority class of its K nearest neighbors.
- **Choosing K?** Small K = sensitive to noise; larger K = smoother decision boundaries. Use validation or CV to pick.
- **Why normalize?** Distance-based method → scaling matters.
- **Time complexity?** O(N) per query (linear in dataset size).
- **Pros:** Simple, interpretable, works for multi-class.  
- **Cons:** Slow for large datasets, sensitive to irrelevant features/noise.
- **Distance metrics:** Euclidean (default), Manhattan, Minkowski, etc. affect neighborhood definition.
