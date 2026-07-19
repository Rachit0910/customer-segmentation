# Project 3: Customer Segmentation (Unsupervised Learning)

Discovers hidden customer groupings in unlabeled retail data using
distance-based clustering.

## What it does
- Generates a synthetic retail dataset (22 columns: spend, orders, engagement, etc.)
- Applies **PCA** to reduce dimensionality (3 components, ~75% variance retained)
- Uses **Elbow Method** + **Silhouette Score** to mathematically pick optimal K
- Fits **K-Means** with the optimal K
- Translates clusters into actionable **business personas** based on spend & recency

## Run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```

## Output
- `elbow_silhouette.png` — K selection charts
- `clusters_pca.png` — 2D cluster visualization (PC1 vs PC2)
- `cluster_personas.csv` — per-cluster stats + persona labels

## Key Skills
Dimensionality reduction (PCA), K-Means clustering, distance metrics,
business intelligence translation.
