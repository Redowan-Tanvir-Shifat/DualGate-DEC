import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.neighbors import kneighbors_graph

torch.manual_seed(42)
np.random.seed(42)

# Generate a 2D spatial grid (tissue slice) of 300 spots
coords = np.random.uniform(0, 100, size=(300, 2))
# KNN graph with k=15
knn = kneighbors_graph(coords, n_neighbors=15, mode='connectivity', include_self=True)
adj = torch.tensor(knn.toarray(), dtype=torch.float32)
adj_norm = adj / adj.sum(dim=1, keepdim=True)

# Generate features that have 5 clusters
N = 300
K = 5
D = 64
X = np.random.randn(N, D).astype(np.float32)
# Add cluster signal to random subsets of cells (uncorrelated with spatial coords)
labels_init = np.random.randint(0, K, N)
for k in range(K):
    X[labels_init == k] += np.random.randn(D) * 2

import sys
sys.path.append('.')
from scratch.test_spatial_potts import SpatialPottsDEC

for lambda_spatial in [0.0, 0.4, 1.0]:
    print(f"\n--- Testing lambda_spatial = {lambda_spatial} ---")
    dec = SpatialPottsDEC(num_clusters=K, latent_dim=D, lambda_spatial=lambda_spatial)
    centroids = [X[labels_init == k].mean(axis=0) for k in range(K)]
    dec.cluster_centers.data.copy_(torch.tensor(np.array(centroids)))

    z = torch.tensor(X, requires_grad=True)
    opt = torch.optim.Adam([z, dec.cluster_centers], lr=1e-3)

    for ep in range(150):
        opt.zero_grad()
        q, p, kl = dec(z, adj_norm)
        kl.backward()
        opt.step()
        
        preds = q.argmax(dim=1).detach().numpy()
        counts = np.bincount(preds, minlength=K)
        unique = len(np.unique(preds))
        
        try:
            sil = silhouette_score(z.detach().numpy(), preds)
        except Exception as e:
            sil = -1.0
            
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"Ep {ep+1:3d} | KL: {kl.item():.4f} | Unique: {unique} | Sil: {sil:.4f} | Counts: {counts}")
