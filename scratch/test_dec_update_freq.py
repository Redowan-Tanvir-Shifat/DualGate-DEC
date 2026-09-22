import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.spatial.distance import pdist

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Testing principled DEC fixes on device: {device}")

# 1. Create simulated clustered data where we know ground truth
N = 600
K = 6
D = 64
np.random.seed(42)
torch.manual_seed(42)

# Generate 6 distinct clusters
centers = np.random.randn(K, D) * 3.0
X = []
Y = []
for k in range(K):
    pts = np.random.randn(100, D) * 0.8 + centers[k]
    X.append(pts)
    Y.extend([k] * 100)
X = np.vstack(X).astype(np.float32)
Y = np.array(Y)

import sys
sys.path.append('.')
from scratch.test_spatial_potts import SpatialPottsDEC

adj = torch.eye(N, dtype=torch.float32)
adj_norm = (adj / adj.sum(dim=1, keepdim=True)).float()

print(f"Initial True Silhouette: {silhouette_score(X, Y):.4f}")

# Compare DEC Fine-tuning:
# Experiment 1: Old way (lr=1e-3, P updated every step, no target freezing)
# Experiment 2: Fixed way (lr=1e-4, P updated every 5 epochs, target detached)
for exp_name, lr_val, update_freq in [("Old Setting (lr=1e-3, update every ep)", 1e-3, 1),
                                     ("Calibrated Setting (lr=1e-4, update every 5 ep)", 1e-4, 5)]:
    print(f"\n{'='*60}\n{exp_name}\n{'='*60}")
    dec = SpatialPottsDEC(num_clusters=K, latent_dim=D, lambda_spatial=0.2)
    # Seed with KMeans on noisy data
    noisy_X = X + np.random.randn(*X.shape) * 0.5
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(noisy_X)
    dec.cluster_centers.data.copy_(torch.tensor(km.cluster_centers_))
    
    z = torch.tensor(noisy_X, requires_grad=True)
    opt = torch.optim.Adam([z, dec.cluster_centers], lr=lr_val)
    
    init_preds = dec.compute_q(z).argmax(dim=1).detach().numpy()
    print(f"Initial Sil before DEC: {silhouette_score(noisy_X, init_preds):.4f} | ARI: {adjusted_rand_score(Y, init_preds):.4f}")
    
    p_fixed = None
    for ep in range(40):
        opt.zero_grad()
        q = dec.compute_q(z)
        
        if ep % update_freq == 0 or p_fixed is None:
            p_fixed = dec.compute_spatial_target_p(q.detach(), adj_norm)
            
        kl_loss = F.kl_div(q.log(), p_fixed, reduction='batchmean')
        kl_loss.backward()
        opt.step()
        
        preds = q.argmax(dim=1).detach().numpy()
        sil = silhouette_score(z.detach().numpy(), preds)
        ari = adjusted_rand_score(Y, preds)
        c_dist = pdist(dec.cluster_centers.detach().numpy()).mean()
        
        if (ep + 1) % 10 == 0:
            print(f"Ep {ep+1:2d} | KL: {kl_loss.item():.4f} | Sil: {sil:.4f} | ARI: {ari:.4f} | Center Dist: {c_dist:.4f}")
