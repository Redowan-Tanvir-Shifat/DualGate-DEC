import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

# Simulate the exact ASTRA_v1_DEC architecture
import sys
sys.path.append('.')
from scratch.test_full_astra_dec_pipeline import ASTRA_v1_DEC, Data

torch.manual_seed(42)
np.random.seed(42)

N = 500
InRNA = 300
InAux = 30
K = 8

# Create mock data with 8 spatial domains
x_rna = torch.randn(N, InRNA)
x_aux = torch.randn(N, InAux)
sim_edge_index = torch.randint(0, N, (2, 1000))
sim_edge_weight = torch.rand(1000)
dist_edge_index = torch.randint(0, N, (2, 1000))
dist_edge_weight = torch.rand(1000)
common_edge_index = torch.randint(0, N, (2, 500))
common_edge_weight = torch.ones(500)

data = Data()
data.x_RNA = x_rna
data.x_ADT = x_aux
data.sim_edge_index = sim_edge_index
data.sim_edge_weight = sim_edge_weight
data.dist_edge_index = dist_edge_index
data.dist_edge_weight = dist_edge_weight
data.common_edge_index = common_edge_index
data.common_edge_weight = common_edge_weight

spatial_dense = torch.sparse_coo_tensor(dist_edge_index, dist_edge_weight, size=(N, N)).to_dense() + torch.eye(N)
spatial_adj_norm = spatial_dense / (spatial_dense.sum(dim=1, keepdim=True) + 1e-12)

model = ASTRA_v1_DEC(in_channels=InRNA, hidden_channels=512, out_channels=64, q_dim=InAux, num_clusters=K, lambda_dec=0.5, lambda_spatial=0.4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Stage 1: 10 epochs
best_emb = None
best_sil = -1.0
for ep in range(10):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro = model(data, compute_dec=False)
    loss, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
    loss.backward()
    optimizer.step()
    emb = fused_pro.detach().numpy()
    km = KMeans(n_clusters=K, n_init=5, random_state=42).fit(emb)
    sil = silhouette_score(emb, km.labels_)
    if sil > best_sil:
        best_sil = sil
        best_emb = emb.copy()

print(f"Stage 1 Best Sil: {best_sil:.4f}")

# Bridge
km_init = KMeans(n_clusters=K, n_init=20, random_state=42).fit(best_emb)
model.init_cluster_centers(km_init.cluster_centers_)

print("Initial cluster center pairwise distances at bridge:")
c = model.dec.cluster_centers.detach().numpy()
from scipy.spatial.distance import pdist
print(f"Mean distance between centers: {pdist(c).mean():.4f}, Min distance: {pdist(c).min():.4f}")

# Stage 2: 50 epochs
print("\n--- Running Stage 2 ---")
for ep in range(50):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, p, kl_loss = model(data, compute_dec=True, spatial_adj_norm=spatial_adj_norm)
    loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    optimizer.step()

    emb = fused_pro.detach().numpy()
    preds = q.argmax(dim=1).detach().numpy()
    unique = len(np.unique(preds))
    counts = np.bincount(preds, minlength=K)

    try:
        sil = silhouette_score(emb, preds)
    except Exception:
        sil = -1.0

    # Also check KMeans on emb
    km_sil = silhouette_score(emb, KMeans(n_clusters=K, n_init=5, random_state=42).fit_predict(emb))

    c = model.dec.cluster_centers.detach().numpy()
    c_dist = pdist(c).mean()
    c_min = pdist(c).min()

    if (ep + 1) % 10 == 0 or ep < 5:
        print(f"DEC Ep {ep+1:2d} | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Unique: {unique} | Sil(q): {sil:.4f} | Sil(km): {km_sil:.4f} | C_dist: {c_dist:.4f} | C_min: {c_min:.4f}")
        print(f"   Counts: {counts}")
