import os
import sys
sys.path.append('.')
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from scipy.spatial.distance import pdist

# Generate benchmark data with moderate noise
torch.manual_seed(123)
np.random.seed(123)
N = 400
K = 6
InRNA = 200
InAux = 25

gt_labels = np.random.randint(0, K, size=N)
centers_rna = np.random.randn(K, InRNA) * 2.0
centers_aux = np.random.randn(K, InAux) * 2.0

x_rna_np = np.zeros((N, InRNA), dtype=np.float32)
x_aux_np = np.zeros((N, InAux), dtype=np.float32)
for i in range(N):
    c = gt_labels[i]
    x_rna_np[i] = centers_rna[c] + np.random.randn(InRNA) * 1.0
    x_aux_np[i] = centers_aux[c] + np.random.randn(InAux) * 1.0

positions = np.zeros((N, 2))
pos_centers = np.random.randn(K, 2) * 5.0
for i in range(N):
    positions[i] = pos_centers[gt_labels[i]] + np.random.randn(2) * 1.0

from sklearn.neighbors import kneighbors_graph
adj = kneighbors_graph(positions, n_neighbors=12, mode='connectivity', include_self=False).toarray()
adj = np.maximum(adj, adj.T)
dist_edge_index = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.long)
dist_edge_weight = torch.ones(dist_edge_index.size(1), dtype=torch.float)

from sklearn.metrics.pairwise import cosine_similarity
sim_mat = cosine_similarity(x_rna_np)
sim_adj = (sim_mat > np.percentile(sim_mat, 88)).astype(int)
np.fill_diagonal(sim_adj, 0)
sim_edge_index = torch.tensor(np.array(np.nonzero(sim_adj)), dtype=torch.long)
sim_edge_weight = torch.tensor(sim_mat[sim_adj > 0], dtype=torch.float)

common_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist())).intersection(
    set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
)
if len(common_edges) == 0:
    common_edge_index = dist_edge_index[:, :50]
    common_edge_weight = torch.ones(50)
else:
    common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long)
    common_edge_weight = torch.ones(common_edge_index.size(1))

data = Data()
data.x_RNA = torch.tensor(x_rna_np)
data.x_ADT = torch.tensor(x_aux_np)
data.sim_edge_index = sim_edge_index
data.sim_edge_weight = sim_edge_weight
data.dist_edge_index = dist_edge_index
data.dist_edge_weight = dist_edge_weight
data.common_edge_index = common_edge_index
data.common_edge_weight = common_edge_weight

spatial_dense = torch.tensor(adj, dtype=torch.float32) + torch.eye(N)
spatial_adj_norm = spatial_dense / spatial_dense.sum(dim=1, keepdim=True)

from scratch.test_principled_dec_fixes import DualGCN, ASTRA_v1_DEC

# Train base Stage 1 model
base_model = ASTRA_v1_DEC(in_channels=InRNA, hidden_channels=128, out_channels=64, q_dim=InAux, num_clusters=K)
opt = torch.optim.Adam(base_model.parameters(), lr=1e-3)

best_sil_s1 = -1.0
best_state_s1 = None
best_emb_s1 = None

for ep in range(25):
    base_model.train()
    opt.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro = base_model(data, compute_dec=False)
    loss, _, _, _ = base_model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
    loss.backward()
    opt.step()

    base_model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_eval, _ = base_model(data, compute_dec=False)
        emb = fused_pro_eval.numpy()
    km = KMeans(n_clusters=K, n_init=5, random_state=42).fit(emb)
    sil = silhouette_score(emb, km.labels_)
    if sil > best_sil_s1:
        best_sil_s1 = sil
        best_state_s1 = copy.deepcopy(base_model.state_dict())
        best_emb_s1 = emb.copy()

print(f"Base Stage 1 Peak Silhouette: {best_sil_s1:.4f}")

# =========================================================================
# CASE 1: OLD / UNTUNED PIPELINE
# (No model restore at bridge, lr=1e-3, P updated every step, lambda_sp=0.4, beta=25.0)
# =========================================================================
print("\n--- Testing CASE 1: OLD Pipeline Dynamics ---")
model_old = copy.deepcopy(base_model) # Sits at epoch 25 (NOT best checkpoint!)
km_init_old = KMeans(n_clusters=K, n_init=20, random_state=42).fit(best_emb_s1) # fits best emb (e.g. from earlier ep)
model_old.init_cluster_centers(km_init_old.cluster_centers_)
model_old.dec.lambda_spatial = 0.4
opt_old = opt # keeps old optimizer with lr=1e-3 and old moment buffers

old_sils = []
for ep in range(25):
    model_old.train()
    opt_old.zero_grad()
    # P updated EVERY step
    sim_z, dist_z, fused_z, fused_pro, pro = model_old.gcn(
        data.x_RNA, data.x_ADT,
        data.sim_edge_index, data.sim_edge_weight,
        data.dist_edge_index, data.dist_edge_weight,
        data.common_edge_index, data.common_edge_weight
    )
    q = model_old.dec.compute_q(fused_pro)
    p = model_old.dec.compute_spatial_target_p(q.detach(), spatial_adj_norm)
    kl_loss = F.kl_div(q.log(), p, reduction='batchmean')
    
    # Old loss: beta=25.0
    combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
    l_rec = F.mse_loss(combined_raw, model_old.gcn.reconstruct_joint(fused_pro))
    l_sim = F.mse_loss(data.x_RNA, model_old.gcn.reconstruct_rna(sim_z))
    l_dist = F.mse_loss(data.x_RNA, model_old.gcn.reconstruct_rna(dist_z))
    l_aux = F.mse_loss(data.x_ADT, model_old.gcn.reconstruct_aux(pro))
    l_sp = model_old.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
    total_loss = 25.0 * (l_rec + l_sim + l_dist + l_aux) + 10.0 * l_sp + 0.5 * kl_loss
    total_loss.backward()
    opt_old.step()

    model_old.eval()
    with torch.no_grad():
        _, _, _, fused_pro_eval, _ = model_old.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight
        )
        q_eval = model_old.dec.compute_q(fused_pro_eval)
        preds = q_eval.argmax(dim=1).numpy()
        emb = fused_pro_eval.numpy()
    try:
        s = silhouette_score(emb, preds)
    except Exception:
        s = -1.0
    old_sils.append(s)

print(f"Old Pipeline Sils (Ep 1, 5, 10, 15, 20, 25): {[round(old_sils[i], 4) for i in [0, 4, 9, 14, 19, 24]]}")
print(f"Old Pipeline Final Sil: {old_sils[-1]:.4f} (Change from Stage 1 Peak: {old_sils[-1] - best_sil_s1:+.4f})")

# =========================================================================
# CASE 2: NEW / PRINCIPLED PIPELINE
# (Model restored at bridge, lr=1e-4, P frozen for T=5, lambda_sp=0.15, beta_stage2=5.0)
# =========================================================================
print("\n--- Testing CASE 2: NEW Principled Pipeline Dynamics ---")
model_new = copy.deepcopy(base_model)
model_new.load_state_dict(best_state_s1) # 1. Model restored to peak!
model_new.eval()
with torch.no_grad():
    _, _, _, fused_pro_best, _ = model_new(data, compute_dec=False)
    best_emb_aligned = fused_pro_best.numpy()

km_init_new = KMeans(n_clusters=K, n_init=20, random_state=42).fit(best_emb_aligned)
model_new.init_cluster_centers(km_init_new.cluster_centers_)
model_new.dec.lambda_spatial = 0.15 # 2. Tempered spatial Potts
opt_new = torch.optim.Adam(model_new.parameters(), lr=1e-4) # 3. Fresh fine-tuning optimizer with lr=1e-4

new_sils = []
p_target_new = None
for ep in range(25):
    model_new.train()
    # 4. Periodic target distribution update
    if ep % 5 == 0:
        with torch.no_grad():
            _, _, _, f_pro, _ = model_new(data, compute_dec=False)
            q_curr = model_new.dec.compute_q(f_pro)
            p_target_new = model_new.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

    opt_new.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss = model_new(data, compute_dec=True, p_target=p_target_new)
    # 5. Balanced Stage 2 loss
    loss, _, _, _ = model_new.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    opt_new.step()

    model_new.eval()
    with torch.no_grad():
        _, _, _, fused_pro_eval, _ = model_new(data, compute_dec=False)
        q_eval = model_new.dec.compute_q(fused_pro_eval)
        preds = q_eval.argmax(dim=1).numpy()
        emb = fused_pro_eval.numpy()
    try:
        s = silhouette_score(emb, preds)
    except Exception:
        s = -1.0
    new_sils.append(s)

print(f"New Pipeline Sils (Ep 1, 5, 10, 15, 20, 25): {[round(new_sils[i], 4) for i in [0, 4, 9, 14, 19, 24]]}")
print(f"New Pipeline Peak Sil: {max(new_sils):.4f} (Improvement over Stage 1: {max(new_sils) - best_sil_s1:+.4f})")
