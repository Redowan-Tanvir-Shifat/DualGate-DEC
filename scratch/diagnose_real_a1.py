import os
import torch
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# Load ASTRA DEC classes from notebook code
import sys
sys.path.append('.')

# Let's import the exact classes from our test script
from scratch.test_full_astra_dec_pipeline import DualGCN, SpatialPottsDEC, ASTRA_v1_DEC, Data

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load 10x_human_lymph_node_A1
base = "data/10x_human_lymph_node_A1"
adata_RNA = sc.read_h5ad(os.path.join(base, "adata_RNA.h5ad"))
adata_ADT = sc.read_h5ad(os.path.join(base, "adata_ADT.h5ad"))
anno_df = pd.read_csv(os.path.join(base, "annotation.csv"), index_col=0)

common = adata_RNA.obs_names.intersection(adata_ADT.obs_names).intersection(anno_df.index)
adata_RNA = adata_RNA[common].copy()
adata_ADT = adata_ADT[common].copy()
adata_RNA.obs['ground_truth'] = anno_df.loc[common, 'manual-anno'].values

# Fast Preprocessing
sc.pp.filter_genes(adata_RNA, min_cells=10)
sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata_RNA, target_sum=1e4)
sc.pp.log1p(adata_RNA)
sc.pp.scale(adata_RNA)
RNA_data = adata_RNA[:, adata_RNA.var['highly_variable']].X.toarray()

# ADT local clr
def clr(adata):
    def s_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))
    X = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
    adata.X = np.apply_along_axis(s_clr, 1, X)
    sc.pp.scale(adata)
    return adata.X

ADT_data = clr(adata_ADT)
cell_positions = adata_RNA.obsm['spatial']

print(f"RNA shape: {RNA_data.shape}, ADT shape: {ADT_data.shape}")

# Build graph
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

nbrs = NearestNeighbors(n_neighbors=16, metric='cosine').fit(RNA_data)
_, indices = nbrs.kneighbors(RNA_data)
sim_adj = np.zeros((len(RNA_data), len(RNA_data)), dtype=int)
for i in range(len(RNA_data)):
    for j in indices[i][1:]:
        sim_adj[i, j] = 1
        sim_adj[j, i] = 1

similarity_matrix = cosine_similarity(RNA_data)
sim_edge_index = torch.tensor(np.array(np.nonzero(sim_adj)), dtype=torch.long).to(device)
sim_edge_weight = torch.tensor(similarity_matrix[sim_adj > 0], dtype=torch.float).to(device)

knn_graph = kneighbors_graph(cell_positions, n_neighbors=15, mode='distance', include_self=False)
knn_graph = knn_graph.maximum(knn_graph.T)
dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long).to(device)
dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float).to(device)

sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
common_edges = sim_edges.intersection(dist_edges)
common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long).to(device)
common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float).to(device)

data = Data()
data.x_RNA = torch.tensor(RNA_data, dtype=torch.float).to(device)
data.x_ADT = torch.tensor(ADT_data, dtype=torch.float).to(device)
data.sim_edge_index = sim_edge_index
data.sim_edge_weight = sim_edge_weight
data.dist_edge_index = dist_edge_index
data.dist_edge_weight = dist_edge_weight
data.common_edge_index = common_edge_index
data.common_edge_weight = common_edge_weight

# Spatial normalized adjacency
N = len(RNA_data)
spatial_dense = torch.sparse_coo_tensor(dist_edge_index, torch.ones(dist_edge_index.size(1), device=device), size=(N, N)).to_dense()
spatial_dense = spatial_dense + torch.eye(N, device=device)
spatial_adj_norm = spatial_dense / (spatial_dense.sum(dim=1, keepdim=True) + 1e-12)

n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
print(f"Num clusters: {n_clusters}")

# Initialize model
model = ASTRA_v1_DEC(
    in_channels=RNA_data.shape[1],
    hidden_channels=512,
    out_channels=64,
    q_dim=ADT_data.shape[1],
    num_clusters=n_clusters,
    lambda_dec=0.5,
    lambda_spatial=0.4
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("\n--- Running Stage 1 (30 epochs) ---")
best_sil = -1.0
best_emb = None
for epoch in range(30):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro = model(data, compute_dec=False)
    loss, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
    loss.backward()
    optimizer.step()

    emb = fused_pro.detach().cpu().numpy()
    kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=42).fit(emb)
    sil = float(silhouette_score(emb, kmeans.labels_))
    ari = float(adjusted_rand_score(adata_RNA.obs['ground_truth'], kmeans.labels_))
    if sil > best_sil:
        best_sil = sil
        best_emb = emb.copy()
    if (epoch + 1) % 10 == 0:
        print(f"Stage 1 Ep {epoch+1:2d} | Loss: {loss.item():.4f} | Sil: {sil:.4f} | ARI: {ari:.4f} | Best Sil: {best_sil:.4f}")

print(f"\nSeeding DEC with Stage 1 best embeddings (Sil: {best_sil:.4f})...")
kmeans_init = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit(best_emb)
model.init_cluster_centers(kmeans_init.cluster_centers_)

print("\n--- Running Stage 2 (30 epochs of DEC) ---")
for epoch in range(30):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, p, kl_loss = model(data, compute_dec=True, spatial_adj_norm=spatial_adj_norm)
    loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    optimizer.step()

    emb = fused_pro.detach().cpu().numpy()
    preds = q.argmax(dim=1).detach().cpu().numpy()
    unique_clusters = len(np.unique(preds))
    cluster_counts = np.bincount(preds, minlength=n_clusters)

    try:
        sil = float(silhouette_score(emb, preds))
    except Exception as e:
        sil = -1.0

    ari = float(adjusted_rand_score(adata_RNA.obs['ground_truth'], preds))

    # Also check what KMeans on emb gives in Stage 2!
    km_preds = KMeans(n_clusters=n_clusters, n_init=5, random_state=42).fit_predict(emb)
    km_sil = float(silhouette_score(emb, km_preds))
    km_ari = float(adjusted_rand_score(adata_RNA.obs['ground_truth'], km_preds))

    if (epoch + 1) % 5 == 0 or epoch < 5:
        print(f"DEC Ep {epoch+1:2d} | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Unique: {unique_clusters} | Sil (q): {sil:.4f} | ARI (q): {ari:.4f} | Sil (km): {km_sil:.4f} | ARI (km): {km_ari:.4f}")
        print(f"   Cluster distribution: {cluster_counts}")
