import os
import scanpy as sc
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

p = r'c:\Tanvir Shifat\Research\Research_Study\data\6_Datasets\Mouse_Brain_E15_S1'
adata_RNA = sc.read_h5ad(os.path.join(p, 'adata_RNA.h5ad'))
adata_omics2 = sc.read_h5ad(os.path.join(p, 'adata_ATAC.h5ad'))

def tfidf(count_mat):
    tf = count_mat / (count_mat.sum(axis=1, keepdims=True) + 1e-12)
    idf = np.log(1.0 + count_mat.shape[0] / (count_mat.sum(axis=0, keepdims=True) + 1e-12))
    return tf * idf

adata_RNA.var_names_make_unique()
adata_omics2.var_names_make_unique()

if 'spatial' not in adata_RNA.obsm:
    spatial_cols = [c for c in adata_RNA.obs.columns if c.lower() in ['x', 'y', 'imagecol', 'imagerow', 'spatial1', 'spatial2']]
    if len(spatial_cols) >= 2:
        adata_RNA.obsm['spatial'] = adata_RNA.obs[spatial_cols[:2]].values.astype(float)
    else:
        adata_RNA.obsm['spatial'] = np.random.randn(adata_RNA.shape[0], 2)
adata_omics2.obsm['spatial'] = adata_RNA.obsm['spatial']

sc.pp.filter_genes(adata_RNA, min_cells=10)
try:
    sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=3000)
except Exception:
    sc.pp.normalize_total(adata_RNA, target_sum=1e4)
    sc.pp.log1p(adata_RNA)
    sc.pp.highly_variable_genes(adata_RNA, flavor="seurat", n_top_genes=3000)

if 'log1p' not in adata_RNA.uns:
    sc.pp.normalize_total(adata_RNA, target_sum=1e4)
    sc.pp.log1p(adata_RNA)
sc.pp.scale(adata_RNA)

RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
if sp.issparse(RNA_expression):
    RNA_expression = RNA_expression.toarray()

raw_mat = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
adata_omics2.X = tfidf(raw_mat)
sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
sc.pp.log1p(adata_omics2)
n_comps = min(50, adata_omics2.shape[1])
pca_model = PCA(n_components=n_comps, random_state=42)
X_atac = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else adata_omics2.X
ADT_expression = pca_model.fit_transform(X_atac)

print("RNA_expression shape:", RNA_expression.shape)
print("ADT_expression shape:", ADT_expression.shape)
print("cell_positions shape:", adata_RNA.obsm['spatial'].shape)

# Now build graph
similarity_matrix = cosine_similarity(RNA_expression)
nbrs = NearestNeighbors(n_neighbors=16, metric='cosine').fit(RNA_expression)
_, indices = nbrs.kneighbors(RNA_expression)

adjacency_matrix = np.zeros_like(similarity_matrix, dtype=int)
for i in range(len(RNA_expression)):
    for j in indices[i][1:]:
        adjacency_matrix[i, j] = 1
        adjacency_matrix[j, i] = 1

sim_edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long)
sim_edge_weight = torch.tensor(similarity_matrix[adjacency_matrix > 0], dtype=torch.float)

knn_graph = kneighbors_graph(adata_RNA.obsm['spatial'], n_neighbors=15, mode='distance', include_self=False)
knn_graph = knn_graph.maximum(knn_graph.T)
dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long)
dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float)

sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
common_edges = sim_edges.intersection(dist_edges)

print("Number of sim edges:", len(sim_edges))
print("Number of dist edges:", len(dist_edges))
print("Number of common edges:", len(common_edges))

common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long)
common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float)

print("common_edge_index shape:", common_edge_index.shape)
print("common_edge_index max node:", common_edge_index.max().item() if common_edge_index.numel() > 0 else 0)
unique_nodes_common = torch.unique(common_edge_index)
print("Unique nodes with common edges:", len(unique_nodes_common))

# Test GCNConv with common_edge_index
conv = GCNConv(50, 64)
x_in = torch.tensor(ADT_expression, dtype=torch.float)
out = conv(x_in, common_edge_index, common_edge_weight)
print("GCNConv output shape:", out.shape)
