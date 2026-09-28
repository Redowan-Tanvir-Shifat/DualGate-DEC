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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

p = r'c:\Tanvir Shifat\Research\Research_Study\data\6_Datasets\Mouse_Brain_E11_S1'
adata_RNA = sc.read_h5ad(os.path.join(p, 'adata_RNA.h5ad'))
adata_aux = sc.read_h5ad(os.path.join(p, 'adata_ATAC.h5ad'))
import pandas as pd
anno = pd.read_csv(os.path.join(p, 'anno.csv'), index_col=0)
gt = anno['cluster'].values

adata_RNA.var_names_make_unique()
adata_aux.var_names_make_unique()
adata_RNA.obsm['spatial'] = adata_RNA.obs[['x', 'y']].values if 'x' in adata_RNA.obs else np.random.randn(len(adata_RNA), 2)

sc.pp.filter_genes(adata_RNA, min_cells=10)
sc.pp.normalize_total(adata_RNA, target_sum=1e4)
sc.pp.log1p(adata_RNA)
sc.pp.highly_variable_genes(adata_RNA, flavor='seurat', n_top_genes=3000)
sc.pp.scale(adata_RNA)
X_rna = adata_RNA[:, adata_RNA.var['highly_variable']].X
if sp.issparse(X_rna): X_rna = X_rna.toarray()

def tfidf(X):
    tf = X / (X.sum(axis=1, keepdims=True) + 1e-12)
    idf = np.log(1.0 + X.shape[0] / (X.sum(axis=0, keepdims=True) + 1e-12))
    return tf * idf

raw_mat = adata_aux.X.toarray() if sp.issparse(adata_aux.X) else np.array(adata_aux.X)
adata_aux.X = tfidf(raw_mat)
sc.pp.normalize_total(adata_aux, target_sum=1e4)
sc.pp.log1p(adata_aux)
X_atac = PCA(n_components=50, random_state=42).fit_transform(adata_aux.X)

# Graph
sim_mat = cosine_similarity(X_rna)
nbrs = NearestNeighbors(n_neighbors=16, metric='cosine').fit(X_rna)
_, idxs = nbrs.kneighbors(X_rna)
adj_sim = np.zeros_like(sim_mat, dtype=int)
for i in range(len(X_rna)):
    for j in idxs[i][1:]:
        adj_sim[i, j] = 1
        adj_sim[j, i] = 1
sim_edge_index = torch.tensor(np.array(np.nonzero(adj_sim)), dtype=torch.long)
sim_edge_weight = torch.tensor(sim_mat[adj_sim > 0], dtype=torch.float)

knn_graph = kneighbors_graph(adata_RNA.obsm['spatial'], n_neighbors=15, mode='distance', include_self=False)
knn_graph = knn_graph.maximum(knn_graph.T)
dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long)
dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float)

sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
common_edges = sim_edges.intersection(dist_edges)
common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long)
common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float)

x_RNA = torch.tensor(X_rna, dtype=torch.float)
x_ADT = torch.tensor(X_atac, dtype=torch.float)

n_clusters = len(np.unique(gt))
print(f"Data prepared: {X_rna.shape[0]} spots, {n_clusters} clusters")
