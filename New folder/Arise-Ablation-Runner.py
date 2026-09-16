#!/usr/bin/env python3
"""
ARISE Leave-One-Out (LOO) Ablation Runner
Exact parity with Arise-sill-ablation-site.py for the full model baseline,
with modular ablations for isolating each component's contribution.

Ablation Variants (17 Total):
  Core Architecture & Loss:
    - full: Full ARISE model (Exact replication of Arise-sill-ablation-site.py)
    - no_spatial_loss: gamma = 0
    - no_recon_loss: beta = 0
    - no_reg_loss: delta = 0
    - mlp_only: Replace GCNConv with Linear layers (No graph message passing)
    - sim_graph_only: RNA branch uses only expression similarity graph
    - dist_graph_only: RNA branch uses only spatial distance graph
    - no_common_graph: ADT branch uses standard KNN graph instead of common graph
    - rna_only: Single-modality (RNA only, ADT/ATAC removed)
    - no_learned_fusion: Direct tensor concatenation without learned fusion layers
  
  High-Impact Additions (Categories A to E):
    - other_modality_only: Single-modality (ADT/ATAC only, RNA removed) [Cat A]
    - no_joint_decoder: Remove joint multimodal reconstruction loss [Cat B]
    - gat_conv: Graph Attention Network backbone (GATConv) [Cat C]
    - graphsage_conv: Inductive GraphSAGE backbone (SAGEConv) [Cat C]
    - k_sparse: Sparse neighborhood topology (k=5 vs default k=15) [Cat D]
    - k_dense: Dense neighborhood topology (k=30 vs default k=15) [Cat D]
    - fixed_last_epoch: Evaluates Epoch 350 without Silhouette checkpointing [Cat E]
"""

import os
import sys
import time
import argparse
import random
import numpy as np
import pandas as pd
import scipy
import sklearn
import anndata
import scanpy as sc
from typing import Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

# ---------------------------------------------------------------------------
# Preprocessing Utilities (Exact match with Arise-sill-ablation-site.py)
# ---------------------------------------------------------------------------

def clr_normalize_each_cell(adata, inplace=True):
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp_val = np.exp(s / len(x))
        return np.log1p(x / exp_val)

    if not inplace:
        adata = adata.copy()

    X = adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.array(adata.X)
    X = np.asarray(X, dtype=np.float32)
    adata.X = np.apply_along_axis(seurat_clr, 1, X)
    return adata

def pca(adata, use_reps=None, n_comps=10):
    from sklearn.decomposition import PCA
    pca_model = PCA(n_components=n_comps)
    if use_reps is not None:
        feat_pca = pca_model.fit_transform(adata.obsm[use_reps])
    else:
        feat_pca = pca_model.fit_transform(adata.X.toarray() if scipy.sparse.issparse(adata.X) else adata.X)
    return feat_pca

def normalize(adata, highly_genes=3000):
    sc.pp.filter_genes(adata, min_cells=100)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    X = adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.array(adata.X)
    X = np.asarray(X, dtype=np.float32)
    counts = np.sum(X, axis=1, keepdims=True)
    counts[counts == 0] = 1.0
    adata.X = (X / counts) * 10000.0
    sc.pp.scale(adata, zero_center=False, max_value=10)
    return adata

def Protein(adata):
    adata = clr_normalize_each_cell(adata)
    sc.pp.scale(adata)
    return adata

def tfidf(X):
    import scipy.sparse as sp
    idf = X.shape[0] / X.sum(axis=0)
    if sp.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return sp.csr_matrix(tf.multiply(idf))
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf

def preprocess_universal(adata_RNA, adata_omics2, dataset_name):
    # Preprocess RNA (same for both modalities)
    sc.pp.filter_genes(adata_RNA, min_cells=10)
    sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata_RNA, target_sum=1e4)
    sc.pp.log1p(adata_RNA)
    sc.pp.scale(adata_RNA)

    RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
    if scipy.sparse.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    # Preprocess second modality
    if dataset_name.startswith("10x"):
        adata_omics2 = adata_omics2[adata_RNA.obs_names].copy()
        adata_omics2 = Protein(adata_omics2)
        ADT_expression = adata_omics2.X
    else:
        adata_omics2 = adata_omics2[adata_RNA.obs_names].copy()
        adata_omics2.X = tfidf(adata_omics2.X)
        sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
        sc.pp.log1p(adata_omics2)
        n_comps = min(60, adata_omics2.shape[1])
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=n_comps)
        ADT_expression = adata_omics2.obsm['feat']

    if scipy.sparse.issparse(ADT_expression):
        ADT_expression = ADT_expression.toarray()

    return RNA_expression, ADT_expression

# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

class DualGraphData(Data):
    def __init__(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                 dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight,
                 adt_knn_edge_index=None, adt_knn_edge_weight=None):
        super().__init__()
        self.x_RNA = x_RNA
        self.x_ADT = x_ADT
        self.sim_edge_index = sim_edge_index
        self.sim_edge_weight = sim_edge_weight
        self.dist_edge_index = dist_edge_index
        self.dist_edge_weight = dist_edge_weight
        self.common_edge_index = common_edge_index
        self.common_edge_weight = common_edge_weight
        self.adt_knn_edge_index = adt_knn_edge_index
        self.adt_knn_edge_weight = adt_knn_edge_weight

def build_dual_graph(RNA_expression, ADT_expression, cell_positions, device='cpu', num_neighbors=15):
    similarity_matrix = cosine_similarity(RNA_expression)

    nbrs = NearestNeighbors(n_neighbors=num_neighbors + 1, metric='cosine').fit(RNA_expression)
    distances, indices = nbrs.kneighbors(RNA_expression)

    adjacency_matrix = np.zeros_like(similarity_matrix, dtype=int)
    for i in range(len(RNA_expression)):
        for j in indices[i][1:]:
            adjacency_matrix[i, j] = 1
            adjacency_matrix[j, i] = 1

    sim_edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long).to(device)
    sim_edge_weight = torch.tensor(similarity_matrix[adjacency_matrix > 0], dtype=torch.float).to(device)

    distance_matrix = cdist(cell_positions, cell_positions, metric='euclidean')
    knn_graph = kneighbors_graph(cell_positions, n_neighbors=num_neighbors, mode='distance', include_self=False)
    knn_graph = knn_graph.maximum(knn_graph.T)

    dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long).to(device)
    dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float).to(device)

    sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
    dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
    common_edges = sim_edges.intersection(dist_edges)

    if len(common_edges) > 0:
        common_edge_index = torch.tensor(np.array(list(zip(*common_edges))), dtype=torch.long).to(device)
        common_edge_weight = torch.ones(common_edge_index.shape[1], dtype=torch.float).to(device)
    else:
        common_edge_index = sim_edge_index
        common_edge_weight = sim_edge_weight

    # Standalone ADT KNN graph (for Variant: no_common_graph / other_modality_only)
    adt_nbrs = NearestNeighbors(n_neighbors=num_neighbors + 1, metric='cosine').fit(ADT_expression)
    _, adt_indices = adt_nbrs.kneighbors(ADT_expression)
    n_nodes = len(ADT_expression)
    adt_adj = np.zeros((n_nodes, n_nodes), dtype=int)
    for i in range(n_nodes):
        for j in adt_indices[i][1:]:
            adt_adj[i, j] = 1
            adt_adj[j, i] = 1
    adt_knn_edge_index = torch.tensor(np.array(np.nonzero(adt_adj)), dtype=torch.long).to(device)
    adt_knn_edge_weight = torch.ones(adt_knn_edge_index.size(1), dtype=torch.float).to(device)

    x_RNA = torch.tensor(RNA_expression, dtype=torch.float).to(device)
    x_ADT = torch.tensor(ADT_expression, dtype=torch.float).to(device)

    return DualGraphData(
        x_RNA=x_RNA,
        x_ADT=x_ADT,
        sim_edge_index=sim_edge_index,
        sim_edge_weight=sim_edge_weight,
        dist_edge_index=dist_edge_index,
        dist_edge_weight=dist_edge_weight,
        common_edge_index=common_edge_index,
        common_edge_weight=common_edge_weight,
        adt_knn_edge_index=adt_knn_edge_index,
        adt_knn_edge_weight=adt_knn_edge_weight
    )

# ---------------------------------------------------------------------------
# Ablation Neural Network Architecture
# ---------------------------------------------------------------------------

class DualGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q, dropout=0.0, variant='full'):
        super(DualGCN, self).__init__()
        self.variant = variant
        self.dropout = dropout

        # Encoder Layers based on variant backbone
        if self.variant == 'mlp_only':
            self.x_RNA1 = nn.Linear(in_channels, hidden_channels)
            self.x_RNA2 = nn.Linear(in_channels, hidden_channels)
            self.protein3 = nn.Linear(q, out_channels)
            self.sim_conv = nn.Linear(hidden_channels, out_channels)
            self.dist_conv = nn.Linear(hidden_channels, out_channels)
        elif self.variant == 'gat_conv':
            self.x_RNA1 = GATConv(in_channels, hidden_channels, heads=1, concat=False)
            self.x_RNA2 = GATConv(in_channels, hidden_channels, heads=1, concat=False)
            self.protein3 = GATConv(q, out_channels, heads=1, concat=False)
            self.sim_conv = GATConv(hidden_channels, out_channels, heads=1, concat=False)
            self.dist_conv = GATConv(hidden_channels, out_channels, heads=1, concat=False)
        elif self.variant == 'graphsage_conv':
            self.x_RNA1 = SAGEConv(in_channels, hidden_channels)
            self.x_RNA2 = SAGEConv(in_channels, hidden_channels)
            self.protein3 = SAGEConv(q, out_channels)
            self.sim_conv = SAGEConv(hidden_channels, out_channels)
            self.dist_conv = SAGEConv(hidden_channels, out_channels)
        else: # Standard GCNConv
            self.x_RNA1 = GCNConv(in_channels, hidden_channels)
            self.x_RNA2 = GCNConv(in_channels, hidden_channels)
            self.protein3 = GCNConv(q, out_channels)
            self.sim_conv = GCNConv(hidden_channels, out_channels)
            self.dist_conv = GCNConv(hidden_channels, out_channels)

        # ADT encoder for other_modality_only
        if self.variant == 'other_modality_only':
            self.x_ADT1 = GCNConv(q, hidden_channels)
            self.x_ADT2 = GCNConv(q, hidden_channels)
            self.adt_sim_conv = GCNConv(hidden_channels, out_channels)
            self.adt_dist_conv = GCNConv(hidden_channels, out_channels)

        # Fusion Layers
        if self.variant not in ['no_learned_fusion', 'other_modality_only']:
            self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
            self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
        elif self.variant == 'other_modality_only':
            self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))

        # Decoders
        if self.variant == 'no_learned_fusion':
            self.deconv_joint = nn.Linear(3 * out_channels, hidden_channels)
        else:
            self.deconv_joint = nn.Linear(out_channels, hidden_channels)

        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q)
        self.deconv5 = nn.Linear(hidden_channels, q + in_channels)

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        
        if self.variant == 'other_modality_only':
            # Single-modality (ADT/ATAC branch only)
            xs = F.relu(self.x_ADT1(x_ADT, common_edge_index, common_edge_weight))
            xs = F.dropout(xs, self.dropout, training=self.training)
            xd = F.relu(self.x_ADT2(x_ADT, dist_edge_index, dist_edge_weight))
            xd = F.dropout(xd, self.dropout, training=self.training)
            x_sim = self.adt_sim_conv(xs, common_edge_index, common_edge_weight)
            x_dist = self.adt_dist_conv(xd, dist_edge_index, dist_edge_weight)
            combined = torch.cat([x_sim, x_dist], dim=1)
            fused = self.fusion_layer1(combined)
            return x_sim, x_dist, fused, fused, fused

        if self.variant == 'mlp_only':
            xs = F.relu(self.x_RNA1(x_RNA))
            xs = F.dropout(xs, self.dropout, training=self.training)
            xd = F.relu(self.x_RNA2(x_RNA))
            xd = F.dropout(xd, self.dropout, training=self.training)
            x_sim = self.sim_conv(xs)
            x_dist = self.dist_conv(xd)
            pro = self.protein3(x_ADT)
        elif self.variant in ['gat_conv', 'graphsage_conv']:
            # GAT and GraphSAGE message passing
            xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index))
            xs = F.dropout(xs, self.dropout, training=self.training)
            xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index))
            xd = F.dropout(xd, self.dropout, training=self.training)
            x_sim = self.sim_conv(xs, sim_edge_index)
            x_dist = self.dist_conv(xd, dist_edge_index)
            pro = self.protein3(x_ADT, common_edge_index)
        else: # Standard GCNConv
            xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
            xs = F.dropout(xs, self.dropout, training=self.training)
            xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
            xd = F.dropout(xd, self.dropout, training=self.training)
            x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)
            x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
            pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

        # RNA branch handling
        if self.variant == 'sim_graph_only':
            fused = x_sim
        elif self.variant == 'dist_graph_only':
            fused = x_dist
        elif self.variant == 'no_learned_fusion':
            fused = torch.cat([x_sim, x_dist], dim=1)
        else:
            combined = torch.cat([x_sim, x_dist], dim=1)
            fused = self.fusion_layer1(combined)

        # Cross-modal branch handling
        if self.variant == 'rna_only':
            fused_pro = fused
        elif self.variant == 'no_learned_fusion':
            fused_pro = torch.cat([fused, pro], dim=1)
        else:
            combined_protein = torch.cat([fused, pro], dim=1)
            fused_pro = self.fusion_layer2(combined_protein)

        return x_sim, x_dist, fused, fused_pro, pro

    def reconstruct(self, z):
        x_recon = F.relu(self.deconv1(z))
        return self.deconv2(x_recon)

    def reconstruct2(self, z):
        x_recon = F.relu(self.deconv1(z))
        return self.deconv4(x_recon)

    def reconstruct3(self, z):
        x_recon = F.relu(self.deconv_joint(z))
        return self.deconv5(x_recon)


class Dual(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q, num_clusters,
                 beta=25.0, gamma=10.0, delta=1.0, dropout=0.0,
                 l1_lambda=1e-4, l2_lambda=1e-3, variant='full'):
        super(Dual, self).__init__()
        self.variant = variant
        self.gcn = DualGCN(in_channels, hidden_channels, out_channels, q, dropout=dropout, variant=variant)
        
        cluster_dim = out_channels
        if variant == 'no_learned_fusion':
            cluster_dim = 3 * out_channels

        self.cluster_layer = nn.Parameter(torch.Tensor(num_clusters, cluster_dim))
        self.num_clusters = num_clusters
        
        self.beta = beta if variant != 'no_recon_loss' else 0.0
        self.gamma = gamma if variant != 'no_spatial_loss' else 0.0
        self.delta = delta if variant != 'no_reg_loss' else 0.0
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.cluster_layer.data)

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        return self.gcn(x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                        dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight)

    def target_distribution(self, q):
        weight = q ** 2 / q.sum(0)
        return (weight.t() / weight.sum(1)).t()

    def compute_regularization_loss(self):
        if self.delta == 0.0:
            return torch.tensor(0.0, device=self.cluster_layer.device)
        l1_loss = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_loss = sum(torch.sum(p ** 2) for p in self.parameters())
        return self.l1_lambda * l1_loss + self.l2_lambda * l2_loss

    def cosine_similarity(self, emb):
        mat = torch.matmul(emb, emb.T)
        norm = torch.norm(emb, p=2, dim=1).reshape((emb.shape[0], 1))
        mat = torch.div(mat, torch.matmul(norm, norm.T))
        mat = torch.where(torch.isnan(mat), torch.zeros_like(mat), mat)
        mat = mat - torch.diag_embed(torch.diag(mat))
        return mat

    def spatial_regularization_loss(self, emb, dist_edge_index, dist_edge_weight):
        if self.gamma == 0.0:
            return torch.tensor(0.0, device=emb.device)
        num_nodes = emb.size(0)
        graph_nei = torch.sparse_coo_tensor(dist_edge_index, torch.ones_like(dist_edge_weight),
                                            size=(num_nodes, num_nodes)).to_dense()
        graph_neg = 1 - graph_nei
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))

        neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
        neg_loss = torch.mul(graph_neg, torch.log(1 - sim_mat + 1e-10)).mean()

        return -(neigh_loss + neg_loss) / 2

    def compute_losses(self, x_RNA, x_ADT, sim_z, dist_z, fused_z, fused_pro, combined_raw, pro):
        if self.beta > 0.0:
            if self.variant == 'rna_only':
                l_rec = F.mse_loss(x_RNA, self.gcn.reconstruct(fused_pro))
                l_sim = F.mse_loss(x_RNA, self.gcn.reconstruct(sim_z))
                l_dist = F.mse_loss(x_RNA, self.gcn.reconstruct(dist_z))
                recon_total = l_rec + l_sim + l_dist
            elif self.variant == 'other_modality_only':
                l_rec = F.mse_loss(x_ADT, self.gcn.reconstruct2(fused_pro))
                l_sim = F.mse_loss(x_ADT, self.gcn.reconstruct2(sim_z))
                l_dist = F.mse_loss(x_ADT, self.gcn.reconstruct2(dist_z))
                recon_total = l_rec + l_sim + l_dist
            elif self.variant == 'no_joint_decoder':
                l_rec = torch.tensor(0.0, device=x_RNA.device)
                l_sim = F.mse_loss(x_RNA, self.gcn.reconstruct(sim_z))
                l_dist = F.mse_loss(x_RNA, self.gcn.reconstruct(dist_z))
                l_adt = F.mse_loss(x_ADT, self.gcn.reconstruct2(pro))
                recon_total = l_sim + l_dist + l_adt
            else:
                l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct3(fused_pro))
                l_sim = F.mse_loss(x_RNA, self.gcn.reconstruct(sim_z))
                l_dist = F.mse_loss(x_RNA, self.gcn.reconstruct(dist_z))
                l_adt = F.mse_loss(x_ADT, self.gcn.reconstruct2(pro))
                recon_total = l_rec + l_sim + l_dist + l_adt
        else:
            recon_total = torch.tensor(0.0, device=x_RNA.device)
            l_rec = torch.tensor(0.0, device=x_RNA.device)

        l_spatial = self.spatial_regularization_loss(fused_z, dist_edge_index=self.gcn_input.dist_edge_index,
                                                     dist_edge_weight=self.gcn_input.dist_edge_weight)

        reg_loss = self.compute_regularization_loss()
        total_loss = self.beta * recon_total + self.gamma * l_spatial + self.delta * reg_loss

        return total_loss, l_rec

# ---------------------------------------------------------------------------
# Evaluation & Training Loop (Exact match with Arise-sill-ablation-site.py)
# ---------------------------------------------------------------------------

def evaluate_model(model, data):
    model.eval()
    with torch.no_grad():
        use_knn = model.variant in ['no_common_graph', 'other_modality_only']
        common_edge_idx = data.adt_knn_edge_index if use_knn else data.common_edge_index
        common_edge_wt = data.adt_knn_edge_weight if use_knn else data.common_edge_weight
        sim_z, dist_z, fused_z, fused_pro, pro = model(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            common_edge_idx, common_edge_wt
        )
    return fused_pro.cpu().numpy(), sim_z.cpu().numpy(), dist_z.cpu().numpy()

def cluster_embeddings(embeddings, num_clusters):
    kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=42)
    return kmeans.fit_predict(embeddings)

def evaluate_model_performance(predicted_labels, true_labels):
    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    return ari, nmi

def set_seed(seed=2024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def train_model(model, data, args, true_labels):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()

    combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
    best_sil = -1
    best_embeddings = None
    best_labels = None
    best_epoch = -1
    sil_scores = []

    last_embeddings = None
    last_labels = None

    for epoch in range(args.epochs):
        optimizer.zero_grad()

        use_knn = model.variant in ['no_common_graph', 'other_modality_only']
        common_edge_idx = data.adt_knn_edge_index if use_knn else data.common_edge_index
        common_edge_wt = data.adt_knn_edge_weight if use_knn else data.common_edge_weight

        sim_z, dist_z, fused_z, fused_pro, pro = model(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            common_edge_idx, common_edge_wt
        )

        model.gcn_input = data

        loss, l_rec = model.compute_losses(
            data.x_RNA, data.x_ADT,
            sim_z, dist_z, fused_z, fused_pro, combined_raw, pro
        )

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d}/{args.epochs}, Total Loss: {loss.item():.4f}, Recon Loss: {l_rec.item():.4f}")

        # Unsupervised Silhouette Checkpoint Selection at every epoch
        embeddings, _, _ = evaluate_model(model, data)
        predicted_labels = cluster_embeddings(embeddings, args.num_clusters)
        sil = silhouette_score(embeddings, predicted_labels)
        sil_scores.append(sil)

        last_embeddings = embeddings
        last_labels = predicted_labels

        if sil > best_sil:
            best_sil = sil
            best_embeddings = embeddings.copy()
            best_labels = predicted_labels.copy()
            best_epoch = epoch + 1

    # If variant is fixed_last_epoch, evaluate on the final epoch 350 output
    if model.variant == 'fixed_last_epoch':
        final_embeddings = last_embeddings
        final_labels = last_labels
        final_epoch = args.epochs
    else:
        final_embeddings = best_embeddings
        final_labels = best_labels
        final_epoch = best_epoch

    ari, nmi = evaluate_model_performance(final_labels, true_labels)
    return model, final_embeddings, final_labels, final_epoch, sil_scores

# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------

DATASETS = [
    ("10x_human_lymph_node_A1", "https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC"),
    ("10x_human_lymph_node_D1", "https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz"),
    ("Mouse_Brain_E11_S1", "https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo"),
    ("Mouse_Brain_E13_S1", "https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud"),
    ("Mouse_Brain_E15_S1", "https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD"),
    ("Mouse_Brain_E18_S1", "https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB"),
]

DEFAULT_SEEDS = [42, 1234, 2024]
ALL_VARIANTS = [
    # Core Architecture & Losses
    'full',
    'no_spatial_loss',
    'no_recon_loss',
    'no_reg_loss',
    'mlp_only',
    'sim_graph_only',
    'dist_graph_only',
    'no_common_graph',
    'rna_only',
    'no_learned_fusion',
    # High-Impact Extensions (A to E)
    'other_modality_only',
    'no_joint_decoder',
    'gat_conv',
    'graphsage_conv',
    'k_sparse',
    'k_dense',
    'fixed_last_epoch'
]

def main():
    parser = argparse.ArgumentParser(description="ARISE Leave-One-Out Ablation Study Runner")
    parser.add_argument('--variant', type=str, default='all', choices=['all'] + ALL_VARIANTS, help="Ablation variant to execute")
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS, help="Random seeds (default: 42 1234 2024)")
    parser.add_argument('--datasets', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5], help="Dataset indices to run (0-5)")
    parser.add_argument('--hidden_dim', type=int, default=512, help="GCN hidden dimension (default: 512)")
    parser.add_argument('--out_dim', type=int, default=64, help="Embedding dimension (default: 64)")
    parser.add_argument('--beta', type=float, default=25.0, help="Reconstruction loss weight (default: 25)")
    parser.add_argument('--gamma', type=float, default=10.0, help="Spatial loss weight (default: 10)")
    parser.add_argument('--delta', type=float, default=1.0, help="Regularization loss weight (default: 1)")
    parser.add_argument('--dropout', type=float, default=0.0, help="Dropout rate (default: 0)")
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument('--epochs', type=int, default=350, help="Training epochs (default: 350)")
    parser.add_argument('--output_dir', type=str, default='results_ablation', help="Directory to save ablation outputs")
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.device = device
    print(f"Using compute device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("data", exist_ok=True)

    variants_to_run = ALL_VARIANTS if args.variant == 'all' else [args.variant]

    for variant in variants_to_run:
        print("\n" + "="*80)
        print(f" RUNNING ABLATION VARIANT: {variant.upper()} ".center(80, "="))
        print("="*80)

        variant_results = []

        # Determine k-neighbors based on density variants
        k_neighbors = 15
        if variant == 'k_sparse':
            k_neighbors = 5
        elif variant == 'k_dense':
            k_neighbors = 30

        for ds_idx in args.datasets:
            dataset_name, folder_url = DATASETS[ds_idx]
            print(f"\n---> Dataset [{ds_idx+1}/6]: {dataset_name}")

            base = f"data/{dataset_name}"
            os.makedirs(base, exist_ok=True)
            rna_path = os.path.join(base, "adata_RNA.h5ad")

            if dataset_name.startswith("10x"):
                other_path = os.path.join(base, "adata_ADT.h5ad")
                annotation_path = os.path.join(base, "annotation.csv")
                gt_column = "manual-anno"
            else:
                other_path = os.path.join(base, "adata_ATAC.h5ad")
                annotation_path = os.path.join(base, "anno.csv")
                gt_column = "cluster"

            if not os.path.exists(rna_path) or not os.path.exists(other_path) or not os.path.exists(annotation_path):
                print(f"Downloading {dataset_name} files...")
                os.system(f'gdown --folder "{folder_url}" --output "{base}"')

            adata_omics1 = sc.read_h5ad(rna_path)
            adata_omics2 = sc.read_h5ad(other_path)
            adata_omics1.var_names_make_unique()
            adata_omics2.var_names_make_unique()

            anno_df = pd.read_csv(annotation_path, index_col=0)
            adata_omics1.obs['ground_truth'] = anno_df[gt_column]
            adata_omics2.obs['ground_truth'] = anno_df[gt_column]

            RNA_data, ADT_data = preprocess_universal(adata_omics1, adata_omics2, dataset_name)
            cell_positions = adata_omics1.obsm['spatial']

            graph_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device, num_neighbors=k_neighbors)
            n_clusters = adata_omics1.obs["ground_truth"].nunique()
            args.num_clusters = n_clusters

            for seed in args.seeds:
                set_seed(seed)
                t0 = time.time()

                model = Dual(
                    in_channels=RNA_data.shape[1],
                    hidden_channels=args.hidden_dim,
                    out_channels=args.out_dim,
                    q=ADT_data.shape[1],
                    num_clusters=n_clusters,
                    beta=args.beta,
                    gamma=args.gamma,
                    delta=args.delta,
                    dropout=args.dropout,
                    variant=variant
                ).to(device)

                model, embeddings, labels, best_epoch, _ = train_model(
                    model, graph_data, args, adata_omics1.obs['ground_truth']
                )
                elapsed = time.time() - t0

                y_true = adata_omics1.obs['ground_truth'].astype(str)
                y_pred = labels.astype(str)

                ari = adjusted_rand_score(y_true, y_pred)
                nmi = normalized_mutual_info_score(y_true, y_pred)
                ami = adjusted_mutual_info_score(y_true, y_pred)
                sil = silhouette_score(embeddings, labels)
                chi = calinski_harabasz_score(embeddings, labels)
                dbi = davies_bouldin_score(embeddings, labels)
                f1 = f1_score(y_true, y_pred, average='macro')

                res = {
                    'variant': variant,
                    'dataset': dataset_name,
                    'seed': seed,
                    'ARI': ari,
                    'NMI': nmi,
                    'AMI': ami,
                    'Silhouette': sil,
                    'CHI': chi,
                    'DBI': dbi,
                    'F1': f1,
                    'no_cluster': args.num_clusters,
                    'best_epoch': best_epoch,
                    'time_sec': round(elapsed, 2)
                }
                variant_results.append(res)
                print(f"   [Seed {seed:4d}] ARI: {ari:.4f} | NMI: {nmi:.4f} | Sil: {sil:.4f} | Best Epoch: {best_epoch:3d} ({elapsed:.1f}s)")

        df_variant = pd.DataFrame(variant_results)
        csv_path = os.path.join(args.output_dir, f"metrics_{variant}.csv")
        df_variant.to_csv(csv_path, index=False)
        print(f"\nSaved variant results to: {csv_path}")

if __name__ == '__main__':
    main()
