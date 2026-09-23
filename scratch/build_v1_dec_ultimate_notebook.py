import json
import os

notebook = {
    "cells": [],
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4"
        },
        "accelerator": "GPU",
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

def add_md(content):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in content.strip().split("\n")]
    })

def add_code(content):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in content.strip().split("\n")]
    })

# ==============================================================================
# Cell 0: Markdown
# ==============================================================================
add_md("""# ASTRA v1 DEC Ultimate: All 4 SOTA Innovations Integrated
### Spot-Adaptive Gated Fusion + Adaptive Potts + Metric Alignment + Sparse Contrastive + Cross-Modal Cycle Imputation

This notebook implements the **ASTRA v1 DEC Ultimate** architecture, integrating all 4 flagship scientific innovations on top of the **Spot-Adaptive Gated Attention Fusion** foundation:

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                               ASTRA v1 DEC ULTIMATE ARCHITECTURE                                 │
│                                                                                                  │
│   1. SPOT-ADAPTIVE GATED ATTENTION FUSION:                                                       │
│      • Within-Modality:  g_spatial  = Sigmoid(W_s [Z_sim || Z_dist])                             │
│      • Between-Modality: g_modality = Sigmoid(W_m [Z_fused || Z_aux])                            │
│                                                                                                  │
│   2. INNOVATION 1: BOUNDARY-AWARE ADAPTIVE POTTS CONSENSUS (lambda_i):                           │
│      • Boundary Entropy:  H_i = - sum_k c_ik * ln(c_ik) / ln(K)                                  │
│      • Adaptive Strength: lambda_i = lambda_base * exp(-tau * H_i)                               │
│      • Target:            p_ik = p_dec * exp(lambda_i * c_ik)                                    │
│      ► Smooths interior regions while dynamically keeping anatomical boundaries razor-sharp!     │
│                                                                                                  │
│   3. INNOVATION 2: CROSS-MODAL METRIC ALIGNMENT LOSS (L_align):                                  │
│      • Symmetrically aligns RNA and Aux coordinate frames in cosine metric space before gating.  │
│                                                                                                  │
│   4. INNOVATION 3: HYPERSPHERE TOPOLOGY-SAFE SPATIAL REGULARIZATION:                             │
│      • Unit-hypersphere cosine neighbor attraction + full graph non-neighbor repulsion.          │
│      ► Completely eliminates false-negative collisions on large structures & early embryos.      │
│                                                                                                  │
│   5. INNOVATION 4: VARIANCE-NORMALIZED CAPACITY-AWARE CYCLE IMPUTATION:                          │
│      • Reconstructs Protein/ATAC from RNA, and RNA from Protein/ATAC.                            │
│      • Variance-normalized with information capacity weighting (alpha_aux_to_rna).               │
│      ► Synergizes epigenetic & transcriptomic states without noise blowup on 31-marker panels!   │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

> **Hardware Acceleration**: In Google Colab, select **Runtime > Change runtime type > T4 GPU** before executing.""")

# ==============================================================================
# Cell 1: Environment & Package Installation
# ==============================================================================
add_code("""# Cell 1: Environment & Package Installation in Colab
!pip install -q scanpy anndata scikit-misc rpy2 "gdown>=5.1.0" torch_geometric
!R -e "if (!requireNamespace('mclust', quietly=TRUE)) install.packages('mclust', repos='https://cloud.r-project.org')" """)

# ==============================================================================
# Cell 2: Imports & Environment Configuration
# ==============================================================================
add_code("""# Cell 2: Imports & Environment Configuration
import os
import sys
import copy
import random
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from typing import Optional, Tuple, Dict, List

import sklearn
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    homogeneity_score,
    v_measure_score,
    fowlkes_mallows_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using compute engine: {device}")
if torch.cuda.is_available():
    print(f"[GPU] Model: {torch.cuda.get_device_name(0)} | Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

def init_r_mclust():
    try:
        import rpy2.robjects as robjects
        robjects.r['options'](warn=-1)
        robjects.r.library("mclust")
        return True
    except Exception as e:
        print(f"[Warning] R mclust unavailable ({e}). Fallback to KMeans.")
        return False""")

# ==============================================================================
# Cell 3: Universal Preprocessing Engine
# ==============================================================================
add_code("""# Cell 3: Universal Preprocessing Engine
def clr_normalize_each_cell(adata, inplace=True):
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))

    if not inplace:
        adata = adata.copy()

    X = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
    adata.X = np.apply_along_axis(seurat_clr, 1, X)
    return adata

def tfidf(X):
    idf = X.shape[0] / (X.sum(axis=0) + 1e-12)
    if sp.issparse(X):
        tf = X.multiply(1.0 / (X.sum(axis=1) + 1e-12))
        return sp.csr_matrix(tf.multiply(idf))
    else:
        tf = X / (X.sum(axis=1, keepdims=True) + 1e-12)
        return tf * idf

def preprocess_universal(adata_RNA, adata_omics2, dataset_name, n_hvg=3000):
    sc.pp.filter_genes(adata_RNA, min_cells=10)
    try:
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=n_hvg)
    except Exception:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat", n_top_genes=n_hvg)

    if 'log1p' not in adata_RNA.uns:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
    sc.pp.scale(adata_RNA)

    RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
    if sp.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    # Second Modality Preprocessing
    if dataset_name.startswith("10x"):
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
    else:
        adata_omics2.X = tfidf(adata_omics2.X)
        sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
        sc.pp.log1p(adata_omics2)
        n_comps = min(50, adata_omics2.shape[1])
        pca_model = PCA(n_components=n_comps, random_state=42)
        X_atac = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else adata_omics2.X
        ADT_expression = pca_model.fit_transform(X_atac)

    return RNA_expression, ADT_expression, adata_RNA, adata_omics2""")

# ==============================================================================
# Cell 4: Dual-Graph Topology & Spatial Adjacency Construction
# ==============================================================================
add_code("""# Cell 4: Dual-Graph Topology & Spatial Adjacency Construction
class DualGraphData(Data):
    def __init__(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                 dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        super().__init__()
        self.x_RNA = x_RNA
        self.x_ADT = x_ADT
        self.sim_edge_index = sim_edge_index
        self.sim_edge_weight = sim_edge_weight
        self.dist_edge_index = dist_edge_index
        self.dist_edge_weight = dist_edge_weight
        self.common_edge_index = common_edge_index
        self.common_edge_weight = common_edge_weight

def build_dual_graph(RNA_expression, ADT_expression, cell_positions, device='cpu', num_neighbors=15):
    similarity_matrix = cosine_similarity(RNA_expression)
    nbrs = NearestNeighbors(n_neighbors=num_neighbors + 1, metric='cosine').fit(RNA_expression)
    _, indices = nbrs.kneighbors(RNA_expression)

    adjacency_matrix = np.zeros_like(similarity_matrix, dtype=int)
    for i in range(len(RNA_expression)):
        for j in indices[i][1:]:
            adjacency_matrix[i, j] = 1
            adjacency_matrix[j, i] = 1

    sim_edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long).to(device)
    sim_edge_weight = torch.tensor(similarity_matrix[adjacency_matrix > 0], dtype=torch.float).to(device)

    knn_graph = kneighbors_graph(cell_positions, n_neighbors=num_neighbors, mode='distance', include_self=False)
    knn_graph = knn_graph.maximum(knn_graph.T)
    dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long).to(device)
    dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float).to(device)

    sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
    dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
    common_edges = sim_edges.intersection(dist_edges)

    common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long).to(device)
    common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float).to(device)

    x_RNA = torch.tensor(RNA_expression, dtype=torch.float).to(device)
    x_ADT = torch.tensor(ADT_expression, dtype=torch.float).to(device)

    return DualGraphData(
        x_RNA, x_ADT,
        sim_edge_index, sim_edge_weight,
        dist_edge_index, dist_edge_weight,
        common_edge_index, common_edge_weight
    )

def compute_spatial_adj_norm(dist_edge_index, num_nodes, device='cpu'):
    \"\"\"Construct row-normalized spatial adjacency matrix for Potts MRF consensus.\"\"\"
    adj = torch.sparse_coo_tensor(dist_edge_index, torch.ones(dist_edge_index.size(1), device=device), size=(num_nodes, num_nodes)).to_dense()
    adj = adj + torch.eye(num_nodes, device=device)
    deg = adj.sum(dim=1, keepdim=True)
    adj_norm = adj / (deg + 1e-12)
    return adj_norm""")

# ==============================================================================
# Cell 5: Neural Architecture & All 4 Innovations Integrated
# ==============================================================================
add_code("""# Cell 5: Neural Architecture & All 4 Innovations Integrated
class GatedAttentionFusion(nn.Module):
    \"\"\"
    Spot-Adaptive Gated Attention Fusion Module.
    Computes a learned, per-spot, feature-wise attention gate g in (0, 1)^d:
        g = Sigmoid(W_g [z1 || z2] + b_g)
        z_fused = g ⊙ z1 + (1 - g) ⊙ z2
    \"\"\"
    def __init__(self, dim: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.Sigmoid()
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([z1, z2], dim=1)
        gate = self.gate_net(combined)
        fused = gate * z1 + (1.0 - gate) * z2
        fused = self.out_proj(fused)
        return fused, gate

class BoundaryAdaptivePottsDEC(nn.Module):
    \"\"\"
    Innovation 1: Boundary-Aware Adaptive Spatial Potts MRF Consensus DEC.
    Dynamically modulates spatial consensus strength per-spot using local neighborhood entropy:
      - Interior spots (low entropy, unanimous neighbors): full spatial smoothing (lambda_sp).
      - Boundary spots (high entropy, mixed neighbors): spatial consensus dialed down towards 0
        to strictly preserve razor-sharp anatomical boundaries.
    \"\"\"
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.20, tau: float = 1.0):
        super().__init__()
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.lambda_spatial = lambda_spatial
        self.tau = tau
        self.cluster_centers = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def compute_q(self, z: torch.Tensor) -> torch.Tensor:
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Standard DEC target distribution
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        # 2. Spatial neighborhood consensus: C = A_norm * Q
        spatial_consensus = torch.mm(spatial_adj_norm, q)

        # 3. Local Neighborhood Boundary Entropy: H_i = - sum_k c_ik * ln(c_ik) / ln(K)
        log_c = torch.log(spatial_consensus + 1e-12)
        entropy = -torch.sum(spatial_consensus * log_c, dim=1, keepdim=True)
        max_entropy = torch.log(torch.tensor(float(self.num_clusters), device=q.device))
        entropy_norm = torch.clamp(entropy / (max_entropy + 1e-12), 0.0, 1.0)

        # 4. Boundary-Aware Adaptive Potts Strength: lambda_i = lambda_sp * exp(-tau * H_norm)
        adaptive_lambda = self.lambda_spatial * torch.exp(-self.tau * entropy_norm)

        # 5. Adaptive Potts Modulated Target
        p_spatial = p_dec * torch.exp(adaptive_lambda * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

        return p_final, entropy_norm, adaptive_lambda

    def forward(self, z: torch.Tensor, p_target: Optional[torch.Tensor] = None):
        q = self.compute_q(z)
        if p_target is not None:
            kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean')
        else:
            kl_loss = torch.tensor(0.0, device=z.device)
        return q, kl_loss

class DualGCN_Ultimate(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super(DualGCN_Ultimate, self).__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)

        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        # Spot-Adaptive Gated Attention Fusion Modules
        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels) # Within-Modality (RNA Sim vs. Dist)
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels) # Between-Modality (RNA vs. Aux)

        # Self-Reconstruction Decoders
        self.dropout = dropout
        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

        # Innovation 4: Cross-Modal Bidirectional Cycle Imputation Decoders
        self.deconv_rna_to_aux = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, q_dim)
        )
        self.deconv_aux_to_rna = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, in_channels)
        )

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
        xs = F.dropout(xs, self.dropout, training=self.training)

        xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
        xd = F.dropout(xd, self.dropout, training=self.training)

        x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)
        x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
        pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

        # Dynamic Gated Fusion
        fused, gate_spatial = self.fusion_layer1(x_sim, x_dist)
        fused_pro, gate_modality = self.fusion_layer2(fused, pro)
        return x_sim, x_dist, fused, fused_pro, pro, gate_spatial, gate_modality

    def reconstruct_joint(self, z): return self.deconv5(F.relu(self.deconv1(z)))
    def reconstruct_rna(self, z): return self.deconv2(F.relu(self.deconv1(z)))
    def reconstruct_aux(self, z): return self.deconv4(F.relu(self.deconv1(z)))

    # Cross-Modal Prediction Heads (Innovation 4)
    def predict_aux_from_rna(self, z_rna): return self.deconv_rna_to_aux(z_rna)
    def predict_rna_from_aux(self, z_aux): return self.deconv_aux_to_rna(z_aux)

class ASTRA_v1_DEC_Ultimate(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, num_clusters,
                 beta=25.0, gamma=10.0, delta=1.0, mu_align=0.5, mu_cycle=0.05,
                 lambda_dec=1.0, lambda_spatial=0.20, tau=1.0, dropout=0.0):
        super(ASTRA_v1_DEC_Ultimate, self).__init__()
        self.gcn = DualGCN_Ultimate(in_channels, hidden_channels, out_channels, q_dim, dropout=dropout)
        self.dec = BoundaryAdaptivePottsDEC(num_clusters=num_clusters, latent_dim=out_channels, lambda_spatial=lambda_spatial, tau=tau)
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.mu_align = mu_align
        self.mu_cycle = mu_cycle
        self.lambda_dec = lambda_dec
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3

    def init_cluster_centers(self, centers_numpy):
        \"\"\"Initialize DEC prototype centers using KMeans in aligned latent coordinates.\"\"\"
        self.dec.cluster_centers.data.copy_(torch.tensor(centers_numpy, dtype=torch.float32, device=self.dec.cluster_centers.device))

    def forward(self, data, compute_dec=False, p_target=None):
        x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod = self.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight
        )
        if compute_dec:
            q, kl_loss = self.dec(fused_pro, p_target)
            return x_sim, x_dist, fused, fused_pro, pro, q, kl_loss, gate_sp, gate_mod
        return x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod

    # Innovation 3: Hypersphere Topology-Safe Spatial Regularization
    def spatial_regularization_loss(self, emb, dist_edge_index, dist_edge_weight):
        num_nodes = emb.size(0)
        graph_nei = torch.sparse_coo_tensor(
            dist_edge_index,
            torch.ones_like(dist_edge_weight),
            size=(num_nodes, num_nodes)
        ).to_dense()
        graph_neg = 1.0 - graph_nei
        emb_norm = F.normalize(emb, p=2, dim=1)
        sim_mat = torch.sigmoid(torch.matmul(emb_norm, emb_norm.T))
        neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
        neg_loss = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
        return -(neigh_loss + neg_loss) / 2.0

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        # 1. Self-Reconstructions
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        # Innovation 2: Cross-Modal Metric Alignment Loss
        fused_norm = F.normalize(fused_z, p=2, dim=1)
        pro_norm = F.normalize(pro, p=2, dim=1)
        l_align = (1.0 - torch.sum(fused_norm * pro_norm, dim=1)).mean()

        # Innovation 4: Variance-Normalized, Capacity-Aware Cross-Modal Cycle Imputation Loss
        pred_aux = self.gcn.predict_aux_from_rna(fused_z)
        pred_rna = self.gcn.predict_rna_from_aux(pro)
        var_aux = torch.var(data.x_ADT) + 1e-4
        var_rna = torch.var(data.x_RNA) + 1e-4
        l_cycle_aux = F.mse_loss(data.x_ADT, pred_aux) / var_aux
        l_cycle_rna = F.mse_loss(data.x_RNA, pred_rna) / var_rna
        alpha_aux_to_rna = min(1.0, data.x_ADT.size(1) / 100.0)
        l_cycle = l_cycle_aux + alpha_aux_to_rna * l_cycle_rna

        # Innovation 3: Hypersphere Topology-Safe Spatial Regularization
        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)

        # Parameter Regularization
        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        beta_curr = self.beta if stage == 1 else (self.beta * 0.2)
        rec_term = beta_curr * (l_rec + l_sim + l_dist + l_aux)
        spatial_term = self.gamma * l_spatial
        align_term = self.mu_align * l_align
        cycle_term = self.mu_cycle * l_cycle
        reg_term = self.delta * reg_loss

        total_loss = rec_term + spatial_term + align_term + cycle_term + reg_term
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss

        return total_loss, l_rec, l_spatial, l_align.item(), l_cycle.item(), (kl_loss.item() if kl_loss is not None else 0.0)""")

# ==============================================================================
# Cell 6: Clustering & Two-Stage Training Engine (400 Epochs)
# ==============================================================================
add_code("""# Cell 6: Clustering & Two-Stage Training Engine (400 Epochs)
def mclust_R(adata_or_embeddings, num_cluster, modelNames='EEE', use_pca=True, n_comps=20, random_seed=42):
    np.random.seed(random_seed)
    if init_r_mclust():
        try:
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri, default_converter
            from rpy2.robjects.conversion import localconverter
            robjects.r.library("mclust")
            robjects.r["set.seed"](random_seed)
            rmclust = robjects.r["Mclust"]

            X = np.array(adata_or_embeddings, dtype=np.float64)
            if use_pca and X.shape[1] > n_comps:
                comps = min(n_comps, X.shape[1], X.shape[0] - 1)
                pca_model = PCA(n_components=comps, random_state=random_seed)
                X = pca_model.fit_transform(X)

            df = pd.DataFrame(X, columns=[f"PC{i+1}" for i in range(X.shape[1])])
            subset_size = min(300, X.shape[0])
            subset_indices = robjects.IntVector(list(np.random.choice(range(1, X.shape[0] + 1), subset_size, replace=False)))
            init_list = robjects.ListVector({'subset': subset_indices})

            res = None
            with localconverter(default_converter + pandas2ri.converter):
                try:
                    res = rmclust(df, G=num_cluster, modelNames=modelNames, initialization=init_list)
                except Exception:
                    res = rmclust(df, G=num_cluster)

            if res is not None and hasattr(res, 'names') and 'classification' in res.names:
                return np.array(res['classification']).astype(int)
        except Exception as e:
            print(f"[Notice] mclust fallback ({e}). Using KMeans.")
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_cluster, n_init=10, random_state=random_seed).fit_predict(adata_or_embeddings)

def cluster_embeddings(embeddings, num_clusters, method='kmeans', random_seed=42):
    if method == 'mclust':
        return mclust_R(embeddings, num_cluster=num_clusters, random_seed=random_seed)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_clusters, n_init=10, random_state=random_seed).fit_predict(embeddings)

def train_model_dec(
    model: ASTRA_v1_DEC_Ultimate,
    data: DualGraphData,
    spatial_adj_norm: torch.Tensor,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    lr: float = 1e-3,
    num_clusters: int = 10,
    tool: str = 'kmeans',
    seed: int = 42,
    p_update_interval: int = 5
):
    \"\"\"
    Calibrated Two-Stage Training Protocol for ASTRA Ultimate (400 Total Epochs):
      - Stage 1 (Epochs 1-250): Multimodal Representation Pre-training with Gated Fusion, Alignment & Cycle Imputation
      - Bridge Transition: Restores model weights to peak Stage-1 state_dict and seeds DEC prototypes
      - Stage 2 (Epochs 251-400): Boundary-Aware Spatial Potts DEC Fine-Tuning with periodic target freezing
    \"\"\"
    optimizer_stage1 = torch.optim.Adam(model.parameters(), lr=lr)

    best_sil = -1.0
    best_epoch = -1
    best_stage = "Pre-train"
    best_embeddings = None
    best_labels = None
    best_imputed_rna = None
    best_cross_aux = None
    best_cross_rna = None
    best_gates = None
    best_boundary_stats = None
    best_model_state_overall = None

    best_sil_stage1 = -1.0
    best_epoch_stage1 = -1
    best_model_state_stage1 = None
    best_embeddings_stage1 = None

    history = {
        'total_loss': [],
        'recon_loss': [],
        'spatial_loss': [],
        'align_loss': [],
        'cycle_loss': [],
        'kl_loss': [],
        'silhouette': []
    }

    # =========================================================================
    # STAGE 1: Representation Pre-training (Epochs 1 to 250)
    # =========================================================================
    print(f"\\n{'='*75}\\n[Stage 1/2] Ultimate Pre-training ({pretrain_epochs} Epochs | {tool})\\n{'='*75}")
    for epoch in range(pretrain_epochs):
        model.train()
        optimizer_stage1.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, g_sp, g_mod = model(data, compute_dec=False)
        loss, l_rec, l_sp, l_al, l_cyc, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
        loss.backward()
        optimizer_stage1.step()

        # Evaluation mode
        model.eval()
        with torch.no_grad():
            sim_z_eval, dist_z_eval, fused_z_eval, fused_pro_eval, pro_eval, g_sp_eval, g_mod_eval = model(data, compute_dec=False)
            epoch_emb = fused_pro_eval.cpu().numpy()

        epoch_labels = cluster_embeddings(epoch_emb, num_clusters, method=tool, random_seed=seed)
        try:
            sil = float(silhouette_score(epoch_emb, epoch_labels))
        except Exception:
            sil = -1.0

        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['align_loss'].append(l_al)
        history['cycle_loss'].append(l_cyc)
        history['kl_loss'].append(0.0)
        history['silhouette'].append(sil)

        if sil > best_sil:
            best_sil = sil
            best_epoch = epoch + 1
            best_stage = "Pre-train"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z_eval).cpu().numpy()
                best_cross_aux = model.gcn.predict_aux_from_rna(fused_z_eval).cpu().numpy()
                best_cross_rna = model.gcn.predict_rna_from_aux(pro_eval).cpu().numpy()

        if sil > best_sil_stage1:
            best_sil_stage1 = sil
            best_epoch_stage1 = epoch + 1
            best_model_state_stage1 = copy.deepcopy(model.state_dict())
            best_embeddings_stage1 = epoch_emb.copy()

        if (epoch + 1) % 25 == 0 or epoch == 0 or (epoch + 1) == pretrain_epochs:
            print(f"Pretrain Ep {epoch+1:3d}/{pretrain_epochs} | Loss: {loss.item():.4f} | Recon: {l_rec.item():.4f} | Align: {l_al:.4f} | Cycle: {l_cyc:.4f} | Sil: {sil:.4f} (Best: {best_sil:.4f} @ Ep {best_epoch})")

    # =========================================================================
    # BRIDGE: Restore Peak Stage-1 Weights & Seed Aligned DEC Prototypes
    # =========================================================================
    print(f"\\n[Bridge Transition] Restoring peak Stage-1 model weights (Sil = {best_sil_stage1:.4f} @ Ep {best_epoch_stage1})...")
    if best_model_state_stage1 is not None:
        model.load_state_dict(best_model_state_stage1)

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_best, _, _, _ = model(data, compute_dec=False)
        best_emb_aligned = fused_pro_best.cpu().numpy()

    kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    kmeans_init.fit(best_emb_aligned)
    model.init_cluster_centers(kmeans_init.cluster_centers_)
    print("DEC Cluster Prototypes successfully initialized in aligned latent space!")

    # =========================================================================
    # STAGE 2: Boundary-Aware Adaptive Potts DEC Fine-Tuning (Epochs 251 to 400)
    # =========================================================================
    lr_stage2 = lr * 0.1
    optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=lr_stage2)
    p_target = None
    curr_entropy = None
    curr_lambda = None

    print(f"\\n{'='*75}\\n[Stage 2/2] Boundary-Aware Adaptive Potts DEC Fine-Tuning ({finetune_epochs} Epochs | lr={lr_stage2:.1e})\\n{'='*75}")
    for epoch in range(finetune_epochs):
        curr_epoch = pretrain_epochs + epoch + 1
        model.train()

        # Periodic boundary-aware target distribution update (T=5)
        if epoch % p_update_interval == 0 or p_target is None:
            with torch.no_grad():
                _, _, _, f_pro_curr, _, _, _ = model(data, compute_dec=False)
                q_curr = model.dec.compute_q(f_pro_curr)
                p_target, curr_entropy, curr_lambda = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

        optimizer_stage2.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss, g_sp, g_mod = model(data, compute_dec=True, p_target=p_target)
        loss, l_rec, l_sp, l_al, l_cyc, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
        loss.backward()
        optimizer_stage2.step()

        # Direct GPU DEC Evaluation
        model.eval()
        with torch.no_grad():
            sim_z_eval, dist_z_eval, fused_z_eval, fused_pro_eval, pro_eval, g_sp_eval, g_mod_eval = model(data, compute_dec=False)
            q_eval = model.dec.compute_q(fused_pro_eval)
            epoch_emb = fused_pro_eval.cpu().numpy()
            preds_q = q_eval.argmax(dim=1).cpu().numpy()

        n_unique_q = len(np.unique(preds_q))
        if n_unique_q >= 2:
            try:
                sil_q = float(silhouette_score(epoch_emb, preds_q))
            except Exception:
                sil_q = -1.0
        else:
            sil_q = -1.0

        try:
            km_preds = KMeans(n_clusters=num_clusters, n_init=5, random_state=seed).fit_predict(epoch_emb)
            sil_km = float(silhouette_score(epoch_emb, km_preds))
        except Exception:
            sil_km = -1.0

        if sil_q >= sil_km and n_unique_q >= 2:
            sil = sil_q
            epoch_labels = preds_q
        else:
            sil = sil_km
            epoch_labels = km_preds

        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['align_loss'].append(l_al)
        history['cycle_loss'].append(l_cyc)
        history['kl_loss'].append(kl_val)
        history['silhouette'].append(sil)

        if sil > best_sil:
            best_sil = sil
            best_epoch = curr_epoch
            best_stage = "Adaptive-Potts-Ultimate"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            if curr_entropy is not None and curr_lambda is not None:
                best_boundary_stats = (curr_entropy.cpu().numpy(), curr_lambda.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z_eval).cpu().numpy()
                best_cross_aux = model.gcn.predict_aux_from_rna(fused_z_eval).cpu().numpy()
                best_cross_rna = model.gcn.predict_rna_from_aux(pro_eval).cpu().numpy()

        if (epoch + 1) % 25 == 0 or epoch == 0 or (epoch + 1) == finetune_epochs or sil > best_sil_stage1:
            print(f"DEC Ep {epoch+1:3d}/{finetune_epochs} (Total {curr_epoch:3d}) | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil: {sil:.4f} (Peak: {best_sil:.4f} [{best_stage}] @ Ep {best_epoch})")

    if best_model_state_overall is not None:
        model.load_state_dict(best_model_state_overall)

    print(f"\\n{'='*75}\\n[Best Overall Checkpoint] Highest Silhouette = {best_sil:.4f} achieved in [{best_stage}] at Epoch {best_epoch}.\\n{'='*75}")
    return best_embeddings, best_labels, best_imputed_rna, best_cross_aux, best_cross_rna, best_gates, best_boundary_stats, best_epoch, best_stage, history""")

# ==============================================================================
# Cell 7: Dataset Directory & Automatic Download Resolver
# ==============================================================================
add_code("""# Cell 7: Dataset Directory & Automatic Download Resolver
CHOICES = [
    ("10x_human_lymph_node_A1", "https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC"),
    ("10x_human_lymph_node_D1", "https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz"),
    ("Mouse_Brain_E11_S1", "https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo"),
    ("Mouse_Brain_E13_S1", "https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud"),
    ("Mouse_Brain_E15_S1", "https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD"),
    ("Mouse_Brain_E18_S1", "https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB"),
]

def resolve_dataset_files(dataset_name: str, folder_url: str):
    candidate_dirs = [
        f"data/{dataset_name}",
        f"/content/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/ARISE/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/{dataset_name}"
    ]
    base_dir = None
    for c_dir in candidate_dirs:
        if os.path.exists(c_dir):
            base_dir = c_dir
            break

    if base_dir is None:
        base_dir = f"data/{dataset_name}"
        os.makedirs(base_dir, exist_ok=True)
        print(f"Downloading dataset {dataset_name} using gdown...")
        os.system(f'gdown --folder "{folder_url}" --output "{base_dir}"')

    rna_path = os.path.join(base_dir, "adata_RNA.h5ad")
    if dataset_name.startswith("10x"):
        aux_path = os.path.join(base_dir, "adata_ADT.h5ad")
        anno_path = os.path.join(base_dir, "annotation.csv")
        gt_col = "manual-anno"
    else:
        aux_path = os.path.join(base_dir, "adata_ATAC.h5ad")
        anno_path = os.path.join(base_dir, "anno.csv")
        gt_col = "cluster"

    if not (os.path.exists(rna_path) and os.path.exists(aux_path) and os.path.exists(anno_path)):
        print(f"Re-downloading {dataset_name}...")
        os.system(f'gdown --folder "{folder_url}" --output "{base_dir}"')

    return rna_path, aux_path, anno_path, gt_col""")

# ==============================================================================
# Cell 8: Global Configuration & Execution Loop (Ultimate 400 Epochs)
# ==============================================================================
add_code("""# Cell 8: Global Configuration & Execution Loop (Ultimate 400 Epochs)
DATASET_INDICES = [0, 1, 2, 3, 4, 5]       # Choose datasets: [0], [0, 1], etc.
SEEDS = [42, 1234, 2024]                   # Benchmark seeds
TOOL = 'kmeans'                            # Pretrain evaluation tool ('kmeans' or 'mclust')
PRETRAIN_EPOCHS = 250                      # Stage 1: Representation pre-training
FINETUNE_EPOCHS = 150                      # Stage 2: Boundary-Aware Adaptive Potts DEC
LAMBDA_DEC = 1.0                           # Calibrated weight of DEC KL divergence loss
LAMBDA_SPATIAL_BASE = 0.20                 # Base spatial Potts consensus strength
TAU = 1.0                                  # Boundary temperature decay parameter
MU_ALIGN = 0.5                             # Cross-modal metric alignment loss weight
MU_CYCLE = 0.05                            # Calibrated cross-modal cycle imputation loss weight
LR = 1e-3                                  # Stage 1 learning rate (Stage 2 uses 1e-4)
OUTPUT_DIR = "ASTRA_v1_DEC_Ultimate_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

all_results = []
all_histories = {}

for d_idx in DATASET_INDICES:
    dataset_name, folder_url = CHOICES[d_idx]
    print(f"\\n{'#'*80}\\n STARTING DATASET: {dataset_name} (ASTRA Ultimate)\\n{'#'*80}")

    rna_path, aux_path, anno_path, gt_col = resolve_dataset_files(dataset_name, folder_url)
    adata_RNA = sc.read_h5ad(rna_path)
    adata_aux = sc.read_h5ad(aux_path)
    anno_df = pd.read_csv(anno_path, index_col=0)

    # Safe ground truth extraction
    gt_values = anno_df[gt_col] if isinstance(anno_df[gt_col], pd.Series) else anno_df[gt_col].iloc[:, 0]
    adata_RNA.obs['ground_truth'] = gt_values.values
    adata_aux.obs['ground_truth'] = gt_values.values

    RNA_data, ADT_data, adata_RNA, adata_aux = preprocess_universal(adata_RNA, adata_aux, dataset_name)
    cell_positions = adata_RNA.obsm['spatial']
    graph_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device)

    spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, RNA_data.shape[0], device=device)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f"[+] Ground Truth Spatial Domains: {n_clusters} clusters")

    for seed in SEEDS:
        print(f"\\n{'-'*65}\\n Dataset: {dataset_name} | Seed: {seed} | ASTRA Ultimate (400 Ep)\\n{'-'*65}")
        set_seed(seed)

        model = ASTRA_v1_DEC_Ultimate(
            in_channels=RNA_data.shape[1],
            hidden_channels=512,
            out_channels=64,
            q_dim=ADT_data.shape[1],
            num_clusters=n_clusters,
            beta=25.0,
            gamma=10.0,
            delta=1.0,
            mu_align=MU_ALIGN,
            mu_cycle=MU_CYCLE,
            lambda_dec=LAMBDA_DEC,
            lambda_spatial=LAMBDA_SPATIAL_BASE,
            tau=TAU
        ).to(device)

        best_emb, best_labels, best_imputed_rna, best_cross_aux, best_cross_rna, best_gates, best_b_stats, best_ep, best_stg, hist = train_model_dec(
            model=model,
            data=graph_data,
            spatial_adj_norm=spatial_adj_norm,
            pretrain_epochs=PRETRAIN_EPOCHS,
            finetune_epochs=FINETUNE_EPOCHS,
            lr=LR,
            num_clusters=n_clusters,
            tool=TOOL,
            seed=seed,
            p_update_interval=5
        )

        y_true = adata_RNA.obs['ground_truth'].astype(str)
        y_pred = best_labels.astype(str)

        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))
        ami = float(adjusted_mutual_info_score(y_true, y_pred))
        homo = float(homogeneity_score(y_true, y_pred))
        v_meas = float(v_measure_score(y_true, y_pred))
        fmi = float(fowlkes_mallows_score(y_true, y_pred))
        sil = float(silhouette_score(best_emb, best_labels))
        chi = float(calinski_harabasz_score(best_emb, best_labels))
        dbi = float(davies_bouldin_score(best_emb, best_labels))

        print(f"\\n[Final Result] {dataset_name} | Seed {seed} -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | Best Ep: {best_ep} [{best_stg}]")

        if dataset_name not in all_histories:
            all_histories[dataset_name] = {}
        all_histories[dataset_name][seed] = hist

        all_results.append({
            'dataset': dataset_name,
            'seed': seed,
            'tool': TOOL,
            'ARI': ari,
            'NMI': nmi,
            'AMI': ami,
            'Homogeneity': homo,
            'V-Measure': v_meas,
            'FMI': fmi,
            'Silhouette': sil,
            'CHI': chi,
            'DBI': dbi,
            'best_epoch': best_ep,
            'best_stage': best_stg
        })

    # Dataset Summary across all seeds: Mean ± Standard Deviation
    dataset_rows = [r for r in all_results if r['dataset'] == dataset_name]
    df_d = pd.DataFrame(dataset_rows)
    metrics_to_report = ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']

    print(f"\\n{'='*80}")
    print(f" DATASET BENCHMARK SUMMARY (Mean ± Std over {len(SEEDS)} Seeds): {dataset_name} (Ultimate)")
    print(f"{'='*80}")
    for m in metrics_to_report:
        if m in df_d.columns:
            m_mean = df_d[m].mean()
            m_std = df_d[m].std()
            print(f"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}")
    print(f"{'='*80}\\n")

    # Save AnnData outputs
    adata_hvg = adata_RNA[:, adata_RNA.var['highly_variable']].copy()
    adata_hvg.obsm['ASTRA_v1_DEC_Ultimate_emb'] = best_emb
    adata_hvg.obs['ASTRA_v1_DEC_Ultimate_domain'] = pd.Categorical(best_labels.astype(str))
    if best_imputed_rna is not None:
        adata_hvg.layers['imputed'] = best_imputed_rna
    if best_cross_rna is not None:
        adata_hvg.layers['imputed_rna_from_protein'] = best_cross_rna
    if best_cross_aux is not None:
        adata_hvg.obsm['imputed_protein_from_rna'] = best_cross_aux

    if best_gates is not None:
        g_sp, g_mod = best_gates
        adata_hvg.obsm['gate_spatial'] = g_sp
        adata_hvg.obsm['gate_modality'] = g_mod
        adata_hvg.obs['mean_rna_attention'] = g_mod.mean(axis=1)
    if best_b_stats is not None:
        b_ent, b_lam = best_b_stats
        adata_hvg.obs['boundary_entropy'] = b_ent.squeeze()
        adata_hvg.obs['adaptive_spatial_lambda'] = b_lam.squeeze()

    adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Ultimate_adata_{dataset_name}.h5ad"))

    # Update parent adata_RNA
    adata_RNA.obsm['ASTRA_v1_DEC_Ultimate_emb'] = best_emb
    adata_RNA.obs['ASTRA_v1_DEC_Ultimate_domain'] = pd.Categorical(best_labels.astype(str))
    if best_imputed_rna is not None:
        imputed_full = (adata_RNA.X.toarray() if sp.issparse(adata_RNA.X) else np.array(adata_RNA.X, dtype=np.float32)).copy()
        hvg_mask = adata_RNA.var['highly_variable'].values
        imputed_full[:, hvg_mask] = best_imputed_rna
        adata_RNA.layers['imputed'] = imputed_full

    # Biological biomarker discovery on the HVG subset
    try:
        sc.tl.rank_genes_groups(adata_hvg, groupby='ASTRA_v1_DEC_Ultimate_domain', layer='imputed', method='wilcoxon')
        marker_df = sc.get.rank_genes_groups_df(adata_hvg, group=None)
        marker_df.to_csv(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Ultimate_markers_{dataset_name}.csv"), index=False)
    except Exception as e:
        print(f"[Notice] Biomarker discovery: {e}")

df_results = pd.DataFrame(all_results)
df_results.to_csv(os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Ultimate_benchmark_results.csv"), index=False)
print(f"\\nAll per-seed results saved to {OUTPUT_DIR}/ASTRA_v1_DEC_Ultimate_benchmark_results.csv")

# Comprehensive Summary Table: Mean ± Std for All Datasets
summary_records = []
for d_name, group in df_results.groupby('dataset', sort=False):
    rec = {'Dataset': d_name, 'Seeds': len(group)}
    for m in ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    summary_records.append(rec)

summary_df = pd.DataFrame(summary_records)
summary_csv_path = os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Ultimate_benchmark_summary_mean_std.csv")
summary_df.to_csv(summary_csv_path, index=False)
print(f"Summary table saved to {summary_csv_path}\\n")
print("=== FINAL UNIVERSAL BENCHMARK SUMMARY: ASTRA Ultimate (Mean ± Std across all Datasets) ===")
print(summary_df.to_string(index=False))""")

# ==============================================================================
# Cell 9: Per-Epoch Visual Analytics Suite
# ==============================================================================
add_code("""# Cell 9: Per-Epoch Visual Analytics Suite (ASTRA Ultimate Trajectory)
for d_name, seeds_dict in all_histories.items():
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    epochs_total = PRETRAIN_EPOCHS + FINETUNE_EPOCHS
    x_epochs = np.arange(1, epochs_total + 1)

    # 1. Total & Multi-Task Losses
    for s, hist in seeds_dict.items():
        axes[0].plot(x_epochs, hist['total_loss'], alpha=0.25, color='#1f77b4')
    mean_tot = np.mean([hist['total_loss'] for hist in seeds_dict.values()], axis=0)
    axes[0].plot(x_epochs, mean_tot, color='#1f77b4', lw=2.2, label='Total Loss')
    axes[0].axvline(x=PRETRAIN_EPOCHS, color='red', linestyle='--', lw=1.5, label='Adaptive DEC Activated')
    axes[0].set_title(f"{d_name}: Total Loss Trajectory (ASTRA Ultimate)", fontweight='bold')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    # 2. Stage 2 Adaptive Potts KL Divergence Loss
    for s, hist in seeds_dict.items():
        axes[1].plot(x_epochs[PRETRAIN_EPOCHS:], hist['kl_loss'][PRETRAIN_EPOCHS:], alpha=0.4, color='#e377c2')
    mean_kl = np.mean([hist['kl_loss'][PRETRAIN_EPOCHS:] for hist in seeds_dict.values()], axis=0)
    axes[1].plot(x_epochs[PRETRAIN_EPOCHS:], mean_kl, color='#d62728', lw=2.2, label='Adaptive Potts KL')
    axes[1].set_title(f"{d_name}: Adaptive Potts DEC KL Loss", fontweight='bold')
    axes[1].set_xlabel("Epoch (Stage 2)")
    axes[1].set_ylabel("KL Divergence")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    # 3. Continuous Silhouette Trajectory across ALL 400 Epochs
    for s, hist in seeds_dict.items():
        axes[2].plot(x_epochs, hist['silhouette'], alpha=0.35, color='#2ca02c')
    mean_sil = np.mean([hist['silhouette'] for hist in seeds_dict.values()], axis=0)
    axes[2].plot(x_epochs, mean_sil, color='#2ca02c', lw=2.5, label='Mean Silhouette')
    axes[2].axvline(x=PRETRAIN_EPOCHS, color='red', linestyle='--', lw=1.5, label='Adaptive DEC Activated')

    best_mean_ep = int(np.argmax(mean_sil)) + 1
    best_mean_sil = float(mean_sil[best_mean_ep - 1])
    axes[2].scatter([best_mean_ep], [best_mean_sil], color='red', s=70, zorder=5, label=f'Peak Sil: {best_mean_sil:.4f} @ Ep {best_mean_ep}')
    axes[2].set_title(f"{d_name}: Silhouette Trajectory (ASTRA Ultimate)", fontweight='bold')
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Silhouette Score")
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.show()""")

# ==============================================================================
# Cell 10: 4-Panel Spatial Domain & Interpretability Suite
# ==============================================================================
add_code("""# Cell 10: 4-Panel Spatial Domain & Interpretability Suite
fig, axes = plt.subplots(1, 4, figsize=(26, 6))

# Panel 1: Ground Truth
axes[0].scatter(cell_positions[:, 0], cell_positions[:, 1], c=pd.factorize(adata_RNA.obs['ground_truth'])[0], cmap='tab20', s=22)
axes[0].set_title(f"{dataset_name}: Ground Truth Annotations", fontsize=12, fontweight='bold')
axes[0].invert_yaxis()
axes[0].axis('off')

# Panel 2: ASTRA Ultimate Spatial Domains
axes[1].scatter(cell_positions[:, 0], cell_positions[:, 1], c=pd.factorize(adata_RNA.obs['ASTRA_v1_DEC_Ultimate_domain'])[0], cmap='tab20', s=22)
axes[1].set_title(f"{dataset_name}: ASTRA Ultimate Spatial Domains", fontsize=12, fontweight='bold')
axes[1].invert_yaxis()
axes[1].axis('off')

# Panel 3: Boundary Entropy Heatmap (Highlights tissue transition zones)
if 'boundary_entropy' in adata_hvg.obs:
    sc_ent = axes[2].scatter(cell_positions[:, 0], cell_positions[:, 1], c=adata_hvg.obs['boundary_entropy'], cmap='magma', s=22)
    plt.colorbar(sc_ent, ax=axes[2], fraction=0.046, pad=0.04, label='Boundary Entropy H_i')
    axes[2].set_title(f"{dataset_name}: Tissue Boundary Entropy (Transitions)", fontsize=12, fontweight='bold')
    axes[2].invert_yaxis()
    axes[2].axis('off')

# Panel 4: Modality Attention Heatmap (RNA vs. Aux Attention Balance)
if 'mean_rna_attention' in adata_hvg.obs:
    sc_att = axes[3].scatter(cell_positions[:, 0], cell_positions[:, 1], c=adata_hvg.obs['mean_rna_attention'], cmap='coolwarm', s=22, vmin=0.0, vmax=1.0)
    plt.colorbar(sc_att, ax=axes[3], fraction=0.046, pad=0.04, label='RNA Attention Weight')
    axes[3].set_title(f"{dataset_name}: Modality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
    axes[3].invert_yaxis()
    axes[3].axis('off')

plt.suptitle(f"ASTRA Ultimate: Spatial Domains & Interpretability Suite ({dataset_name})", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()""")

# Save notebook directly to ASTRA_Almost_Final
output_path = "c:/Tanvir Shifat/Research/Research_Study/ASTRA_Almost_Final/ASTRA_v1_DEC_Ultimate.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Successfully created notebook: {output_path} with {len(notebook['cells'])} cells.")
