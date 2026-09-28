import json
import os

OUTPUT_DIR = "c:/Tanvir Shifat/Research/Research_Study/ASTRA_Almost_Final"
os.makedirs(OUTPUT_DIR, exist_ok=True)
notebook_filename = "ASTRA_v1_DEC_GatedFusion_KendallGal.ipynb"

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
# Cell 0: Markdown Header
# ==============================================================================
desc_box = """┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│             ASTRA v1 DEC GATED FUSION WITH KENDALL & GAL UNCERTAINTY BALANCING                   │
│                                                                                                  │
│   1. SPOT-ADAPTIVE HIERARCHICAL GATED ATTENTION:                                                 │
│      • Within-Modality Gate (RNA Sim vs Dist):  g_spatial ∈ (0, 1)^64                           │
│      • Between-Modality Gate (RNA vs Aux):      g_modality ∈ (0, 1)^64                          │
│      ► Dynamically balances spatial smoothing vs transcriptomic identity per spot.               │
│                                                                                                  │
│   2. KENDALL & GAL HOMOSCEDASTIC MULTI-TASK UNCERTAINTY BALANCING (CVPR 2018):                   │
│      • Learnable Log-Variance Parameters: log_vars = Parameter(zeros(5))                         │
│      • Precision Weights: p_m = exp(-s_m) for m ∈ {0..4}                                         │
│      • 5 Multi-Task Objectives:                                                                  │
│        - Task 0: L_joint   (Joint Multimodal Reconstruction MSE)                                 │
│        - Task 1: L_rna     (RNA Unimodal Reconstruction MSE: L_sim + L_dist)                     │
│        - Task 2: L_aux     (Auxiliary Modality Reconstruction MSE)                               │
│        - Task 3: L_spatial (Spatial Graph Contrastive Neighborhood Regularization)               │
│        - Task 4: L_dec     (Spatial Potts Consensus DEC KL Divergence in Stage 2)                │
│      • Objective: L_total = sum_m [ 0.5 * exp(-s_m) * L_m + 0.5 * s_m ]                          │
│      ► Eliminates manual hyperparameter grid search; auto-balances loss scales dynamically!      │
│                                                                                                  │
│   3. CALIBRATED TWO-STAGE SPATIAL POTTS CONSENSUS DEC:                                           │
│      • Stage 1 (250 ep) Representation Pre-training + Bridge Checkpoint Restoration              │
│      • Stage 2 (150 ep) Potts DEC Fine-Tuning with Periodic Target Freezing (T=5)                │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘"""

add_md(f"""# ASTRA v1 DEC Gated Fusion with Kendall & Gal Uncertainty Balancing
### Spot-Adaptive Gated Attention & Multi-Task Homoscedastic Uncertainty Loss Weighting (CVPR 2018)

```
{desc_box}
```

> **Hardware Acceleration**: In Google Colab, select **Runtime > Change runtime type > T4 GPU** before executing.""")

# ==============================================================================
# Cell 1: Environment & Package Installation in Colab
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

print(f"[System] PyTorch Version: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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
    raw = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
    adata.X = np.apply_along_axis(seurat_clr, 1, raw)
    return adata

def tfidf(count_mat):
    tf = count_mat / (count_mat.sum(axis=1, keepdims=True) + 1e-12)
    idf = np.log(1.0 + count_mat.shape[0] / (count_mat.sum(axis=0, keepdims=True) + 1e-12))
    return tf * idf

def preprocess_universal(adata_RNA, adata_omics2, dataset_name, n_hvg=3000):
    adata_RNA = adata_RNA.copy()
    adata_omics2 = adata_omics2.copy()
    adata_RNA.var_names_make_unique()
    adata_omics2.var_names_make_unique()

    # Spatial coordinates extraction
    if 'spatial' not in adata_RNA.obsm:
        spatial_cols = [c for c in adata_RNA.obs.columns if c.lower() in ['x', 'y', 'imagecol', 'imagerow', 'spatial1', 'spatial2']]
        if len(spatial_cols) >= 2:
            adata_RNA.obsm['spatial'] = adata_RNA.obs[spatial_cols[:2]].values.astype(float)
        else:
            adata_RNA.obsm['spatial'] = np.random.randn(adata_RNA.shape[0], 2)
    adata_omics2.obsm['spatial'] = adata_RNA.obsm['spatial']

    # Transcriptomics Preprocessing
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

    # Auxiliary Modality Preprocessing
    if dataset_name.startswith("10x"):
        # ADT Protein Modality
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
    else:
        # ATAC Epigenomic Modality
        raw_mat = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
        adata_omics2.X = tfidf(raw_mat)
        sc.pp.normalize_total(adata_omics2, target_sum=1e4)
        sc.pp.log1p(adata_omics2)
        n_comps = min(50, adata_omics2.shape[1], adata_omics2.shape[0] - 1)
        pca_model = PCA(n_components=n_comps, random_state=42)
        X_atac = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else adata_omics2.X
        ADT_expression = pca_model.fit_transform(X_atac)

    assert RNA_expression.shape[0] == ADT_expression.shape[0], f"Mismatch: RNA has {RNA_expression.shape[0]} spots but Aux has {ADT_expression.shape[0]} spots!"
    return RNA_expression.astype(np.float32), ADT_expression.astype(np.float32), adata_RNA, adata_omics2""")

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
    adj = torch.sparse_coo_tensor(dist_edge_index, torch.ones(dist_edge_index.size(1), device=device), size=(num_nodes, num_nodes)).to_dense()
    adj = adj + torch.eye(num_nodes, device=device)
    deg = adj.sum(dim=1, keepdim=True)
    adj_norm = adj / (deg + 1e-12)
    return adj_norm""")

# ==============================================================================
# Cell 5: Neural Architecture with Kendall & Gal Uncertainty Balancing
# ==============================================================================
add_code("""# Cell 5: Neural Architecture with Kendall & Gal Uncertainty Balancing
class GatedAttentionFusion(nn.Module):
    \"\"\"Self-adaptive feature-wise attention gate between two modality embeddings.\"\"\"
    def __init__(self, dim: int):
        super().__init__()
        self.gate_fc = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        concat_h = torch.cat([h1, h2], dim=-1)
        gate = self.gate_fc(concat_h)
        fused = gate * h1 + (1.0 - gate) * h2
        return fused, gate

class SpatialPottsDEC(nn.Module):
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.15):
        super().__init__()
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.lambda_spatial = lambda_spatial
        self.cluster_centers = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def compute_q(self, z: torch.Tensor) -> torch.Tensor:
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)
        spatial_consensus = torch.mm(spatial_adj_norm, q)
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        return p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

    def forward(self, z: torch.Tensor, p_target: Optional[torch.Tensor] = None):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean') if p_target is not None else torch.tensor(0.0, device=z.device)
        return q, kl_loss

class DualGCN_Gated(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super().__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)

        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        # Dynamic Gated Fusion Modules
        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels) # RNA Sim vs Dist
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels) # RNA vs Aux

        self.dropout = dropout
        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
        xs = F.dropout(xs, self.dropout, training=self.training)

        xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
        xd = F.dropout(xd, self.dropout, training=self.training)

        x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)
        x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
        pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

        fused, gate_spatial = self.fusion_layer1(x_sim, x_dist)
        fused_pro, gate_modality = self.fusion_layer2(fused, pro)
        return x_sim, x_dist, fused, fused_pro, pro, gate_spatial, gate_modality

    def reconstruct_joint(self, z): return self.deconv5(F.relu(self.deconv1(z)))
    def reconstruct_rna(self, z): return self.deconv2(F.relu(self.deconv1(z)))
    def reconstruct_aux(self, z): return self.deconv4(F.relu(self.deconv1(z)))

class ASTRA_v1_DEC_Gated_KendallGal(nn.Module):
    \"\"\"
    ASTRA v1 DEC Gated Fusion with Kendall & Gal Homoscedastic Multi-Task Uncertainty Balancing:
      Task 0: Joint Multimodal Reconstruction (L_joint)
      Task 1: RNA Unimodal Reconstruction (L_sim + L_dist)
      Task 2: Auxiliary Modality Reconstruction (L_aux)
      Task 3: Spatial Graph Contrastive Regularization (L_spatial)
      Task 4: Spatial Potts Consensus DEC KL Loss (L_dec in Stage 2)
    \"\"\"
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, num_clusters,
                 delta=1.0, lambda_spatial=0.15, dropout=0.0):
        super().__init__()
        self.gcn = DualGCN_Gated(in_channels, hidden_channels, out_channels, q_dim, dropout=dropout)
        self.dec = SpatialPottsDEC(num_clusters=num_clusters, latent_dim=out_channels, lambda_spatial=lambda_spatial)
        self.delta = delta
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3

        # --- Kendall & Gal Homoscedastic Multi-Task Uncertainty Parameters (s_0..s_4) ---
        # Task losses: [L_joint, L_rna, L_aux, L_spatial, L_dec]
        self.log_vars = nn.Parameter(torch.zeros(5))

    def init_cluster_centers(self, centers_numpy):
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

    def cosine_similarity(self, emb):
        mat = torch.matmul(emb, emb.T)
        norm = torch.norm(emb, p=2, dim=1).reshape((emb.shape[0], 1))
        mat = torch.div(mat, torch.matmul(norm, norm.T) + 1e-12)
        mat = torch.where(torch.isnan(mat), torch.zeros_like(mat), mat)
        mat = mat - torch.diag_embed(torch.diag(mat))
        return mat

    def spatial_regularization_loss(self, emb, dist_edge_index, dist_edge_weight):
        num_nodes = emb.size(0)
        graph_nei = torch.sparse_coo_tensor(
            dist_edge_index,
            torch.ones_like(dist_edge_weight),
            size=(num_nodes, num_nodes)
        ).to_dense()
        graph_neg = 1.0 - graph_nei
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))
        neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
        neg_loss = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
        return -(neigh_loss + neg_loss) / 2.0

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        # 1. Individual Reconstruction Objectives
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_joint = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_rna = l_sim + l_dist
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        # 2. Spatial Regularization Objective
        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)

        # 3. Model Parameter Weight Decay
        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        # 4. Kendall & Gal Uncertainty Precision Weights: p_m = exp(-s_m)
        p0 = torch.exp(-self.log_vars[0])
        p1 = torch.exp(-self.log_vars[1])
        p2 = torch.exp(-self.log_vars[2])
        p3 = torch.exp(-self.log_vars[3])
        p4 = torch.exp(-self.log_vars[4])

        # Stage 1: 4 tasks active (Joint, RNA, Aux, Spatial)
        total_loss = (0.5 * p0 * l_joint + 0.5 * self.log_vars[0] +
                      0.5 * p1 * l_rna   + 0.5 * self.log_vars[1] +
                      0.5 * p2 * l_aux   + 0.5 * self.log_vars[2] +
                      0.5 * p3 * l_spatial + 0.5 * self.log_vars[3] +
                      self.delta * reg_loss)

        # Stage 2: 5th task added (Spatial Potts Consensus DEC KL Loss)
        kl_val = 0.0
        if stage == 2 and kl_loss is not None:
            kl_val = kl_loss.item()
            total_loss = total_loss + 0.5 * p4 * kl_loss + 0.5 * self.log_vars[4]

        return total_loss, l_joint.item(), l_rna.item(), l_aux.item(), l_spatial.item(), kl_val""")

# ==============================================================================
# Cell 6: Fast Training Engine (GPU DEC) + Dual-Engine Final Evaluation
# ==============================================================================
add_code("""# Cell 6: Fast Training Engine (GPU DEC) + Dual-Engine Final Evaluation
def mclust_R(adata_or_embeddings, num_cluster, modelNames='EEE', use_pca=True, n_comps=20, random_seed=42):
    np.random.seed(random_seed)
    if init_r_mclust():
        try:
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri, default_converter
            from rpy2.robjects.conversion import localconverter
            robjects.r.library("mclust")
            robjects.r["set.seed"](random_seed)
            rmclust = robjects.r['Mclust']

            X = np.array(adata_or_embeddings, dtype=np.float64)
            if use_pca and X.shape[1] > n_comps:
                comps = min(n_comps, X.shape[1], X.shape[0] - 1)
                pca_model = PCA(n_components=comps, random_state=random_seed)
                X = pca_model.fit_transform(X)

            df = pd.DataFrame(X, columns=[f\"PC{i+1}\" for i in range(X.shape[1])])
            N = df.shape[0]
            subset_size = min(2000, N)
            sub_indices = np.random.choice(N, size=subset_size, replace=False) + 1
            sub_indices_r = robjects.IntVector(sub_indices.tolist())
            init_list = robjects.r('list')(subset=sub_indices_r)

            with localconverter(default_converter + pandas2ri.converter):
                try:
                    res = rmclust(df, G=num_cluster, modelNames=modelNames, initialization=init_list)
                except Exception:
                    res = rmclust(df, G=num_cluster)

            if res is not None:
                if hasattr(res, 'names') and 'classification' in res.names:
                    return np.array(res.rx2('classification')).astype(int)
                elif hasattr(res, '__len__') and len(res) >= 2:
                    return np.array(res[-2]).astype(int)
        except Exception as e:
            print(f\"[Notice] mclust fallback ({e}). Using KMeans.\")
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_cluster, n_init=10, random_state=random_seed).fit_predict(adata_or_embeddings)

def train_model_dec(
    model: ASTRA_v1_DEC_Gated_KendallGal,
    data: DualGraphData,
    spatial_adj_norm: torch.Tensor,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    lr: float = 1e-3,
    num_clusters: int = 10,
    seed: int = 42,
    p_update_interval: int = 5
):
    optimizer_stage1 = torch.optim.Adam(model.parameters(), lr=lr)

    best_sil = -1.0
    best_epoch = -1
    best_stage = \"Pre-train\"
    best_embeddings = None
    best_labels = None
    best_imputed_rna = None
    best_gates = None
    best_model_state_overall = None

    best_sil_stage1 = -1.0
    best_epoch_stage1 = -1
    best_model_state_stage1 = None

    history = {
        'total_loss': [],
        'loss_joint': [],
        'loss_rna': [],
        'loss_aux': [],
        'loss_spatial': [],
        'loss_kl': [],
        'silhouette': [],
        'log_vars': []
    }

    # =========================================================================
    # STAGE 1: Representation Pre-training with Kendall & Gal Balancing
    # =========================================================================
    print(f\"\\n{'='*75}\\n[Stage 1/2] Gated Pre-training with Kendall & Gal Balancing ({pretrain_epochs} Epochs | GPU Accelerated)\\n{'='*75}\")
    for epoch in range(pretrain_epochs):
        model.train()
        optimizer_stage1.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, g_sp, g_mod = model(data, compute_dec=False)
        loss, l_j, l_r, l_a, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
        loss.backward()
        optimizer_stage1.step()

        model.eval()
        with torch.no_grad():
            sim_z_eval, dist_z_eval, fused_z_eval, fused_pro_eval, pro_eval, g_sp_eval, g_mod_eval = model(data, compute_dec=False)
            epoch_emb = fused_pro_eval.cpu().numpy()

        from sklearn.cluster import KMeans
        epoch_labels = KMeans(n_clusters=num_clusters, n_init=1, random_state=seed).fit_predict(epoch_emb)
        try:
            sil = float(silhouette_score(epoch_emb, epoch_labels))
        except Exception:
            sil = -1.0

        history['total_loss'].append(loss.item())
        history['loss_joint'].append(l_j)
        history['loss_rna'].append(l_r)
        history['loss_aux'].append(l_a)
        history['loss_spatial'].append(l_sp)
        history['loss_kl'].append(0.0)
        history['silhouette'].append(sil)
        history['log_vars'].append(model.log_vars.detach().cpu().numpy().tolist())

        if sil > best_sil:
            best_sil = sil
            best_epoch = epoch + 1
            best_stage = \"Pre-train\"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z_eval).cpu().numpy()

        if sil > best_sil_stage1:
            best_sil_stage1 = sil
            best_epoch_stage1 = epoch + 1
            best_model_state_stage1 = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 25 == 0 or epoch == 0 or (epoch + 1) == pretrain_epochs:
            lv = model.log_vars.detach().cpu().numpy()
            print(f\"Pretrain Ep {epoch+1:3d}/{pretrain_epochs} | Loss: {loss.item():.4f} | Sil: {sil:.4f} (Best: {best_sil:.4f} @ Ep {best_epoch}) | s=[{lv[0]:.2f}, {lv[1]:.2f}, {lv[2]:.2f}, {lv[3]:.2f}]\")

    # =========================================================================
    # BRIDGE: Restore Peak Stage-1 Weights & Seed Aligned DEC Prototypes
    # =========================================================================
    print(f\"\\n[Bridge Transition] Restoring peak Stage-1 model weights (Sil = {best_sil_stage1:.4f} @ Ep {best_epoch_stage1})...\")
    if best_model_state_stage1 is not None:
        model.load_state_dict(best_model_state_stage1)

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_best, _, _, _ = model(data, compute_dec=False)
        best_emb_aligned = fused_pro_best.cpu().numpy()

    from sklearn.cluster import KMeans
    kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    kmeans_init.fit(best_emb_aligned)
    model.init_cluster_centers(kmeans_init.cluster_centers_)
    print(\"DEC Cluster Prototypes successfully initialized in aligned latent space!\")

    # =========================================================================
    # STAGE 2: Spatial Potts Consensus DEC Fine-Tuning (Epochs 251 to 400)
    # =========================================================================
    lr_stage2 = lr * 0.1
    optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=lr_stage2)
    p_target = None

    print(f\"\\n{'='*75}\\n[Stage 2/2] Spatial Potts Consensus DEC Fine-Tuning with Kendall & Gal ({finetune_epochs} Epochs | lr={lr_stage2:.1e})\\n{'='*75}\")
    for epoch in range(finetune_epochs):
        curr_epoch = pretrain_epochs + epoch + 1
        model.train()

        if epoch % p_update_interval == 0 or p_target is None:
            with torch.no_grad():
                _, _, _, f_pro_curr, _, _, _ = model(data, compute_dec=False)
                q_curr = model.dec.compute_q(f_pro_curr)
                p_target = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

        optimizer_stage2.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss, g_sp, g_mod = model(data, compute_dec=True, p_target=p_target)
        loss, l_j, l_r, l_a, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
        loss.backward()
        optimizer_stage2.step()

        model.eval()
        with torch.no_grad():
            _, _, _, f_pro_eval, _, q_eval, _, g_sp_eval, g_mod_eval = model(data, compute_dec=True, p_target=p_target)
            epoch_emb = f_pro_eval.cpu().numpy()
            epoch_labels = torch.argmax(q_eval, dim=1).cpu().numpy()

        try:
            sil = float(silhouette_score(epoch_emb, epoch_labels))
        except Exception:
            sil = -1.0

        history['total_loss'].append(loss.item())
        history['loss_joint'].append(l_j)
        history['loss_rna'].append(l_r)
        history['loss_aux'].append(l_a)
        history['loss_spatial'].append(l_sp)
        history['loss_kl'].append(kl_val)
        history['silhouette'].append(sil)
        history['log_vars'].append(model.log_vars.detach().cpu().numpy().tolist())

        if sil > best_sil:
            best_sil = sil
            best_epoch = curr_epoch
            best_stage = \"DEC-Potts\"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z).cpu().numpy()

        if (epoch + 1) % 25 == 0 or epoch == 0 or (epoch + 1) == finetune_epochs or sil > best_sil_stage1:
            lv = model.log_vars.detach().cpu().numpy()
            print(f\"DEC Ep {epoch+1:3d}/{finetune_epochs} (Total {curr_epoch:3d}) | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil: {sil:.4f} (Peak: {best_sil:.4f} [{best_stage}] @ Ep {best_epoch}) | s_dec={lv[4]:.2f}\")

    if best_model_state_overall is not None:
        model.load_state_dict(best_model_state_overall)

    print(f\"\\n{'='*75}\\n[Best Checkpoint] Highest Silhouette = {best_sil:.4f} in [{best_stage}] at Epoch {best_epoch}.\\n{'='*75}\")
    return best_embeddings, best_labels, best_imputed_rna, best_gates, best_epoch, best_stage, history""")

# ==============================================================================
# Cell 7: Dataset Directory & Automatic Download Registry
# ==============================================================================
add_code("""# Cell 7: Dataset Directory & Automatic Download Registry
CHOICES = [
    (\"10x_human_lymph_node_A1\", \"https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC\"),
    (\"10x_human_lymph_node_D1\", \"https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz\"),
    (\"Mouse_Brain_E11_S1\", \"https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo\"),
    (\"Mouse_Brain_E13_S1\", \"https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud\"),
    (\"Mouse_Brain_E15_S1\", \"https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD\"),
    (\"Mouse_Brain_E18_S1\", \"https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB\"),
]

def resolve_dataset_files(dataset_name: str, folder_url: str):
    candidate_dirs = [
        f\"data/{dataset_name}\",
        f\"/content/data/{dataset_name}\",
        f\"/content/drive/MyDrive/Colab/data/{dataset_name}\",
        f\"/content/drive/MyDrive/Colab/ARISE/data/{dataset_name}\",
        f\"/content/drive/MyDrive/Colab/{dataset_name}\"
    ]
    base_dir = None
    for c_dir in candidate_dirs:
        if os.path.exists(c_dir):
            base_dir = c_dir
            break

    if base_dir is None:
        base_dir = f\"data/{dataset_name}\"
        os.makedirs(base_dir, exist_ok=True)
        print(f\"Downloading dataset {dataset_name} using gdown...\")
        os.system(f'gdown --folder \"{folder_url}\" --output \"{base_dir}\"')

    rna_path = os.path.join(base_dir, \"adata_RNA.h5ad\")
    if dataset_name.startswith(\"10x\"):
        aux_path = os.path.join(base_dir, \"adata_ADT.h5ad\")
        anno_path = os.path.join(base_dir, \"annotation.csv\")
        gt_col = \"manual-anno\"
    else:
        aux_path = os.path.join(base_dir, \"adata_ATAC.h5ad\")
        anno_path = os.path.join(base_dir, \"anno.csv\")
        gt_col = \"cluster\"

    if not (os.path.exists(rna_path) and os.path.exists(aux_path) and os.path.exists(anno_path)):
        print(f\"Re-downloading {dataset_name}...\")
        os.system(f'gdown --folder \"{folder_url}\" --output \"{base_dir}\"')

    return rna_path, aux_path, anno_path, gt_col""")

# ==============================================================================
# Cell 8: Benchmark Evaluation Loop & CSV Export
# ==============================================================================
add_code("""# Cell 8: Multi-Seed Benchmark Evaluation Loop (Kendall & Gal Uncertainty)
DATASET_INDICES = [0, 1, 2, 3, 4, 5]       # Choose datasets: [0, 1] for Lymph Node, [2, 3, 4, 5] for Brain, or all [0, 1, 2, 3, 4, 5]
SEEDS = [42, 1234, 2024]                   # Multi-seed evaluation
PRETRAIN_EPOCHS = 250                      # Stage 1: Representation pre-training
FINETUNE_EPOCHS = 150                      # Stage 2: Spatial Potts Consensus DEC
LR = 1e-3                                  # Stage 1 learning rate (Stage 2 uses 1e-4)

OUTPUT_DIR = \"ASTRA_Almost_Final/Astra_Results\"
os.makedirs(OUTPUT_DIR, exist_ok=True)

all_results = []
all_histories = {}

for d_idx in DATASET_INDICES:
    dataset_name, folder_url = CHOICES[d_idx]
    print(f\"\\n{'#'*80}\\n STARTING DATASET: {dataset_name} (ASTRA Kendall & Gal)\\n{'#'*80}\")

    rna_path, aux_path, anno_path, gt_col = resolve_dataset_files(dataset_name, folder_url)
    adata_RNA = sc.read_h5ad(rna_path)
    adata_aux = sc.read_h5ad(aux_path)
    anno_df = pd.read_csv(anno_path, index_col=0)

    if gt_col in anno_df.columns:
        gt_values = anno_df[gt_col]
    else:
        gt_values = anno_df.iloc[:, 0]

    adata_RNA.obs['ground_truth'] = gt_values.values
    adata_aux.obs['ground_truth'] = gt_values.values

    RNA_data, ADT_data, adata_RNA, adata_aux = preprocess_universal(adata_RNA, adata_aux, dataset_name)
    cell_positions = adata_RNA.obsm['spatial']
    graph_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device)

    spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, RNA_data.shape[0], device=device)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f\"[+] Ground Truth Spatial Domains: {n_clusters} clusters | RNA: {RNA_data.shape[1]} dims | Aux: {ADT_data.shape[1]} dims\")

    for seed in SEEDS:
        print(f\"\\n{'-'*65}\\n Dataset: {dataset_name} | Seed: {seed} | Kendall & Gal Gated DEC (400 Ep)\\n{'-'*65}\")
        set_seed(seed)

        model = ASTRA_v1_DEC_Gated_KendallGal(
            in_channels=RNA_data.shape[1],
            hidden_channels=512,
            out_channels=64,
            q_dim=ADT_data.shape[1],
            num_clusters=n_clusters,
            delta=1.0,
            lambda_spatial=0.15
        ).to(device)

        best_emb, best_labels_dec, best_imputed_rna, best_gates, best_ep, best_stg, hist = train_model_dec(
            model=model,
            data=graph_data,
            spatial_adj_norm=spatial_adj_norm,
            pretrain_epochs=PRETRAIN_EPOCHS,
            finetune_epochs=FINETUNE_EPOCHS,
            lr=LR,
            num_clusters=n_clusters,
            seed=seed,
            p_update_interval=5
        )

        labels_kmeans = best_labels_dec
        print(\"[Post-Processing] Running R mclust on final aligned latent embeddings...\")
        labels_mclust = mclust_R(best_emb, num_cluster=n_clusters, random_seed=seed)

        y_true = adata_RNA.obs['ground_truth'].astype(str)

        for tool_name, y_pred, l_arr in [('kmeans', labels_kmeans.astype(str), labels_kmeans), ('mclust', labels_mclust.astype(str), labels_mclust)]:
            ari = float(adjusted_rand_score(y_true, y_pred))
            nmi = float(normalized_mutual_info_score(y_true, y_pred))
            ami = float(adjusted_mutual_info_score(y_true, y_pred))
            homo = float(homogeneity_score(y_true, y_pred))
            v_meas = float(v_measure_score(y_true, y_pred))
            fmi = float(fowlkes_mallows_score(y_true, y_pred))
            sil = float(silhouette_score(best_emb, l_arr))
            chi = float(calinski_harabasz_score(best_emb, l_arr))
            dbi = float(davies_bouldin_score(best_emb, l_arr))

            print(f\"[{tool_name.upper()}] ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | CHI: {chi:.1f} | DBI: {dbi:.4f}\")
            all_results.append({
                'Dataset': dataset_name,
                'Seed': seed,
                'Tool': tool_name,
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

        adata_RNA.obs['ASTRA_KendallGal_kmeans'] = labels_kmeans.astype(str)
        adata_RNA.obs['ASTRA_KendallGal_mclust'] = labels_mclust.astype(str)
        adata_RNA.obsm['X_ASTRA_KendallGal'] = best_emb

        if best_gates is not None:
            adata_RNA.obs['mean_spatial_attention'] = best_gates[0].mean(axis=1)
            adata_RNA.obs['mean_rna_attention'] = best_gates[1].mean(axis=1)

        if dataset_name not in all_histories:
            all_histories[dataset_name] = {}
        all_histories[dataset_name][seed] = hist

    df_res = pd.DataFrame(all_results)
    df_curr = df_res[df_res['Dataset'] == dataset_name]
    for tool_eval in ['kmeans', 'mclust']:
        df_tool = df_curr[df_curr['Tool'] == tool_eval]
        print(f\"\\n{'='*75}\\nSummary: {dataset_name} [{tool_eval.upper()}] (Mean ± Std over {len(SEEDS)} Seeds)\\n{'='*75}\")
        print(f\"ARI:        {df_tool['ARI'].mean():.4f} ± {df_tool['ARI'].std():.4f}\")
        print(f\"NMI:        {df_tool['NMI'].mean():.4f} ± {df_tool['NMI'].std():.4f}\")
        print(f\"AMI:        {df_tool['AMI'].mean():.4f} ± {df_tool['AMI'].std():.4f}\")
        print(f\"Silhouette: {df_tool['Silhouette'].mean():.4f} ± {df_tool['Silhouette'].std():.4f}\")

summary_rows = []
df_all = pd.DataFrame(all_results)
for (d_name, tool_n), group in df_all.groupby(['Dataset', 'Tool']):
    summary_rows.append({
        'Dataset': d_name,
        'Tool': tool_n,
        'ARI': f\"{group['ARI'].mean():.4f} ± {group['ARI'].std():.4f}\",
        'NMI': f\"{group['NMI'].mean():.4f} ± {group['NMI'].std():.4f}\",
        'AMI': f\"{group['AMI'].mean():.4f} ± {group['AMI'].std():.4f}\",
        'Homogeneity': f\"{group['Homogeneity'].mean():.4f} ± {group['Homogeneity'].std():.4f}\",
        'V-Measure': f\"{group['V-Measure'].mean():.4f} ± {group['V-Measure'].std():.4f}\",
        'FMI': f\"{group['FMI'].mean():.4f} ± {group['FMI'].std():.4f}\",
        'Silhouette': f\"{group['Silhouette'].mean():.4f} ± {group['Silhouette'].std():.4f}\",
        'CHI': f\"{group['CHI'].mean():.1f} ± {group['CHI'].std():.1f}\",
        'DBI': f\"{group['DBI'].mean():.4f} ± {group['DBI'].std():.4f}\",
    })

summary_df = pd.DataFrame(summary_rows)
csv_path = os.path.join(OUTPUT_DIR, \"ASTRA_v1_DEC_Gated_KendallGal_Benchmark.csv\")
summary_df.to_csv(csv_path, index=False)
print(f\"\\nSaved Benchmark Summary to: {csv_path}\")
print(\"=== FINAL BENCHMARK SUMMARY: ASTRA Gated with Kendall & Gal (Mean ± Std across all Datasets) ===\")
print(summary_df.to_string(index=False))""")

# ==============================================================================
# Cell 9: Per-Epoch Visual Analytics Suite (Loss, Uncertainty Weights, Silhouette)
# ==============================================================================
add_code("""# Cell 9: Per-Epoch Visual Analytics Suite (Loss, Uncertainty Weights, Silhouette)
for d_name, seeds_dict in all_histories.items():
    fig, axes = plt.subplots(1, 3, figsize=(22, 5))
    epochs_total = PRETRAIN_EPOCHS + FINETUNE_EPOCHS
    x_epochs = np.arange(1, epochs_total + 1)

    # 1. Total Loss Curve
    for s_idx, (seed_val, hist_data) in enumerate(seeds_dict.items()):
        axes[0].plot(x_epochs, hist_data['total_loss'], label=f\"Seed {seed_val}\", alpha=0.8, linewidth=1.5)
    axes[0].axvline(x=PRETRAIN_EPOCHS, color='red', linestyle='--', label='DEC Bridge Handover')
    axes[0].set_title(f\"{d_name}: Total Loss Trajectory\", fontsize=12, fontweight='bold')
    axes[0].set_xlabel(\"Epoch\")
    axes[0].set_ylabel(\"Total Loss\")
    axes[0].grid(True, linestyle=':', alpha=0.6)
    axes[0].legend()

    # 2. Kendall & Gal Learned Task Uncertainty Trajectory (Seed 42)
    first_seed = list(seeds_dict.keys())[0]
    log_vars_arr = np.array(seeds_dict[first_seed]['log_vars']) # (400, 5)
    task_labels = ['s_0: Joint Recon', 's_1: RNA Recon', 's_2: Aux Recon', 's_3: Spatial Reg', 's_4: Potts DEC']
    for t_idx in range(5):
        axes[1].plot(x_epochs, log_vars_arr[:, t_idx], label=task_labels[t_idx], linewidth=1.8)
    axes[1].axvline(x=PRETRAIN_EPOCHS, color='red', linestyle='--', label='DEC Bridge Handover')
    axes[1].set_title(f\"{d_name}: Kendall & Gal Learned Log-Variances (s_m)\", fontsize=12, fontweight='bold')
    axes[1].set_xlabel(\"Epoch\")
    axes[1].set_ylabel(\"Log-Variance Parameter s_m\")
    axes[1].grid(True, linestyle=':', alpha=0.6)
    axes[1].legend()

    # 3. Latent Silhouette Score Trajectory
    for s_idx, (seed_val, hist_data) in enumerate(seeds_dict.items()):
        axes[2].plot(x_epochs, hist_data['silhouette'], label=f\"Seed {seed_val}\", alpha=0.8, linewidth=1.5)
    axes[2].axvline(x=PRETRAIN_EPOCHS, color='red', linestyle='--', label='DEC Bridge Handover')
    axes[2].set_title(f\"{d_name}: Latent Silhouette Score\", fontsize=12, fontweight='bold')
    axes[2].set_xlabel(\"Epoch\")
    axes[2].set_ylabel(\"Silhouette Score\")
    axes[2].grid(True, linestyle=':', alpha=0.6)
    axes[2].legend()

    plt.suptitle(f\"Training Dynamics & Uncertainty Diagnostics: {d_name}\", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.show()""")

# ==============================================================================
# Cell 10: 4-Panel Spatial Domain & Interpretability Suite
# ==============================================================================
add_code("""# Cell 10: 4-Panel Spatial Domain & Interpretability Suite
fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))

axes[0].scatter(cell_positions[:, 0], cell_positions[:, 1], c=pd.factorize(adata_RNA.obs['ground_truth'])[0], cmap='tab20', s=22)
axes[0].set_title(f\"{dataset_name}: Ground Truth Manual Annotation\", fontsize=12, fontweight='bold')
axes[0].invert_yaxis()
axes[0].axis('off')

axes[1].scatter(cell_positions[:, 0], cell_positions[:, 1], c=pd.factorize(adata_RNA.obs['ASTRA_KendallGal_kmeans'])[0], cmap='tab20', s=22)
axes[1].set_title(f\"{dataset_name}: ASTRA Kendall & Gal (KMeans)\", fontsize=12, fontweight='bold')
axes[1].invert_yaxis()
axes[1].axis('off')

if 'mean_spatial_attention' in adata_RNA.obs:
    sc_sp = axes[2].scatter(cell_positions[:, 0], cell_positions[:, 1], c=adata_RNA.obs['mean_spatial_attention'], cmap='viridis', s=22, vmin=0.0, vmax=1.0)
    plt.colorbar(sc_sp, ax=axes[2], fraction=0.046, pad=0.04, label='Spatial Attention Weight (RNA Expression vs Distance)')
    axes[2].set_title(f\"{dataset_name}: Spatial-Expression Attention Map\", fontsize=12, fontweight='bold')
    axes[2].invert_yaxis()
    axes[2].axis('off')

if 'mean_rna_attention' in adata_RNA.obs:
    sc_att = axes[3].scatter(cell_positions[:, 0], cell_positions[:, 1], c=adata_RNA.obs['mean_rna_attention'], cmap='coolwarm', s=22, vmin=0.0, vmax=1.0)
    plt.colorbar(sc_att, ax=axes[3], fraction=0.046, pad=0.04, label='Cross-Modal Attention Weight (RNA vs Aux)')
    axes[3].set_title(f\"{dataset_name}: Cross-Modal Attention Map (RNA vs Aux)\", fontsize=12, fontweight='bold')
    axes[3].invert_yaxis()
    axes[3].axis('off')

plt.suptitle(f\"Spatial Domain & Multi-Omics Interpretability Suite: {dataset_name}\", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()""")

# Output notebook file
output_path = os.path.join(OUTPUT_DIR, notebook_filename)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"[Success] Generated notebook: {output_path} ({len(notebook['cells'])} cells)")
