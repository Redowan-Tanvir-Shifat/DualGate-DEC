import os
import sys
import copy
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import scanpy as sc

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using {device}")

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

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

def preprocess_universal(adata_RNA, adata_omics2, dataset_name, n_hvg=3000):
    adata_RNA = adata_RNA.copy()
    adata_omics2 = adata_omics2.copy()
    adata_RNA.var_names_make_unique()
    adata_omics2.var_names_make_unique()

    sc.pp.filter_genes(adata_RNA, min_cells=10)
    n_hvg = min(n_hvg, adata_RNA.n_vars)
    sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=n_hvg)

    if 'log1p' not in adata_RNA.uns:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
    sc.pp.scale(adata_RNA)

    RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
    if sp.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    adata_omics2 = clr_normalize_each_cell(adata_omics2)
    sc.pp.scale(adata_omics2)
    ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)

    assert RNA_expression.shape[0] == ADT_expression.shape[0]
    return RNA_expression.astype(np.float32), ADT_expression.astype(np.float32), adata_RNA, adata_omics2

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

    return DualGraphData(
        torch.tensor(RNA_expression, dtype=torch.float).to(device),
        torch.tensor(ADT_expression, dtype=torch.float).to(device),
        sim_edge_index, sim_edge_weight,
        dist_edge_index, dist_edge_weight,
        common_edge_index, common_edge_weight
    )

def compute_spatial_adj_norm(dist_edge_index, num_nodes, device='cpu'):
    adj = torch.sparse_coo_tensor(dist_edge_index, torch.ones(dist_edge_index.size(1), device=device), size=(num_nodes, num_nodes)).to_dense()
    adj = adj + torch.eye(num_nodes, device=device)
    deg = adj.sum(dim=1, keepdim=True)
    adj_norm = adj / (deg + 1e-12)
    return adj_norm

class GatedAttentionFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate_fc = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        # Unbiased neutral initialization -> gate=0.5 across all features at epoch 0
        nn.init.zeros_(self.gate_fc[-2].weight)
        nn.init.zeros_(self.gate_fc[-2].bias)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor):
        concat_h = torch.cat([h1, h2], dim=-1)
        gate = self.gate_fc(concat_h)
        fused = gate * h1 + (1.0 - gate) * h2
        return fused, gate

class SpatialPottsDEC_Stabilized(nn.Module):
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.15,
                 power: float = 1.5, sigma_repel: float = 1.0):
        super().__init__()
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.lambda_spatial = lambda_spatial
        self.power = power
        self.sigma_repel = sigma_repel
        self.cluster_centers = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def compute_q(self, z: torch.Tensor) -> torch.Tensor:
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        weight = (q ** self.power) / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)
        spatial_consensus = torch.mm(spatial_adj_norm, q)
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        return p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

    def centroid_repulsion_loss(self) -> torch.Tensor:
        centers = self.cluster_centers
        dist_sq = torch.sum((centers.unsqueeze(1) - centers.unsqueeze(0)) ** 2, dim=2)
        repulsion_mat = torch.exp(-dist_sq / (2.0 * (self.sigma_repel ** 2)))
        k = self.num_clusters
        mask = torch.ones(k, k, device=centers.device) - torch.eye(k, device=centers.device)
        l_repel = torch.sum(repulsion_mat * mask) / (k * (k - 1) + 1e-12)
        return l_repel

    def cluster_balance_loss(self, q: torch.Tensor) -> torch.Tensor:
        freq = torch.mean(q, dim=0)
        entropy = -torch.sum(freq * torch.log(freq + 1e-12))
        max_entropy = np.log(self.num_clusters)
        l_balance = max_entropy - entropy
        return l_balance

    def forward(self, z: torch.Tensor, p_target=None):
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

        # Orthogonal weight initialization
        for conv_layer in [self.x_RNA1, self.x_RNA2, self.protein3, self.sim_conv, self.dist_conv]:
            if hasattr(conv_layer, 'lin') and hasattr(conv_layer.lin, 'weight'):
                nn.init.orthogonal_(conv_layer.lin.weight)

        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels)
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels)

        self.dropout = dropout
        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

        for lin_layer in [self.deconv1, self.deconv2, self.deconv4, self.deconv5]:
            nn.init.orthogonal_(lin_layer.weight)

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

class ASTRA_v1_DEC_Gated_Stabilized(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, num_clusters,
                 beta=25.0, gamma=10.0, delta=1.0, lambda_dec=1.0, lambda_repel=0.1, lambda_balance=0.05,
                 lambda_spatial=0.15, dropout=0.0):
        super().__init__()
        self.gcn = DualGCN_Gated(in_channels, hidden_channels, out_channels, q_dim, dropout=dropout)
        self.dec = SpatialPottsDEC_Stabilized(
            num_clusters=num_clusters,
            latent_dim=out_channels,
            lambda_spatial=lambda_spatial,
            power=1.5,
            sigma_repel=1.0
        )
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.lambda_dec = lambda_dec
        self.lambda_repel = lambda_repel
        self.lambda_balance = lambda_balance
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3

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
        graph_nei = graph_nei * (1.0 - torch.eye(num_nodes, device=emb.device))
        graph_neg = (1.0 - graph_nei) * (1.0 - torch.eye(num_nodes, device=emb.device))
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))

        n_pos = graph_nei.sum() + 1e-10
        n_neg = graph_neg.sum() + 1e-10
        pos_loss = torch.sum(graph_nei * torch.log(sim_mat + 1e-10)) / n_pos
        neg_loss = torch.sum(graph_neg * torch.log(1.0 - sim_mat + 1e-10)) / n_neg
        return -(pos_loss + neg_loss) / 2.0

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, q=None, kl_loss=None, stage=1):
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)

        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        beta_curr = self.beta if stage == 1 else (self.beta * 0.2)
        rec_term = beta_curr * (l_rec + l_sim + l_dist + l_aux)
        spatial_term = self.gamma * l_spatial
        reg_term = self.delta * reg_loss

        total_loss = rec_term + spatial_term + reg_term
        l_repel_val = 0.0
        l_bal_val = 0.0
        kl_val = 0.0

        if stage == 2 and kl_loss is not None and q is not None:
            kl_val = kl_loss.item()
            l_repel = self.dec.centroid_repulsion_loss()
            l_repel_val = l_repel.item()
            l_balance = self.dec.cluster_balance_loss(q)
            l_bal_val = l_balance.item()
            total_loss = total_loss + self.lambda_dec * kl_loss + self.lambda_repel * l_repel + self.lambda_balance * l_balance

        return total_loss, l_rec.item(), l_spatial.item(), kl_val, l_repel_val, l_bal_val

print("Class definitions verified.")
