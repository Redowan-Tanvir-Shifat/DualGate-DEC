import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans

class DualGraphData(Data):
    def __init__(self, x_RNA, x_RNA_hvg, x_ADT, sim_edge_index, sim_edge_weight,
                 dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        super().__init__()
        self.x_RNA = x_RNA
        self.x_RNA_hvg = x_RNA_hvg
        self.x_ADT = x_ADT
        self.sim_edge_index = sim_edge_index
        self.sim_edge_weight = sim_edge_weight
        self.dist_edge_index = dist_edge_index
        self.dist_edge_weight = dist_edge_weight
        self.common_edge_index = common_edge_index
        self.common_edge_weight = common_edge_weight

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

    def forward(self, z: torch.Tensor, p_target=None):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean') if p_target is not None else torch.tensor(0.0, device=z.device)
        return q, kl_loss

class DualGCN_1Layer(nn.Module):
    def __init__(self, in_channels=50, out_channels=64, q_dim=100, n_hvg=3000, dropout=0.0):
        super(DualGCN_1Layer, self).__init__()
        # Single-layer GCN encoders for all 3 streams
        self.sim_conv = GCNConv(in_channels, out_channels)
        self.dist_conv = GCNConv(in_channels, out_channels)
        self.aux_conv = GCNConv(q_dim, out_channels)

        # Pure linear hierarchical fusion
        self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
        self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))

        self.dropout = dropout
        # Decoders
        self.deconv_rna = nn.Sequential(nn.Linear(out_channels, 128), nn.ReLU(), nn.Linear(128, in_channels))
        self.deconv_aux = nn.Sequential(nn.Linear(out_channels, 128), nn.ReLU(), nn.Linear(128, q_dim))
        self.deconv_joint = nn.Sequential(nn.Linear(out_channels, 128), nn.ReLU(), nn.Linear(128, in_channels + q_dim))
        self.deconv_hvg = nn.Sequential(nn.Linear(out_channels, 256), nn.ReLU(), nn.Linear(256, n_hvg))

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        # 1-layer GCNConv per stream
        x_sim = self.sim_conv(x_RNA, sim_edge_index, sim_edge_weight)
        x_dist = self.dist_conv(x_RNA, dist_edge_index, dist_edge_weight)
        pro = self.aux_conv(x_ADT, common_edge_index, common_edge_weight)

        fused = self.fusion_layer1(torch.cat([x_sim, x_dist], dim=1))
        fused_pro = self.fusion_layer2(torch.cat([fused, pro], dim=1))
        return x_sim, x_dist, fused, fused_pro, pro

    def reconstruct_joint(self, z): return self.deconv_joint(z)
    def reconstruct_rna(self, z): return self.deconv_rna(z)
    def reconstruct_aux(self, z): return self.deconv_aux(z)
    def reconstruct_hvg(self, z): return self.deconv_hvg(z)

class ASTRA_v1_DEC_1Layer(nn.Module):
    def __init__(self, in_channels=50, out_channels=64, q_dim=100, n_hvg=3000, num_clusters=10,
                 beta=25.0, gamma=10.0, delta=1.0, lambda_dec=1.0, lambda_spatial=0.15, dropout=0.0):
        super(ASTRA_v1_DEC_1Layer, self).__init__()
        self.gcn = DualGCN_1Layer(in_channels=in_channels, out_channels=out_channels, q_dim=q_dim, n_hvg=n_hvg, dropout=dropout)
        self.dec = SpatialPottsDEC(num_clusters=num_clusters, latent_dim=out_channels, lambda_spatial=lambda_spatial)
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.lambda_dec = lambda_dec
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3

    def init_cluster_centers(self, centers_numpy):
        self.dec.cluster_centers.data.copy_(torch.tensor(centers_numpy, dtype=torch.float32, device=self.dec.cluster_centers.device))

    def forward(self, data, compute_dec=False, p_target=None):
        x_sim, x_dist, fused, fused_pro, pro = self.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight
        )
        if compute_dec:
            q, kl_loss = self.dec(fused_pro, p_target)
            return x_sim, x_dist, fused, fused_pro, pro, q, kl_loss
        return x_sim, x_dist, fused, fused_pro, pro

    def cosine_similarity(self, emb):
        norm = torch.norm(emb, p=2, dim=1, keepdim=True)
        mat = torch.div(torch.matmul(emb, emb.T), torch.matmul(norm, norm.T) + 1e-12)
        mat = torch.where(torch.isnan(mat), torch.zeros_like(mat), mat)
        return mat - torch.diag_embed(torch.diag(mat))

    def spatial_regularization_loss(self, emb, dist_edge_index, dist_edge_weight):
        num_nodes = emb.size(0)
        graph_nei = torch.sparse_coo_tensor(dist_edge_index, torch.ones_like(dist_edge_weight), size=(num_nodes, num_nodes)).to_dense()
        graph_neg = 1.0 - graph_nei
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))
        neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
        neg_loss = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
        return -(neigh_loss + neg_loss) / 2.0

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))
        l_hvg = F.mse_loss(data.x_RNA_hvg, self.gcn.reconstruct_hvg(fused_pro))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        beta_curr = self.beta if stage == 1 else (self.beta * 0.2)
        rec_term = beta_curr * (l_rec + l_sim + l_dist + l_aux + l_hvg)
        spatial_term = self.gamma * l_spatial
        reg_term = self.delta * reg_loss

        total_loss = rec_term + spatial_term + reg_term
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss

        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)

if __name__ == '__main__':
    N = 100
    D_pca = 50
    D_hvg = 3000
    Q = 100
    K = 5

    x_RNA = torch.randn(N, D_pca)
    x_RNA_hvg = torch.randn(N, D_hvg)
    x_ADT = torch.randn(N, Q)

    edges = torch.randint(0, N, (2, 300))
    weights = torch.ones(300)

    data = DualGraphData(x_RNA, x_RNA_hvg, x_ADT, edges, weights, edges, weights, edges, weights)

    adj = torch.eye(N)
    adj_norm = adj / adj.sum(dim=1, keepdim=True)

    model = ASTRA_v1_DEC_1Layer(in_channels=D_pca, out_channels=64, q_dim=Q, n_hvg=D_hvg, num_clusters=K)

    # Stage 1 test
    sim_z, dist_z, fused, fused_pro, pro = model(data, compute_dec=False)
    loss1, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused, fused_pro, pro, stage=1)
    loss1.backward()
    print(f"Stage 1 Dry Run Success! Total Loss: {loss1.item():.4f}")

    # DEC init
    km = KMeans(n_clusters=K, n_init=5).fit(fused_pro.detach().numpy())
    model.init_cluster_centers(km.cluster_centers_)

    # Stage 2 test
    q_curr = model.dec.compute_q(fused_pro.detach())
    p_target = model.dec.compute_spatial_target_p(q_curr, adj_norm)

    sim_z, dist_z, fused, fused_pro, pro, q, kl = model(data, compute_dec=True, p_target=p_target)
    loss2, l_rec, l_sp, kl_v = model.compute_losses(data, sim_z, dist_z, fused, fused_pro, pro, kl_loss=kl, stage=2)
    loss2.backward()
    print(f"Stage 2 Dry Run Success! Total Loss: {loss2.item():.4f} | KL: {kl_v:.4f}")

    imputed_hvg = model.gcn.reconstruct_hvg(fused_pro).detach()
    print(f"Biological Imputed HVG Shape: {imputed_hvg.shape} (Expected: ({N}, {D_hvg}))")
