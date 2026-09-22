import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

print("=== Testing ASTRA_v1_DEC Full Architecture & Two-Stage Training ===")

class SpatialPottsDEC(nn.Module):
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.4):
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
        q = q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)
        return q

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        spatial_consensus = torch.mm(spatial_adj_norm, q)
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)
        return p_final

    def forward(self, z: torch.Tensor, spatial_adj_norm: torch.Tensor):
        q = self.compute_q(z)
        p = self.compute_spatial_target_p(q.detach(), spatial_adj_norm)
        kl_loss = F.kl_div(q.log(), p, reduction='batchmean')
        return q, p, kl_loss

class DualGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super().__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)
        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)
        self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
        self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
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

        fused = self.fusion_layer1(torch.cat([x_sim, x_dist], dim=1))
        fused_pro = self.fusion_layer2(torch.cat([fused, pro], dim=1))
        return x_sim, x_dist, fused, fused_pro, pro

    def reconstruct_joint(self, z):
        return self.deconv5(F.relu(self.deconv1(z)))

    def reconstruct_rna(self, z):
        return self.deconv2(F.relu(self.deconv1(z)))

    def reconstruct_aux(self, z):
        return self.deconv4(F.relu(self.deconv1(z)))

class ASTRA_v1_DEC(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, num_clusters,
                 beta=25.0, gamma=10.0, delta=1.0, lambda_dec=0.5, lambda_spatial=0.4, dropout=0.0):
        super().__init__()
        self.gcn = DualGCN(in_channels, hidden_channels, out_channels, q_dim, dropout=dropout)
        self.dec = SpatialPottsDEC(num_clusters=num_clusters, latent_dim=out_channels, lambda_spatial=lambda_spatial)
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.lambda_dec = lambda_dec
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3

    def init_cluster_centers(self, centers_numpy):
        self.dec.cluster_centers.data.copy_(torch.tensor(centers_numpy, dtype=torch.float32, device=self.dec.cluster_centers.device))

    def forward(self, data, compute_dec=False, spatial_adj_norm=None):
        x_sim, x_dist, fused, fused_pro, pro = self.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight
        )
        if compute_dec:
            assert spatial_adj_norm is not None, "spatial_adj_norm required for DEC computation"
            q, p, kl_loss = self.dec(fused_pro, spatial_adj_norm)
            return x_sim, x_dist, fused, fused_pro, pro, q, p, kl_loss
        return x_sim, x_dist, fused, fused_pro, pro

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
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)

        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        rec_term = self.beta * (l_rec + l_sim + l_dist + l_aux)
        spatial_term = self.gamma * l_spatial
        reg_term = self.delta * reg_loss

        total_loss = rec_term + spatial_term + reg_term
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss

        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)

# Create Mock Data
N = 120
InRNA = 300
InAux = 30
K = 4

x_rna = torch.randn(N, InRNA)
x_aux = torch.randn(N, InAux)
sim_edge_index = torch.randint(0, N, (2, 400))
sim_edge_weight = torch.rand(400)
dist_edge_index = torch.randint(0, N, (2, 400))
dist_edge_weight = torch.rand(400)
common_edge_index = torch.randint(0, N, (2, 200))
common_edge_weight = torch.ones(200)

data = Data()
data.x_RNA = x_rna
data.x_ADT = x_aux
data.sim_edge_index = sim_edge_index
data.sim_edge_weight = sim_edge_weight
data.dist_edge_index = dist_edge_index
data.dist_edge_weight = dist_edge_weight
data.common_edge_index = common_edge_index
data.common_edge_weight = common_edge_weight

# Build spatial normalized adjacency
spatial_dense = torch.sparse_coo_tensor(dist_edge_index, dist_edge_weight, size=(N, N)).to_dense()
spatial_dense = spatial_dense + torch.eye(N)
spatial_adj_norm = spatial_dense / (spatial_dense.sum(dim=1, keepdim=True) + 1e-12)

model = ASTRA_v1_DEC(in_channels=InRNA, hidden_channels=128, out_channels=64, q_dim=InAux, num_clusters=K)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("\n--- Running Stage 1: Pre-training (5 epochs) ---")
best_sil = -1.0
best_emb = None
for ep in range(5):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro = model(data, compute_dec=False)
    loss, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
    loss.backward()
    optimizer.step()

    emb = fused_pro.detach().numpy()
    kmeans = KMeans(n_clusters=K, n_init=5, random_state=42).fit(emb)
    sil = float(silhouette_score(emb, kmeans.labels_))
    if sil > best_sil:
        best_sil = sil
        best_emb = emb.copy()
    print(f"Stage 1 Ep {ep+1}: Loss = {loss.item():.4f}, Sil = {sil:.4f}")

print(f"\nStage 1 Best Silhouette: {best_sil:.4f}")
print("Initializing DEC cluster centers via KMeans on best Stage 1 embedding...")
kmeans_init = KMeans(n_clusters=K, n_init=10, random_state=42).fit(best_emb)
model.init_cluster_centers(kmeans_init.cluster_centers_)
print("DEC cluster centers successfully initialized!")

print("\n--- Running Stage 2: Spatial Potts DEC Fine-Tuning (5 epochs) ---")
for ep in range(5):
    optimizer.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, p, kl_loss = model(data, compute_dec=True, spatial_adj_norm=spatial_adj_norm)
    loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    optimizer.step()

    emb = fused_pro.detach().numpy()
    preds = q.argmax(dim=1).detach().numpy()
    sil = float(silhouette_score(emb, preds))
    print(f"Stage 2 Ep {ep+1}: Total Loss = {loss.item():.4f}, KL = {kl_val:.4f}, DEC Sil = {sil:.4f}")

print("\nAll tests in full ASTRA_v1_DEC test passed successfully!")
