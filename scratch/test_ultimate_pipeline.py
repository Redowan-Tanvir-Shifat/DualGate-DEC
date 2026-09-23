import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans

# 1. Gated Attention Fusion Module
class GatedAttentionFusion(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.Sigmoid()
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor):
        combined = torch.cat([z1, z2], dim=1)
        gate = self.gate_net(combined)
        fused = self.out_proj(gate * z1 + (1.0 - gate) * z2)
        return fused, gate

# 2. Innovation 1: Boundary-Aware Adaptive Potts DEC
class BoundaryAdaptivePottsDEC(nn.Module):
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

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor):
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        spatial_consensus = torch.mm(spatial_adj_norm, q)

        log_c = torch.log(spatial_consensus + 1e-12)
        entropy = -torch.sum(spatial_consensus * log_c, dim=1, keepdim=True)
        max_entropy = torch.log(torch.tensor(float(self.num_clusters), device=q.device))
        entropy_norm = torch.clamp(entropy / (max_entropy + 1e-12), 0.0, 1.0)

        adaptive_lambda = self.lambda_spatial * torch.exp(-self.tau * entropy_norm)
        p_spatial = p_dec * torch.exp(adaptive_lambda * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

        return p_final, entropy_norm, adaptive_lambda

    def forward(self, z: torch.Tensor, p_target=None):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean') if p_target is not None else torch.tensor(0.0, device=z.device)
        return q, kl_loss

# 3. Dual GCN with Innovation 4: Cross-Modal Cycle Imputation Decoders
class DualGCN_Ultimate(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super().__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)

        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        # Gated Attention Fusion Modules
        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels) # Within RNA
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels) # Between RNA and Aux

        self.dropout = dropout
        # Self-Reconstruction Decoders
        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

        # Innovation 4: Cross-Modal Cycle Imputation Decoders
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

    # Cross-Modal Imputation
    def predict_aux_from_rna(self, z_rna): return self.deconv_rna_to_aux(z_rna)
    def predict_rna_from_aux(self, z_aux): return self.deconv_aux_to_rna(z_aux)

# 4. Ultimate Model combining all 4 Innovations
class ASTRA_v1_DEC_Ultimate(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, num_clusters,
                 beta=25.0, gamma=10.0, delta=1.0, mu_align=0.5, mu_cycle=0.5,
                 lambda_dec=1.0, lambda_spatial=0.20, tau=1.0, dropout=0.0):
        super().__init__()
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

    # Innovation 3: Sparse O(E) = O(N) Spatial Contrastive Loss
    def sparse_spatial_contrastive_loss(self, emb, dist_edge_index, num_nodes):
        src, dst = dist_edge_index[0], dist_edge_index[1]
        emb_norm = F.normalize(emb, p=2, dim=1)

        # Positive spatial neighbors
        pos_sim = torch.sum(emb_norm[src] * emb_norm[dst], dim=1)
        pos_loss = -torch.log(torch.sigmoid(pos_sim) + 1e-10).mean()

        # Negative non-neighbor sampling
        neg_src = torch.randint(0, num_nodes, (src.size(0),), device=emb.device)
        neg_dst = torch.randint(0, num_nodes, (src.size(0),), device=emb.device)
        neg_sim = torch.sum(emb_norm[neg_src] * emb_norm[neg_dst], dim=1)
        neg_loss = -torch.log(1.0 - torch.sigmoid(neg_sim) + 1e-10).mean()

        return (pos_loss + neg_loss) / 2.0

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        # 1. Self-Reconstruction
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        # Innovation 2: Cross-Modal Metric Alignment Loss
        fused_norm = F.normalize(fused_z, p=2, dim=1)
        pro_norm = F.normalize(pro, p=2, dim=1)
        l_align = (1.0 - torch.sum(fused_norm * pro_norm, dim=1)).mean()

        # Innovation 4: Cross-Modal Cycle Imputation Loss
        pred_aux = self.gcn.predict_aux_from_rna(fused_z)
        pred_rna = self.gcn.predict_rna_from_aux(pro)
        l_cycle = F.mse_loss(data.x_ADT, pred_aux) + F.mse_loss(data.x_RNA, pred_rna)

        # Innovation 3: Sparse O(N) Spatial Contrastive Loss
        l_spatial = self.sparse_spatial_contrastive_loss(fused_z, data.dist_edge_index, data.x_RNA.size(0))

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

        return total_loss, l_rec, l_spatial, l_align.item(), l_cycle.item(), (kl_loss.item() if kl_loss is not None else 0.0)

# Quick dry run
N = 60
in_dim = 3000
q_dim = 100
K = 5

x_RNA = torch.randn(N, in_dim)
x_ADT = torch.randn(N, q_dim)
edges = torch.randint(0, N, (2, 200))
weights = torch.ones(200)

class DualGraphData(Data):
    def __init__(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight, dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        super().__init__()
        self.x_RNA, self.x_ADT = x_RNA, x_ADT
        self.sim_edge_index, self.sim_edge_weight = sim_edge_index, sim_edge_weight
        self.dist_edge_index, self.dist_edge_weight = dist_edge_index, dist_edge_weight
        self.common_edge_index, self.common_edge_weight = common_edge_index, common_edge_weight

data = DualGraphData(x_RNA, x_ADT, edges, weights, edges, weights, edges, weights)
adj = torch.eye(N)
adj_norm = adj / adj.sum(dim=1, keepdim=True)

model = ASTRA_v1_DEC_Ultimate(in_channels=in_dim, hidden_channels=512, out_channels=64, q_dim=q_dim, num_clusters=K)

# Forward pass Stage 1
sim_z, dist_z, fused, fused_pro, pro, g_sp, g_mod = model(data, compute_dec=False)
loss1, l_rec, l_sp, l_al, l_cyc, _ = model.compute_losses(data, sim_z, dist_z, fused, fused_pro, pro, stage=1)
loss1.backward()
print(f"Stage 1 Dry Run: Total Loss={loss1.item():.4f} | Rec={l_rec.item():.4f} | Sp={l_sp.item():.4f} | Align={l_al:.4f} | Cycle={l_cyc:.4f}")

# Stage 2 Adaptive DEC pass
q_curr = model.dec.compute_q(fused_pro.detach())
p_target, ent, l_adapt = model.dec.compute_spatial_target_p(q_curr, adj_norm)
sim_z, dist_z, fused, fused_pro, pro, q, kl, g_sp, g_mod = model(data, compute_dec=True, p_target=p_target)
loss2, l_rec, l_sp, l_al, l_cyc, kl_v = model.compute_losses(data, sim_z, dist_z, fused, fused_pro, pro, kl_loss=kl, stage=2)
loss2.backward()
print(f"Stage 2 Dry Run: Total Loss={loss2.item():.4f} | KL={kl_v:.4f} | Adaptive Lambda: min={l_adapt.min().item():.3f}, max={l_adapt.max().item():.3f}")

# Cross-Modal Imputation check
pred_protein = model.gcn.predict_aux_from_rna(fused).detach()
pred_rna = model.gcn.predict_rna_from_aux(pro).detach()
print(f"Cross-modal Protein shape: {pred_protein.shape} (Expected: ({N}, {q_dim}))")
print(f"Cross-modal RNA shape: {pred_rna.shape} (Expected: ({N}, {in_dim}))")
