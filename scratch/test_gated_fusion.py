import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans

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
        fused = gate * z1 + (1.0 - gate) * z2
        fused = self.out_proj(fused)
        return fused, gate

class DualGCN_Gated(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super().__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)

        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        # Gated Attention Fusion Modules
        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels) # Within RNA (Sim vs Dist)
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels) # Between (RNA vs Aux)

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

        # Dynamic Gated Fusion
        fused, gate_spatial = self.fusion_layer1(x_sim, x_dist)
        fused_pro, gate_modality = self.fusion_layer2(fused, pro)

        return x_sim, x_dist, fused, fused_pro, pro, gate_spatial, gate_modality

    def reconstruct_joint(self, z): return self.deconv5(F.relu(self.deconv1(z)))
    def reconstruct_rna(self, z): return self.deconv2(F.relu(self.deconv1(z)))
    def reconstruct_aux(self, z): return self.deconv4(F.relu(self.deconv1(z)))

# Quick dry run
N = 50
in_dim = 3000
q_dim = 100
model = DualGCN_Gated(in_dim, 512, 64, q_dim)
x_RNA = torch.randn(N, in_dim)
x_ADT = torch.randn(N, q_dim)
edges = torch.randint(0, N, (2, 100))
weights = torch.ones(100)

sim_z, dist_z, fused, fused_pro, pro, g_sp, g_mod = model(x_RNA, x_ADT, edges, weights, edges, weights, edges, weights)
loss = F.mse_loss(torch.cat([x_RNA, x_ADT], dim=1), model.reconstruct_joint(fused_pro))
loss.backward()
print(f"Gated Fusion Dry Run Success! Loss: {loss.item():.4f}")
print(f"Spatial Gate shape: {g_sp.shape} | Modality Gate shape: {g_mod.shape}")
print(f"Gate values range: min={g_mod.min().item():.3f}, max={g_mod.max().item():.3f}")
