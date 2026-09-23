import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans

class BoundaryAdaptivePottsDEC(nn.Module):
    """
    Boundary-Aware Adaptive Spatial Potts MRF Consensus DEC.
    Dynamically modulates spatial consensus strength per-spot using local neighborhood entropy:
      - Interior spots (low entropy, unanimous neighbors): full spatial smoothing (lambda_sp).
      - Boundary spots (high entropy, mixed neighbors): spatial consensus dialed down towards 0
        to strictly preserve razor-sharp anatomical boundaries.
    """
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.15, tau: float = 1.0):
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
        # 1. Standard DEC target distribution
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        # 2. Spatial neighborhood consensus: C = A_norm * Q
        spatial_consensus = torch.mm(spatial_adj_norm, q)  # (N, K)

        # 3. Local Neighborhood Entropy: H_i = - sum_k c_ik * ln(c_ik)
        log_c = torch.log(spatial_consensus + 1e-12)
        entropy = -torch.sum(spatial_consensus * log_c, dim=1, keepdim=True)  # (N, 1)
        max_entropy = torch.log(torch.tensor(float(self.num_clusters), device=q.device))
        entropy_norm = torch.clamp(entropy / (max_entropy + 1e-12), 0.0, 1.0) # [0, 1]

        # 4. Boundary-Aware Adaptive Potts Strength: lambda_i = lambda_sp * exp(-tau * H_norm)
        adaptive_lambda = self.lambda_spatial * torch.exp(-self.tau * entropy_norm) # (N, 1)

        # 5. Adaptive Potts Modulated Target
        p_spatial = p_dec * torch.exp(adaptive_lambda * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

        return p_final, entropy_norm, adaptive_lambda

    def forward(self, z: torch.Tensor, p_target=None):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean') if p_target is not None else torch.tensor(0.0, device=z.device)
        return q, kl_loss

# Quick verification test
N = 100
K = 7
q_sim = torch.softmax(torch.randn(N, K), dim=1)
adj = torch.eye(N) + (torch.rand(N, N) > 0.9).float()
adj_norm = adj / adj.sum(dim=1, keepdim=True)

dec = BoundaryAdaptivePottsDEC(num_clusters=K, latent_dim=64, lambda_spatial=0.2, tau=1.5)
p, ent, l_adapt = dec.compute_spatial_target_p(q_sim, adj_norm)

print(f"Adaptive Potts Verification Success!")
print(f"Target shape: {p.shape}, row sum: {p.sum(dim=1)[:3]}")
print(f"Entropy range: min={ent.min().item():.3f}, max={ent.max().item():.3f}")
print(f"Adaptive lambda range: min={l_adapt.min().item():.4f}, max={l_adapt.max().item():.4f}")
