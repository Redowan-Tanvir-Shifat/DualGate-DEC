import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

print("=== 1. Testing SpatialPottsDEC Module ===")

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
        # z: [N, latent_dim], cluster_centers: [K, latent_dim]
        # (z - mu)^2
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)
        return q

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        # Standard DEC sharpening:
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        # Spatial Potts consensus:
        # spatial_adj_norm: [N, N] row-normalized adjacency
        spatial_consensus = torch.mm(spatial_adj_norm, q)

        # Potts modulated target:
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)
        return p_final

    def forward(self, z: torch.Tensor, spatial_adj_norm: torch.Tensor):
        q = self.compute_q(z)
        p = self.compute_spatial_target_p(q.detach(), spatial_adj_norm)
        kl_loss = F.kl_div(q.log(), p, reduction='batchmean')
        return q, p, kl_loss

# Test SpatialPottsDEC
N = 100
K = 5
D = 64
z = torch.randn(N, D, requires_grad=True)
adj = torch.eye(N) + 0.1 * torch.ones(N, N)
adj_norm = adj / adj.sum(dim=1, keepdim=True)

dec = SpatialPottsDEC(num_clusters=K, latent_dim=D)
q, p, kl_loss = dec(z, adj_norm)
print("q shape:", q.shape)
print("p shape:", p.shape)
print("kl_loss:", kl_loss.item())

# Test backward
kl_loss.backward()
print("Grad on z norm:", z.grad.norm().item())
print("Grad on cluster_centers norm:", dec.cluster_centers.grad.norm().item())
assert not torch.isnan(kl_loss), "KL loss is NaN!"
assert z.grad is not None, "z.grad is None!"
assert dec.cluster_centers.grad is not None, "cluster_centers.grad is None!"
print("SpatialPottsDEC test passed successfully!")
