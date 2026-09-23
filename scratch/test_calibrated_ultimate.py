import torch
import torch.nn as nn
import torch.nn.functional as F

class TestModel(nn.Module):
    def __init__(self, in_channels=3000, q_dim=31, out_channels=64):
        super().__init__()
        self.deconv_joint = nn.Linear(out_channels, in_channels + q_dim)
        self.deconv_rna = nn.Linear(out_channels, in_channels)
        self.deconv_aux = nn.Linear(out_channels, q_dim)
        
        # Cycle decoders
        self.deconv_rna_to_aux = nn.Sequential(
            nn.Linear(out_channels, 64),
            nn.ReLU(),
            nn.Linear(64, q_dim)
        )
        self.deconv_aux_to_rna = nn.Sequential(
            nn.Linear(out_channels, 64),
            nn.ReLU(),
            nn.Linear(64, in_channels)
        )
        
    def forward(self, z_fused, z_aux):
        return self.deconv_joint(z_fused), self.deconv_rna(z_fused), self.deconv_aux(z_aux)

def test_losses(dataset_name, N, d_rna, d_aux):
    torch.manual_seed(42)
    x_rna = torch.randn(N, d_rna)
    x_aux = torch.randn(N, d_aux)
    z_fused = torch.randn(N, 64, requires_grad=True)
    z_aux = torch.randn(N, 64, requires_grad=True)
    
    model = TestModel(d_rna, d_aux)
    
    # 1. Reconstructions
    pred_joint, pred_rna, pred_aux_self = model(z_fused, z_aux)
    combined = torch.cat([x_rna, x_aux], dim=1)
    l_rec = F.mse_loss(combined, pred_joint)
    l_sim = F.mse_loss(x_rna, pred_rna)
    l_aux = F.mse_loss(x_aux, pred_aux_self)
    
    # 2. Metric Alignment
    fused_norm = F.normalize(z_fused, p=2, dim=1)
    aux_norm = F.normalize(z_aux, p=2, dim=1)
    l_align = (1.0 - torch.sum(fused_norm * aux_norm, dim=1)).mean()
    
    # 3. Calibrated Variance-Normalized Cycle Imputation
    pred_cycle_aux = model.deconv_rna_to_aux(z_fused)
    pred_cycle_rna = model.deconv_aux_to_rna(z_aux)
    
    var_aux = torch.var(x_aux) + 1e-4
    var_rna = torch.var(x_rna) + 1e-4
    l_cycle_aux = F.mse_loss(x_aux, pred_cycle_aux) / var_aux
    l_cycle_rna = F.mse_loss(x_rna, pred_cycle_rna) / var_rna
    
    alpha_aux_to_rna = min(1.0, d_aux / 100.0)
    l_cycle = l_cycle_aux + alpha_aux_to_rna * l_cycle_rna
    
    # 4. Dense Graph Spatial Regularization (Topology-Safe)
    # 15 neighbors per node
    src = torch.randint(0, N, (15 * N,))
    dst = torch.randint(0, N, (15 * N,))
    edge_index = torch.stack([src, dst])
    graph_nei = torch.sparse_coo_tensor(edge_index, torch.ones(src.size(0)), size=(N, N)).to_dense()
    graph_neg = 1.0 - graph_nei
    
    mat = torch.matmul(fused_norm, fused_norm.T)
    sim_mat = torch.sigmoid(mat)
    neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
    neg_loss = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
    l_spatial = -(neigh_loss + neg_loss) / 2.0
    
    # Total loss with calibrated weights
    rec_term = 25.0 * (l_rec + l_sim + l_aux)
    spatial_term = 10.0 * l_spatial
    align_term = 0.5 * l_align
    cycle_term = 0.05 * l_cycle
    
    total = rec_term + spatial_term + align_term + cycle_term
    total.backward()
    
    print(f"=== {dataset_name} ===")
    print(f"  Rec term:     {rec_term.item():.4f}")
    print(f"  Spatial term: {spatial_term.item():.4f}")
    print(f"  Align term:   {align_term.item():.4f}")
    print(f"  Cycle term:   {cycle_term.item():.4f} (l_cycle_aux={l_cycle_aux.item():.2f}, l_cycle_rna={l_cycle_rna.item():.2f}, alpha={alpha_aux_to_rna:.2f})")
    print(f"  Total Loss:   {total.item():.4f}")
    print(f"  Grad Norm (z_fused): {z_fused.grad.norm().item():.4f}")
    print(f"  Grad Norm (z_aux):   {z_aux.grad.norm().item():.4f}")

test_losses("Lymph Node A1 (N=3484, RNA=3000, ADT=31)", 3484, 3000, 31)
test_losses("Mouse Brain E15 (N=3000, RNA=3000, ATAC=50)", 3000, 3000, 50)
