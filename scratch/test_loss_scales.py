import torch
import torch.nn.functional as F

# Simulate Lymph Node A1: N=3484, RNA=3000, ADT=31, latent=64
N = 3484
d_rna = 3000
d_adt = 31
latent_dim = 64

torch.manual_seed(42)

# Random normalized representations
fused_z = torch.randn(N, latent_dim)
pro = torch.randn(N, latent_dim)
x_rna = torch.rand(N, d_rna)
x_adt = torch.rand(N, d_adt)

# Linear decoder simulation
w_rna_to_aux = torch.randn(latent_dim, d_adt)
w_aux_to_rna = torch.randn(latent_dim, d_rna)

pred_aux = fused_z @ w_rna_to_aux
pred_rna = pro @ w_aux_to_rna

mse_aux = F.mse_loss(x_adt, pred_aux).item()
mse_rna = F.mse_loss(x_rna, pred_rna).item()
l_cycle = mse_aux + mse_rna

print(f"Cycle loss: mse_aux={mse_aux:.2f}, mse_rna={mse_rna:.2f}, total l_cycle={l_cycle:.2f}")

# Check sparse spatial contrastive loss vs dense spatial loss
# Suppose 15 neighbors per spot
src = torch.randint(0, N, (15 * N,))
dst = torch.randint(0, N, (15 * N,))

emb_norm = F.normalize(fused_z, p=2, dim=1)
pos_sim = torch.sum(emb_norm[src] * emb_norm[dst], dim=1)
pos_loss = -torch.log(torch.sigmoid(pos_sim) + 1e-10).mean().item()

neg_src = torch.randint(0, N, (src.size(0),))
neg_dst = torch.randint(0, N, (src.size(0),))
neg_sim = torch.sum(emb_norm[neg_src] * emb_norm[neg_dst], dim=1)
neg_loss = -torch.log(1.0 - torch.sigmoid(neg_sim) + 1e-10).mean().item()
l_sparse = (pos_loss + neg_loss) / 2.0

print(f"Sparse contrastive loss: {l_sparse:.4f}, multiplied by gamma(10.0) = {10.0 * l_sparse:.4f}")

# Check original dense spatial regularization
edge_index = torch.stack([src, dst])
edge_weight = torch.ones(src.size(0))
graph_nei = torch.sparse_coo_tensor(edge_index, edge_weight, size=(N, N)).to_dense()
graph_neg = 1.0 - graph_nei
# cosine similarity
mat = emb_norm @ emb_norm.T
sim_mat = torch.sigmoid(mat)
neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean().item()
neg_loss_dense = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean().item()
l_dense = -(neigh_loss + neg_loss_dense) / 2.0
print(f"Dense spatial loss: {l_dense:.4f}, multiplied by gamma(10.0) = {10.0 * l_dense:.4f}")
