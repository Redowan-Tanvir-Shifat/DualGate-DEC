import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from scipy.spatial.distance import pdist

print("=== Testing Principled DEC Fixes ===")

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
        q = q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)
        return q

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)
        spatial_consensus = torch.mm(spatial_adj_norm, q)
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        p_final = p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)
        return p_final

    def forward(self, z: torch.Tensor, p_target: torch.Tensor):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean')
        return q, kl_loss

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
                 beta=25.0, gamma=10.0, delta=1.0, lambda_dec=1.0, lambda_spatial=0.15, dropout=0.0):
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

        # In Stage 2, slightly temper reconstruction loss to let DEC sharpen clusters
        beta_curr = self.beta if stage == 1 else (self.beta * 0.2)
        rec_term = beta_curr * (l_rec + l_sim + l_dist + l_aux)
        spatial_term = self.gamma * l_spatial
        reg_term = self.delta * reg_loss

        total_loss = rec_term + spatial_term + reg_term
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss

        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)


# Generate well-separated clustered benchmark data
torch.manual_seed(42)
np.random.seed(42)
N = 300
K = 5
InRNA = 150
InAux = 20

# Create 5 distinct spatial domains
gt_labels = np.random.randint(0, K, size=N)
centers_rna = np.random.randn(K, InRNA) * 3.0
centers_aux = np.random.randn(K, InAux) * 3.0

x_rna_np = np.zeros((N, InRNA), dtype=np.float32)
x_aux_np = np.zeros((N, InAux), dtype=np.float32)
for i in range(N):
    c = gt_labels[i]
    x_rna_np[i] = centers_rna[c] + np.random.randn(InRNA) * 0.5
    x_aux_np[i] = centers_aux[c] + np.random.randn(InAux) * 0.5

# Spatial positions: clustered in 2D
positions = np.zeros((N, 2))
pos_centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]], dtype=float)
for i in range(N):
    positions[i] = pos_centers[gt_labels[i]] + np.random.randn(2) * 1.5

from sklearn.neighbors import kneighbors_graph
adj = kneighbors_graph(positions, n_neighbors=10, mode='connectivity', include_self=False).toarray()
adj = np.maximum(adj, adj.T)
dist_edge_index = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.long)
dist_edge_weight = torch.ones(dist_edge_index.size(1), dtype=torch.float)

from sklearn.metrics.pairwise import cosine_similarity
sim_mat = cosine_similarity(x_rna_np)
sim_adj = (sim_mat > np.percentile(sim_mat, 90)).astype(int)
np.fill_diagonal(sim_adj, 0)
sim_edge_index = torch.tensor(np.array(np.nonzero(sim_adj)), dtype=torch.long)
sim_edge_weight = torch.tensor(sim_mat[sim_adj > 0], dtype=torch.float)

common_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist())).intersection(
    set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
)
if len(common_edges) == 0:
    common_edge_index = dist_edge_index[:, :50]
    common_edge_weight = torch.ones(50)
else:
    common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long)
    common_edge_weight = torch.ones(common_edge_index.size(1))

data = Data()
data.x_RNA = torch.tensor(x_rna_np)
data.x_ADT = torch.tensor(x_aux_np)
data.sim_edge_index = sim_edge_index
data.sim_edge_weight = sim_edge_weight
data.dist_edge_index = dist_edge_index
data.dist_edge_weight = dist_edge_weight
data.common_edge_index = common_edge_index
data.common_edge_weight = common_edge_weight

spatial_dense = torch.tensor(adj, dtype=torch.float32) + torch.eye(N)
spatial_adj_norm = spatial_dense / spatial_dense.sum(dim=1, keepdim=True)

model = ASTRA_v1_DEC(in_channels=InRNA, hidden_channels=128, out_channels=64, q_dim=InAux, num_clusters=K)
optimizer_stage1 = torch.optim.Adam(model.parameters(), lr=1e-3)

# ----------------------------------------------------
# STAGE 1: Pre-training (25 epochs)
# ----------------------------------------------------
best_sil_stage1 = -1.0
best_model_state_stage1 = None
best_emb_stage1 = None

for ep in range(25):
    model.train()
    optimizer_stage1.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro = model(data, compute_dec=False)
    loss, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
    loss.backward()
    optimizer_stage1.step()

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_eval, _ = model(data, compute_dec=False)
        emb = fused_pro_eval.numpy()

    km = KMeans(n_clusters=K, n_init=5, random_state=42).fit(emb)
    sil = silhouette_score(emb, km.labels_)
    ari = adjusted_rand_score(gt_labels, km.labels_)

    if sil > best_sil_stage1:
        best_sil_stage1 = sil
        best_model_state_stage1 = copy.deepcopy(model.state_dict())
        best_emb_stage1 = emb.copy()

    if (ep + 1) % 5 == 0:
        print(f"Stage 1 Ep {ep+1:2d} | Sil: {sil:.4f} | ARI: {ari:.4f} | Best Sil: {best_sil_stage1:.4f}")

print(f"\nStage 1 Peak Sil: {best_sil_stage1:.4f}")

# ----------------------------------------------------
# BRIDGE: Restore best Stage 1 model weights and initialize prototypes
# ----------------------------------------------------
model.load_state_dict(best_model_state_stage1)
model.eval()
with torch.no_grad():
    _, _, _, fused_pro_best, _ = model(data, compute_dec=False)
    best_emb_aligned = fused_pro_best.numpy()

km_init = KMeans(n_clusters=K, n_init=20, random_state=42).fit(best_emb_aligned)
model.init_cluster_centers(km_init.cluster_centers_)
c = model.dec.cluster_centers.detach().numpy()
print(f"Cluster centers initialized. Pairwise distance mean: {pdist(c).mean():.4f}")

# ----------------------------------------------------
# STAGE 2: DEC Fine-Tuning with Periodic P update & lr=1e-4
# ----------------------------------------------------
optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=1e-4)
update_interval = 5
p_target = None

best_sil_stage2 = best_sil_stage1
best_ari_stage2 = 0.0

print("\n--- Running Stage 2 (DEC Fine-Tuning) ---")
for ep in range(30):
    model.train()
    # Periodic target distribution update
    if ep % update_interval == 0:
        with torch.no_grad():
            _, _, _, fused_pro_curr, _ = model(data, compute_dec=False)
            q_curr = model.dec.compute_q(fused_pro_curr)
            p_target = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

    optimizer_stage2.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss = model(data, compute_dec=True, p_target=p_target)
    loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    optimizer_stage2.step()

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_eval, _ = model(data, compute_dec=False)
        q_eval = model.dec.compute_q(fused_pro_eval)
        emb = fused_pro_eval.numpy()
        preds = q_eval.argmax(dim=1).numpy()

    sil = silhouette_score(emb, preds)
    ari = adjusted_rand_score(gt_labels, preds)
    c_dist = pdist(model.dec.cluster_centers.detach().numpy()).mean()

    if sil > best_sil_stage2:
        best_sil_stage2 = sil
        best_ari_stage2 = ari

    if (ep + 1) % 5 == 0 or ep < 5:
        print(f"DEC Ep {ep+1:2d} | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil(q): {sil:.4f} | ARI: {ari:.4f} | C_dist: {c_dist:.4f} | Peak Stage 2 Sil: {best_sil_stage2:.4f}")

print("\n=== SUMMARY ===")
print(f"Stage 1 Best Silhouette: {best_sil_stage1:.4f}")
print(f"Stage 2 Best Silhouette: {best_sil_stage2:.4f}")
print(f"Stage 2 Improvement: {best_sil_stage2 - best_sil_stage1:+.4f}")
