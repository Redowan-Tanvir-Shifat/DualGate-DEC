# ==============================================================================
# ASTRA: Upgraded Spatial Multi-Omics Pipeline (Universal Colab & Local Runner)
# ==============================================================================
#
# GOOGLE COLAB QUICK SETUP:
# If running in Google Colab, execute this in a code cell first:
# ------------------------------------------------------------------------------
# !pip install -q scanpy anndata scikit-misc rpy2 "gdown>=5.1.0" torch_geometric
# !R -e "if (!requireNamespace('mclust', quietly=TRUE)) install.packages('mclust', repos='https://cloud.r-project.org')"
# ------------------------------------------------------------------------------

# 1. Environment & Package Setup
import os
import sys
import random
import argparse
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score
)
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
import anndata

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, GCNConv

# Setup R / rpy2 for mclust (Lazy Initialization)
_R_MCLUST_INITIALIZED = False

def init_r_mclust():
    global _R_MCLUST_INITIALIZED
    if _R_MCLUST_INITIALIZED:
        return True
    
    if 'R_HOME' not in os.environ and os.path.exists('/usr/lib/R'):
        os.environ['R_HOME'] = '/usr/lib/R'
        os.environ['PATH'] = '/usr/lib/R/bin:' + os.environ['PATH']

    try:
        import rpy2.robjects as robjects
        robjects.r.options(warn=-1)
        robjects.r('''
        if (!requireNamespace("mclust", quietly = TRUE)) {
            try(install.packages("mclust", repos="https://cloud.r-project.org"), silent=TRUE)
        }
        suppressMessages(library(mclust))
        ''')
        _R_MCLUST_INITIALIZED = True
        return True
    except Exception as e:
        print(f"[Notice] R / rpy2 setup notice: {e}. Fallback to KMeans will be used if mclust is unavailable.")
        return False

# ==============================================================================
# 2. Advanced Preprocessing Pipeline
# ==============================================================================

def clr_normalize_each_cell(adata, inplace=True):
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))

    if not inplace:
        adata = adata.copy()

    X = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
    adata.X = np.apply_along_axis(seurat_clr, 1, X)
    return adata

def preprocess_atac_lsi(adata, n_components=50):
    """TF-IDF followed by SVD (LSI) with sequencing depth component removal."""
    X = adata.X
    idf = X.shape[0] / (np.array(X.sum(axis=0)).flatten() + 1e-12)
    if sp.issparse(X):
        tf = X.multiply(1.0 / (np.array(X.sum(axis=1)).flatten()[:, None] + 1e-12))
        tfidf_mat = sp.csr_matrix(tf.multiply(idf))
    else:
        tf = X / (X.sum(axis=1, keepdims=True) + 1e-12)
        tfidf_mat = tf * idf

    from sklearn.utils.extmath import randomized_svd
    u, s, vt = randomized_svd(tfidf_mat, n_components=n_components, random_state=42)
    lsi_feat = u[:, 1:] * s[1:]  # Exclude first component (depth-correlated)
    lsi_feat = (lsi_feat - lsi_feat.mean(axis=0)) / (lsi_feat.std(axis=0) + 1e-12)
    return lsi_feat

def preprocess_universal(adata_RNA, adata_omics2, dataset_name, hvg=3000):
    """Harmonized multi-modal preprocessing with duplicate handling and fallback."""
    # Ensure unique variable names across datasets
    adata_RNA.var_names_make_unique()
    adata_omics2.var_names_make_unique()

    # Align common cells between RNA and auxiliary modality
    common_cells = adata_RNA.obs_names.intersection(adata_omics2.obs_names)
    if len(common_cells) < len(adata_RNA.obs_names) or len(common_cells) < len(adata_omics2.obs_names):
        adata_RNA = adata_RNA[common_cells].copy()
        adata_omics2 = adata_omics2[common_cells].copy()

    # RNA preprocessing
    sc.pp.filter_genes(adata_RNA, min_cells=10)
    n_hvg = min(hvg, adata_RNA.n_vars)

    try:
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=n_hvg)
    except Exception as e:
        print(f"[Notice] seurat_v3 HVG selection notice ({e}). Falling back to 'seurat' flavor.")
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat", n_top_genes=n_hvg)

    if 'log1p' not in adata_RNA.uns:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)

    RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
    if sp.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    # Auxiliary modality processing
    if dataset_name.startswith("10x"):
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
    else:
        ADT_expression = preprocess_atac_lsi(adata_omics2, n_components=min(50, adata_omics2.shape[1]))

    return RNA_expression, ADT_expression, adata_RNA, adata_omics2

# ==============================================================================
# 3. Graph Construction with Safe Shared-Edge Scaffold
# ==============================================================================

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
    """Constructs spatial proximity, PCA-denoised RNA similarity, and connected shared-edge topologies."""
    # RNA feature similarity via PCA (denoised)
    pca_dim = min(50, RNA_expression.shape[1] - 1)
    rna_pca = PCA(n_components=pca_dim, random_state=42).fit_transform(RNA_expression)
    nbrs_rna = NearestNeighbors(n_neighbors=num_neighbors + 1, metric='cosine').fit(rna_pca)
    distances_rna, indices_rna = nbrs_rna.kneighbors(rna_pca)

    sim_src, sim_dst = [], []
    for i in range(len(RNA_expression)):
        for j in indices_rna[i][1:]:
            sim_src.extend([i, j])
            sim_dst.extend([j, i])
    sim_edges = set(zip(sim_src, sim_dst))

    # Spatial proximity graph
    knn_spatial = kneighbors_graph(cell_positions, n_neighbors=num_neighbors, mode='distance', include_self=False)
    knn_spatial = knn_spatial.maximum(knn_spatial.T)
    dist_edges = set(zip(*knn_spatial.nonzero()))

    # Edge Intersection
    common_edges = sim_edges.intersection(dist_edges)

    # Edge safety check: prevent isolated spots
    all_nodes = set(range(len(cell_positions)))
    connected_nodes = set([u for u, v in common_edges])
    isolated_nodes = all_nodes - connected_nodes

    # Add closest spatial neighbor for isolated spots
    nbrs_spatial = NearestNeighbors(n_neighbors=2, metric='euclidean').fit(cell_positions)
    _, s_idx = nbrs_spatial.kneighbors(cell_positions)
    for node in isolated_nodes:
        neighbor = s_idx[node][1]
        common_edges.add((node, neighbor))
        common_edges.add((neighbor, node))

    # Prepare PyTorch Tensors
    sim_edge_arr = np.array(list(sim_edges)).T
    dist_edge_arr = np.array(list(dist_edges)).T
    common_edge_arr = np.array(list(common_edges)).T

    sim_edge_index = torch.tensor(sim_edge_arr, dtype=torch.long).to(device)
    dist_edge_index = torch.tensor(dist_edge_arr, dtype=torch.long).to(device)
    common_edge_index = torch.tensor(common_edge_arr, dtype=torch.long).to(device)

    sim_edge_weight = torch.ones(sim_edge_index.size(1), dtype=torch.float).to(device)
    dist_edge_weight = torch.ones(dist_edge_index.size(1), dtype=torch.float).to(device)
    common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float).to(device)

    x_RNA = torch.tensor(RNA_expression, dtype=torch.float).to(device)
    x_ADT = torch.tensor(ADT_expression, dtype=torch.float).to(device)

    return DualGraphData(
        x_RNA, x_ADT,
        sim_edge_index, sim_edge_weight,
        dist_edge_index, dist_edge_weight,
        common_edge_index, common_edge_weight
    )

# ==============================================================================
# 4. Neural Architecture with Attention & Decoupled Reconstruction
# ==============================================================================

class ResGATLayer(nn.Module):
    """Graph Attention Layer with Residual Skip Connections and LayerNorm."""
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.1):
        super().__init__()
        self.conv = GATv2Conv(in_dim, out_dim // heads, heads=heads, dropout=dropout)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.conv(x, edge_index)
        return self.dropout(self.norm(F.elu(h) + self.res(x)))

class GatedMultimodalFusion(nn.Module):
    """Dynamic Gating Mechanism for Cross-Modal Integration."""
    def __init__(self, out_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * out_channels, out_channels),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, z_anchor, z_aux):
        concat = torch.cat([z_anchor, z_aux], dim=-1)
        alpha = self.gate(concat)
        fused = alpha * z_anchor + (1.0 - alpha) * z_aux
        return self.norm(fused)

class ImprovedDual(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q, num_clusters,
                 beta=1.0, gamma=0.5, delta=1e-4, dropout=0.1):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.num_clusters = num_clusters
        self.in_channels = in_channels
        self.q = q

        # Encoders
        self.rna_sim_enc = ResGATLayer(in_channels, out_channels, heads=4, dropout=dropout)
        self.rna_dist_enc = ResGATLayer(in_channels, out_channels, heads=4, dropout=dropout)
        self.aux_enc = ResGATLayer(q, out_channels, heads=4, dropout=dropout)

        # Inside-Out Hierarchical Fusion
        self.rna_fusion = nn.Sequential(
            nn.Linear(2 * out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU()
        )
        self.multimodal_fusion = GatedMultimodalFusion(out_channels)

        # Independent Decoupled Decoders
        self.rna_decoder = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, in_channels)
        )
        self.aux_decoder = nn.Sequential(
            nn.Linear(out_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, q)
        )
        self.joint_decoder = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, in_channels + q)
        )

    def forward(self, data):
        # 1. Intra-modality RNA encoding
        z_sim = self.rna_sim_enc(data.x_RNA, data.sim_edge_index)
        z_dist = self.rna_dist_enc(data.x_RNA, data.dist_edge_index)
        z_rna = self.rna_fusion(torch.cat([z_sim, z_dist], dim=-1))

        # 2. Shared-edge auxiliary encoding
        z_aux = self.aux_enc(data.x_ADT, data.common_edge_index)

        # 3. Gated fusion
        z_final = self.multimodal_fusion(z_rna, z_aux)

        return z_sim, z_dist, z_rna, z_aux, z_final

    def sample_infonce_loss(self, z, pos_edge_index, num_neg_samples=64, temperature=0.15):
        """Edge-Sampled InfoNCE Spatial Contrastive Loss."""
        z_norm = F.normalize(z, p=2, dim=1)
        src, dst = pos_edge_index[0], pos_edge_index[1]

        pos_sim = torch.sum(z_norm[src] * z_norm[dst], dim=-1, keepdim=True) / temperature

        N = z.size(0)
        neg_idx = torch.randint(0, N, (src.size(0), num_neg_samples), device=z.device)
        neg_z = z_norm[neg_idx]
        neg_sim = torch.bmm(neg_z, z_norm[src].unsqueeze(-1)).squeeze(-1) / temperature

        logits = torch.cat([pos_sim, neg_sim], dim=1)
        labels = torch.zeros(src.size(0), dtype=torch.long, device=z.device)
        return F.cross_entropy(logits, labels)

    def compute_losses(self, data, z_sim, z_dist, z_rna, z_aux, z_final):
        # Reconstruction losses
        rec_rna = F.mse_loss(self.rna_decoder(z_rna), data.x_RNA)
        rec_aux = F.mse_loss(self.aux_decoder(z_aux), data.x_ADT)

        raw_joint = torch.cat([data.x_RNA, data.x_ADT], dim=-1)
        rec_joint = F.mse_loss(self.joint_decoder(z_final), raw_joint)
        l_recon = rec_rna + rec_aux + rec_joint

        # Spatial InfoNCE Regularization
        l_spatial = self.sample_infonce_loss(z_final, data.dist_edge_index)

        # Parameter L2 regularizer
        l_reg = sum(p.pow(2.0).sum() for p in self.parameters())

        total_loss = self.beta * l_recon + self.gamma * l_spatial + self.delta * l_reg
        return total_loss, l_recon

# ==============================================================================
# 5. Clustering and Evaluation
# ==============================================================================

def mclust_R(embeddings, num_cluster, random_seed=42):
    """Gaussian Mixture Modeling via R's mclust with automated fallback."""
    np.random.seed(random_seed)
    if init_r_mclust():
        try:
            from sklearn.decomposition import PCA
            if embeddings.shape[1] > 20:
                embeddings = PCA(n_components=20, random_state=random_seed).fit_transform(embeddings)

            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri, default_converter
            from rpy2.robjects.conversion import localconverter
            robjects.r.library("mclust")
            robjects.r["set.seed"](random_seed)
            df = pd.DataFrame(embeddings, columns=[f'PC{i+1}' for i in range(embeddings.shape[1])])
            with localconverter(default_converter + pandas2ri.converter):
                res = robjects.r["Mclust"](df, G=num_cluster, modelNames="EEE")
            if res is not None:
                if hasattr(res, 'rx2'):
                    return np.array(res.rx2('classification')).astype(int)
                elif hasattr(res, 'names') and 'classification' in res.names:
                    return np.array(res['classification']).astype(int)
        except Exception as e:
            print(f"[Notice] mclust notice ({e}). Falling back to KMeans.")

    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_cluster, n_init=10, random_state=random_seed).fit_predict(embeddings)

def cluster_embeddings(embeddings, num_clusters, method='mclust', random_seed=42):
    if method == 'mclust':
        return mclust_R(embeddings, num_clusters, random_seed=random_seed)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_clusters, n_init=10, random_state=random_seed).fit_predict(embeddings)

# ==============================================================================
# 6. Training Pipeline (Unsupervised Convergence Protocol)
# ==============================================================================

def train_model(model, data, epochs=350, lr=1e-3, num_clusters=10, tool='mclust', seed=42):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()

    print(f"Training unsupervised model across {epochs} epochs...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        z_sim, z_dist, z_rna, z_aux, z_final = model(data)
        loss, l_rec = model.compute_losses(data, z_sim, z_dist, z_rna, z_aux, z_final)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        if (epoch + 1) % 50 == 0 or epoch == 0 or (epoch + 1) == epochs:
            print(f"Epoch {epoch + 1:3d}/{epochs} | Total Loss: {loss.item():.4f} | Recon: {l_rec.item():.4f}")

    # Final Inference (Single Pass)
    model.eval()
    with torch.no_grad():
        z_sim, z_dist, z_rna, z_aux, final_embeddings = model(data)
        final_embeddings_np = final_embeddings.cpu().numpy()
        # Decode RNA expression using the trained RNA decoder
        imputed_rna = model.rna_decoder(z_rna).cpu().numpy()

    print(f"\nClustering final embeddings using '{tool}'...")
    final_labels = cluster_embeddings(final_embeddings_np, num_clusters, method=tool, random_seed=seed)
    return final_embeddings_np, final_labels, imputed_rna

# ==============================================================================
# 7. Multi-Dataset Execution and Benchmarking Loop
# ==============================================================================

def set_seed(seed=2024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

CHOICES = [
    ("10x_human_lymph_node_A1", "https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC"),
    ("10x_human_lymph_node_D1", "https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz"),
    ("Mouse_Brain_E11_S1", "https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo"),
    ("Mouse_Brain_E13_S1", "https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud"),
    ("Mouse_Brain_E15_S1", "https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD"),
    ("Mouse_Brain_E18_S1", "https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB"),
]

# ==============================================================================
# Global Parameters & Configuration (Edit Directly Here)
# ==============================================================================
DATASET_INDICES = [0]       # Choose indices to run: e.g. [0], [0, 1, 2], or list(range(len(CHOICES)))
SEEDS = [42, 0, 1, 7, 123]  # Random seeds for multi-run benchmarking
TOOL = 'mclust'             # Clustering tool: 'mclust' (recommended) or 'kmeans'
EPOCHS = 350                # Training epochs per seed
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = "data"           # Directory where datasets are stored
OUTPUT_DIR = "results"      # Directory to save results and marker genes
HVG = 3000                  # Number of highly variable genes

def resolve_dataset_files(base_dir, dataset_name, folder_url):
    """
    Locates or downloads dataset files, handling nested gdown folders and local paths.
    """
    is_10x = dataset_name.startswith("10x")
    aux_filename = "adata_ADT.h5ad" if is_10x else "adata_ATAC.h5ad"
    anno_filename = "annotation.csv" if is_10x else "anno.csv"
    gt_col = "manual-anno" if is_10x else "cluster"

    # Search candidates locally
    search_dirs = [
        os.path.join(base_dir, dataset_name),
        os.path.join(base_dir, "6_Datasets", dataset_name),
        os.path.join("data", dataset_name),
        os.path.join("data", "6_Datasets", dataset_name),
        os.path.join("..", "data", dataset_name),
        os.path.join("..", "data", "6_Datasets", dataset_name),
    ]

    for d in search_dirs:
        r_p = os.path.join(d, "adata_RNA.h5ad")
        a_p = os.path.join(d, aux_filename)
        an_p = os.path.join(d, anno_filename)
        if os.path.exists(r_p) and os.path.exists(a_p) and os.path.exists(an_p):
            print(f"[Dataset] Located local files in: {d}")
            return r_p, a_p, an_p, gt_col

    # If not found locally, download using gdown
    target_dir = os.path.join(base_dir, dataset_name)
    os.makedirs(target_dir, exist_ok=True)
    print(f"[Dataset] Downloading files for {dataset_name} to {target_dir}...")

    gdown_cmd = f'gdown --folder "{folder_url}" -O "{target_dir}" --remaining-ok'
    os.system(gdown_cmd)

    # Search recursively in case gdown placed files in a nested folder
    for root, _, files in os.walk(target_dir):
        if "adata_RNA.h5ad" in files and aux_filename in files and anno_filename in files:
            print(f"[Dataset] Found downloaded files in: {root}")
            return (
                os.path.join(root, "adata_RNA.h5ad"),
                os.path.join(root, aux_filename),
                os.path.join(root, anno_filename),
                gt_col
            )

    raise FileNotFoundError(
        f"Failed to find or download all required files for {dataset_name} in {target_dir}. "
        f"Expected: adata_RNA.h5ad, {aux_filename}, {anno_filename}."
    )

def parse_args():
    parser = argparse.ArgumentParser(description="ASTRA Spatial Multi-Omics Pipeline")
    parser.add_argument("--datasets", type=int, nargs="+", default=DATASET_INDICES, help="Indices of datasets to run (0 to 5)")
    parser.add_argument("--all_datasets", action="store_true", help="Run all 6 benchmark datasets")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs per run")
    parser.add_argument("--tool", type=str, default=TOOL, choices=["mclust", "kmeans"], help="Clustering method")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Random seeds")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR, help="Directory where datasets are stored")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="Directory to save output CSVs")
    parser.add_argument("--hvg", type=int, default=HVG, help="Number of highly variable genes")
    # parse_known_args ensures clean execution inside Jupyter/Colab notebooks
    args, _ = parser.parse_known_args()
    return args

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_indices = list(range(len(CHOICES))) if args.all_datasets else args.datasets
    device = DEVICE
    print(f"[Device] Using device: {device}")

    all_results = []

    for dataset_idx in dataset_indices:
        if dataset_idx < 0 or dataset_idx >= len(CHOICES):
            print(f"[Warning] Invalid dataset index {dataset_idx}, skipping.")
            continue

        dataset_name, folder_url = CHOICES[dataset_idx]
        print("\n" + "=" * 80)
        print(f" DATASET: {dataset_name} (Index: {dataset_idx}) ".center(80, "="))
        print("=" * 80)

        # Resolve paths & download if necessary
        rna_path, aux_path, annotation_path, gt_column = resolve_dataset_files(
            args.data_dir, dataset_name, folder_url
        )

        # Load Data
        adata_RNA = sc.read_h5ad(rna_path)
        adata_aux = sc.read_h5ad(aux_path)
        anno_df = pd.read_csv(annotation_path, index_col=0)

        # Ensure index alignment with ground truth
        common_barcodes = adata_RNA.obs_names.intersection(anno_df.index)
        if len(common_barcodes) < len(adata_RNA.obs_names):
            print(f"[Alignment] Filtering to {len(common_barcodes)} annotated spots.")
            adata_RNA = adata_RNA[common_barcodes].copy()
            adata_aux = adata_aux[common_barcodes].copy()

        adata_RNA.obs['ground_truth'] = anno_df.loc[adata_RNA.obs_names, gt_column].values

        # Multi-modal preprocessing
        RNA_exp, AUX_exp, adata_RNA, adata_aux = preprocess_universal(
            adata_RNA, adata_aux, dataset_name, hvg=args.hvg
        )

        cell_positions = adata_RNA.obsm['spatial']
        graph_data = build_dual_graph(RNA_exp, AUX_exp, cell_positions, device=device)

        num_classes = int(adata_RNA.obs['ground_truth'].dropna().nunique())
        print(f"[Ground Truth] Detected {num_classes} distinct spatial domains.")

        last_embeddings = None
        last_labels = None
        last_imputed_rna = None

        for seed in args.seeds:
            print(f"\n--- Running Seed: {seed} ---")
            set_seed(seed)

            model = ImprovedDual(
                in_channels=RNA_exp.shape[1],
                hidden_channels=256,
                out_channels=64,
                q=AUX_exp.shape[1],
                num_clusters=num_classes,
                beta=1.0,
                gamma=0.5,
                dropout=0.1
            ).to(device)

            embeddings, labels, imputed_rna = train_model(
                model, graph_data, epochs=args.epochs, num_clusters=num_classes, tool=args.tool, seed=seed
            )

            last_embeddings = embeddings
            last_labels = labels
            last_imputed_rna = imputed_rna

            # Unsupervised Ground-Truth Evaluation
            y_true = adata_RNA.obs['ground_truth'].astype(str)
            y_pred = labels.astype(str)

            ari = adjusted_rand_score(y_true, y_pred)
            nmi = normalized_mutual_info_score(y_true, y_pred)
            ami = adjusted_mutual_info_score(y_true, y_pred)
            sil = silhouette_score(embeddings, labels)
            dbi = davies_bouldin_score(embeddings, labels)
            chi = calinski_harabasz_score(embeddings, labels)

            print(f"Seed {seed:3d} Metrics -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | DBI: {dbi:.4f} | CHI: {chi:.2f}")

            res = {
                'dataset': dataset_name,
                'seed': seed,
                'ARI': ari,
                'NMI': nmi,
                'AMI': ami,
                'Silhouette': sil,
                'DBI': dbi,
                'CHI': chi
            }
            all_results.append(res)

            # Progressive autosave after each seed
            df_progress = pd.DataFrame(all_results)
            csv_path = os.path.join(args.output_dir, "ASTRA_benchmark_results.csv")
            df_progress.to_csv(csv_path, index=False)

        # Dataset Summary
        df_summary = pd.DataFrame(all_results)
        d_subset = df_summary[df_summary['dataset'] == dataset_name]
        print("\n" + "-" * 80)
        print(f" Summary for {dataset_name} across {len(args.seeds)} seeds: ")
        print(d_subset[['ARI', 'NMI', 'AMI', 'Silhouette', 'DBI']].describe().loc[['mean', 'std']])
        print("-" * 80)

        # Downstream Marker Gene Discovery on HVG subset
        if last_imputed_rna is not None:
            print(f"\nPerforming downstream marker gene discovery for {dataset_name}...")
            try:
                adata_hvg = adata_RNA[:, adata_RNA.var['highly_variable']].copy()
                adata_hvg.obsm['X_embed'] = last_embeddings
                adata_hvg.obs['spatial_domain'] = last_labels.astype(str)
                adata_hvg.layers['imputed'] = last_imputed_rna

                sc.tl.rank_genes_groups(adata_hvg, groupby='spatial_domain', layer='imputed', method='wilcoxon')
                marker_df = pd.DataFrame(adata_hvg.uns['rank_genes_groups']['names']).head(10)
                print(f"\nTop 10 Domain-Specific Marker Genes for {dataset_name}:")
                print(marker_df)

                marker_csv = os.path.join(args.output_dir, f"ASTRA_markers_{dataset_name}.csv")
                marker_df.to_csv(marker_csv, index=False)
                print(f"[Saved] Marker genes saved to: {marker_csv}")
            except Exception as e:
                print(f"[Notice] Marker gene discovery notice: {e}")

    final_csv = os.path.join(args.output_dir, "ASTRA_benchmark_results.csv")
    print(f"\n[Completed] Full benchmark metrics successfully saved to: {final_csv}")

if __name__ == "__main__":
    main()