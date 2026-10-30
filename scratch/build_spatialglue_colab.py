import json
import ast
import os

print("Building spatialGlue_Colab.ipynb...")

cells = []

# ==============================================================================
# Cell 0: Markdown Header
# ==============================================================================
c0_md = """## **SpatialGlue:** Spatial Multi-Omics Graph Neural Network with Dual-Attention Integration

> **Paper Reference**: Long, Y., Kok, S.H., et al. *"Spatially informed clustering, integration, and deconvolution of spatial multi-omics data with SpatialGlue."* **Nature Methods** (2024).  
> **Hardware Acceleration**: In Google Colab, select **Runtime > Change runtime type > T4 GPU** before executing."""

cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [line + "\n" for line in c0_md.split("\n")]
})

# ==============================================================================
# Cell 1: Global Configuration & Hyperparameter Initialization (SpatialGlue)
# ==============================================================================
c1_code = """# Cell 1: Global Configuration & Hyperparameter Initialization (SpatialGlue)
import os

# 1. Dataset Selection: Choose indices to benchmark
# 0: Lymph_Node_A1, 1: Lymph_Node_D1, 2: Mouse_Brain_E11, 3: Mouse_Brain_E13, 4: Mouse_Brain_E15, 5: Mouse_Brain_E18
DATASET_INDICES = [0, 1, 2, 3, 4, 5]       # Choose datasets: [0], [0, 1], or all [0, 1, 2, 3, 4, 5]

# 2. Benchmark Seeds (Standard multi-seed protocol)
SEEDS = [42, 0, 7, 123, 1234, 2022, 2023, 2024, 1337]  # Benchmark seeds (9-seed protocol)

# 3. Clustering & Architecture Parameters
TOOL = 'mclust'                            # Clustering method ('mclust' with automatic KMeans fallback)
DIM_OUTPUT = 64                            # Latent representation dimension
LR = 1e-4                                  # Learning rate (paper standard: 0.0001)
WEIGHT_DECAY = 0.00                        # Weight decay
EVAL_INTERVAL = 10                         # Silhouette evaluation interval

# 4. Output Directory & Structured Subdirectories
OUTPUT_DIR = "SpatialGlue_outputs"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers")

for d in [OUTPUT_DIR, RESULTS_DIR, VISUALS_DIR, BIOMARKERS_DIR]:
    os.makedirs(d, exist_ok=True)

print("="*75)
print(" SpatialGlue: Global Configuration Initialized Successfully")
print("="*75)
print(f" * Datasets Selected : {DATASET_INDICES}")
print(f" * Seeds ({len(SEEDS)} Total)    : {SEEDS}")
print(f" * Clustering Tool   : {TOOL}")
print(f" * Learning Rate     : {LR} | Output Dim: {DIM_OUTPUT}")
print(f" * Root Output Dir   : '{OUTPUT_DIR}/'")
print(f"   |-- Results Dir   : '{RESULTS_DIR}/' (CSVs & AnnData objects)")
print(f"   |-- Visuals Dir   : '{VISUALS_DIR}/' (Publication 300 DPI figures)")
print(f"   +-- Biomarkers Dir: '{BIOMARKERS_DIR}/' (Marker genes & pathways)")
print("="*75 + "\\n")"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c1_code.split("\n")]
})

# ==============================================================================
# Cell 2: Environment & Package Installation in Colab
# ==============================================================================
c2_code = """# Cell 2: Environment & Package Installation in Colab
!pip install -q scanpy anndata scikit-misc rpy2 "gdown>=5.1.0"
!R -e "if (!requireNamespace('mclust', quietly=TRUE)) install.packages('mclust', repos='https://cloud.r-project.org')\""""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c2_code.split("\n")]
})

# ==============================================================================
# Cell 3: Imports & Environment Configuration
# ==============================================================================
c3_code = """# Cell 3: Imports & Environment Configuration
import os
import sys
import copy
import time
import random
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from typing import Optional, Tuple, Dict, List, Union

import sklearn
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    homogeneity_score,
    v_measure_score,
    fowlkes_mallows_score,
    silhouette_score,
    silhouette_samples,
    calinski_harabasz_score,
    davies_bouldin_score
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch.backends import cudnn

import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using compute engine: {device}")
if torch.cuda.is_available():
    print(f"[GPU] Model: {torch.cuda.get_device_name(0)} | Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

def fix_seed(seed=42):
    \"\"\"Set random seed across Python, NumPy, PyTorch, and CUDA for deterministic runs.\"\"\"
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c3_code.split("\n")]
})

# ==============================================================================
# Cell 4: Universal Preprocessing Engine
# ==============================================================================
c4_code = """# Cell 4: Universal Preprocessing Engine (SpatialGlue)
def clr_normalize_each_cell(adata, inplace=True):
    \"\"\"Normalize count vector for each cell using Centered Log-Ratio (CLR).\"\"\"
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))

    if not inplace:
        adata = adata.copy()

    X = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
    adata.X = np.apply_along_axis(seurat_clr, 1, X)
    return adata

def pca(adata, use_reps=None, n_comps=10):
    \"\"\"Dimension reduction with PCA algorithm.\"\"\"
    from sklearn.decomposition import PCA
    pca_model = PCA(n_components=n_comps)
    if use_reps is not None:
        feat_pca = pca_model.fit_transform(adata.obsm[use_reps])
    else:
        feat_pca = pca_model.fit_transform(adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X))
    return feat_pca

def tfidf(X):
    \"\"\"TF-IDF normalization following Seurat approach.\"\"\"
    idf = X.shape[0] / (X.sum(axis=0) + 1e-12)
    if sp.issparse(X):
        tf = X.multiply(1.0 / (X.sum(axis=1) + 1e-12))
        return sp.csr_matrix(tf.multiply(idf))
    else:
        tf = X / (X.sum(axis=1, keepdims=True) + 1e-12)
        return tf * idf

def lsi(adata: ad.AnnData, n_components: int = 51, use_highly_variable: Optional[bool] = None, **kwargs) -> None:
    \"\"\"LSI analysis (TF-IDF + Truncated SVD) following Seurat v3 / SpatialGlue standard.\"\"\"
    import sklearn.preprocessing
    import sklearn.utils.extmath
    if use_highly_variable is None:
        use_highly_variable = "highly_variable" in adata.var
    adata_use = adata[:, adata.var["highly_variable"]] if use_highly_variable else adata
    X = tfidf(adata_use.X)
    X_norm = sklearn.preprocessing.Normalizer(norm="l1").fit_transform(X)
    X_norm = np.log1p(X_norm * 1e4)
    X_lsi = sklearn.utils.extmath.randomized_svd(X_norm, n_components, **kwargs)[0]
    X_lsi -= X_lsi.mean(axis=1, keepdims=True)
    X_lsi /= (X_lsi.std(axis=1, ddof=1, keepdims=True) + 1e-12)
    adata.obsm["X_lsi"] = X_lsi[:, 1:]

def preprocess_spatialglue(adata_RNA: ad.AnnData, adata_aux: ad.AnnData, dataset_name: str):
    \"\"\"Universal SpatialGlue preprocessing across 10x Visium and MISAR-seq datasets.\"\"\"
    adata_RNA = adata_RNA.copy()
    adata_aux = adata_aux.copy()

    adata_RNA.var_names_make_unique()
    adata_aux.var_names_make_unique()

    sc.pp.filter_genes(adata_RNA, min_cells=10)
    if not dataset_name.startswith("10x"):
        sc.pp.filter_cells(adata_RNA, min_genes=200)

    sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata_RNA, target_sum=1e4)
    sc.pp.log1p(adata_RNA)
    sc.pp.scale(adata_RNA)

    adata_RNA_high = adata_RNA[:, adata_RNA.var['highly_variable']]

    if dataset_name.startswith("10x"):
        n_comps = min(adata_aux.n_vars - 1, 35)
        adata_RNA.obsm["feat"] = pca(adata_RNA_high, n_comps=n_comps)
        adata_aux = clr_normalize_each_cell(adata_aux)
        sc.pp.scale(adata_aux)
        adata_aux.obsm["feat"] = pca(adata_aux, n_comps=n_comps)
        data_type = '10x'
        default_epochs = 200
        weight_factors = [1.0, 5.0, 1.0, 10.0]
    else:
        adata_RNA.obsm["feat"] = pca(adata_RNA_high, n_comps=50)
        adata_aux = adata_aux[adata_RNA.obs_names].copy()
        if "X_lsi" not in adata_aux.obsm:
            sc.pp.highly_variable_genes(adata_aux, flavor="seurat_v3", n_top_genes=3000)
            lsi(adata_aux, use_highly_variable=False, n_components=51)
        adata_aux.obsm["feat"] = adata_aux.obsm["X_lsi"][:, :50].copy()
        data_type = 'Spatial-epigenome-transcriptome'
        default_epochs = 1600
        weight_factors = [1.0, 5.0, 1.0, 1.0]

    return adata_RNA, adata_aux, data_type, default_epochs, weight_factors"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c4_code.split("\n")]
})

# ==============================================================================
# Cell 5: Graph Construction & Adjacency Preprocessing
# ==============================================================================
c5_code = """# Cell 5: Multi-Graph Construction & Adjacency Preprocessing
def construct_graph_by_coordinate(cell_position, n_neighbors=3):
    \"\"\"Constructing spatial neighbor graph according to spatial coordinates.\"\"\"
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(cell_position)
    _, indices = nbrs.kneighbors(cell_position)
    x = indices[:, 0].repeat(n_neighbors)
    y = indices[:, 1:].flatten()
    adj = pd.DataFrame(columns=['x', 'y', 'value'])
    adj['x'] = x
    adj['y'] = y
    adj['value'] = np.ones(x.size)
    return adj

def construct_graph_by_feature(adata_omics1, adata_omics2, k=20, mode="connectivity", metric="correlation", include_self=False):
    \"\"\"Constructing feature neighbor graph according to expression profiles.\"\"\"
    feature_graph_omics1 = kneighbors_graph(adata_omics1.obsm['feat'], k, mode=mode, metric=metric, include_self=include_self)
    feature_graph_omics2 = kneighbors_graph(adata_omics2.obsm['feat'], k, mode=mode, metric=metric, include_self=include_self)
    return feature_graph_omics1, feature_graph_omics2

def construct_neighbor_graph(adata_omics1, adata_omics2, datatype='SPOTS', n_neighbors=3):
    \"\"\"Construct neighbor graphs, including feature graph and spatial graph.\"\"\"
    if datatype in ['Stereo-CITE-seq', 'Spatial-epigenome-transcriptome']:
        n_neighbors = 6

    # Omics 1 spatial graph
    cell_position_omics1 = adata_omics1.obsm['spatial']
    adj_omics1 = construct_graph_by_coordinate(cell_position_omics1, n_neighbors=n_neighbors)
    adata_omics1.uns['adj_spatial'] = adj_omics1

    # Omics 2 spatial graph
    cell_position_omics2 = adata_omics2.obsm['spatial']
    adj_omics2 = construct_graph_by_coordinate(cell_position_omics2, n_neighbors=n_neighbors)
    adata_omics2.uns['adj_spatial'] = adj_omics2

    # Feature graphs
    feature_graph_omics1, feature_graph_omics2 = construct_graph_by_feature(adata_omics1, adata_omics2)
    adata_omics1.obsm['adj_feature'] = feature_graph_omics1
    adata_omics2.obsm['adj_feature'] = feature_graph_omics2

    return {'adata_omics1': adata_omics1, 'adata_omics2': adata_omics2}

def transform_adjacent_matrix(adjacent):
    from scipy.sparse import coo_matrix
    n_spot = adjacent['x'].max() + 1
    adj = coo_matrix((adjacent['value'], (adjacent['x'], adjacent['y'])), shape=(n_spot, n_spot))
    return adj

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    \"\"\"Convert a scipy sparse matrix to a torch sparse tensor.\"\"\"
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

def preprocess_graph(adj):
    \"\"\"Normalize adjacency matrix: D^{-1/2} (A + I) D^{-1/2}.\"\"\"
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(np.maximum(rowsum, 1e-12), -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)

def adjacent_matrix_preprocessing(adata_omics1, adata_omics2):
    \"\"\"Converting dense adjacent matrix to sparse adjacent matrix for both modalities.\"\"\"
    # 1. Spatial graphs
    adj_spatial_omics1 = transform_adjacent_matrix(adata_omics1.uns['adj_spatial']).toarray()
    adj_spatial_omics2 = transform_adjacent_matrix(adata_omics2.uns['adj_spatial']).toarray()

    adj_spatial_omics1 = adj_spatial_omics1 + adj_spatial_omics1.T
    adj_spatial_omics1 = np.where(adj_spatial_omics1 > 1, 1, adj_spatial_omics1)
    adj_spatial_omics2 = adj_spatial_omics2 + adj_spatial_omics2.T
    adj_spatial_omics2 = np.where(adj_spatial_omics2 > 1, 1, adj_spatial_omics2)

    adj_spatial_omics1_t = preprocess_graph(adj_spatial_omics1)
    adj_spatial_omics2_t = preprocess_graph(adj_spatial_omics2)

    # 2. Feature graphs
    adj_feature_omics1 = torch.FloatTensor(adata_omics1.obsm['adj_feature'].copy().toarray())
    adj_feature_omics2 = torch.FloatTensor(adata_omics2.obsm['adj_feature'].copy().toarray())

    adj_feature_omics1 = adj_feature_omics1 + adj_feature_omics1.T
    adj_feature_omics1 = np.where(adj_feature_omics1 > 1, 1, adj_feature_omics1)
    adj_feature_omics2 = adj_feature_omics2 + adj_feature_omics2.T
    adj_feature_omics2 = np.where(adj_feature_omics2 > 1, 1, adj_feature_omics2)

    adj_feature_omics1_t = preprocess_graph(adj_feature_omics1)
    adj_feature_omics2_t = preprocess_graph(adj_feature_omics2)

    return {
        'adj_spatial_omics1': adj_spatial_omics1_t,
        'adj_spatial_omics2': adj_spatial_omics2_t,
        'adj_feature_omics1': adj_feature_omics1_t,
        'adj_feature_omics2': adj_feature_omics2_t,
    }"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c5_code.split("\n")]
})

# ==============================================================================
# Cell 6: Neural Architecture (SpatialGlue)
# ==============================================================================
c6_code = """# Cell 6: Neural Architecture (SpatialGlue) Modules
class Encoder(Module):
    \"\"\"Modality-specific GNN encoder.\"\"\"
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(Encoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act
        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, feat, adj):
        x = torch.mm(feat, self.weight)
        x = torch.spmm(adj, x)
        return x

class Decoder(Module):
    \"\"\"Modality-specific GNN decoder.\"\"\"
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(Decoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act
        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, feat, adj):
        x = torch.mm(feat, self.weight)
        x = torch.spmm(adj, x)
        return x

class AttentionLayer(Module):
    \"\"\"Attention aggregation layer (intra- and cross-modality).\"\"\"
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(AttentionLayer, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.w_omega = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.u_omega = Parameter(torch.FloatTensor(out_feat, 1))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.w_omega)
        torch.nn.init.xavier_uniform_(self.u_omega)

    def forward(self, emb1, emb2):
        emb = []
        emb.append(torch.unsqueeze(torch.squeeze(emb1), dim=1))
        emb.append(torch.unsqueeze(torch.squeeze(emb2), dim=1))
        self.emb = torch.cat(emb, dim=1)

        self.v = torch.tanh(torch.matmul(self.emb, self.w_omega))
        self.vu = torch.matmul(self.v, self.u_omega)
        self.alpha = F.softmax(torch.squeeze(self.vu, dim=-1) + 1e-6, dim=-1)

        emb_combined = torch.matmul(torch.transpose(self.emb, 1, 2), torch.unsqueeze(self.alpha, -1))
        return torch.squeeze(emb_combined, dim=-1), self.alpha

class Encoder_overall(Module):
    \"\"\"Overall SpatialGlue Architecture integrating intra- and cross-modality encoders/decoders.\"\"\"
    def __init__(self, dim_in_feat_omics1, dim_out_feat_omics1, dim_in_feat_omics2, dim_out_feat_omics2, dropout=0.0, act=F.relu):
        super(Encoder_overall, self).__init__()
        self.dim_in_feat_omics1 = dim_in_feat_omics1
        self.dim_in_feat_omics2 = dim_in_feat_omics2
        self.dim_out_feat_omics1 = dim_out_feat_omics1
        self.dim_out_feat_omics2 = dim_out_feat_omics2
        self.dropout = dropout
        self.act = act

        self.encoder_omics1 = Encoder(self.dim_in_feat_omics1, self.dim_out_feat_omics1)
        self.decoder_omics1 = Decoder(self.dim_out_feat_omics1, self.dim_in_feat_omics1)
        self.encoder_omics2 = Encoder(self.dim_in_feat_omics2, self.dim_out_feat_omics2)
        self.decoder_omics2 = Decoder(self.dim_out_feat_omics2, self.dim_in_feat_omics2)

        self.atten_omics1 = AttentionLayer(self.dim_out_feat_omics1, self.dim_out_feat_omics1)
        self.atten_omics2 = AttentionLayer(self.dim_out_feat_omics2, self.dim_out_feat_omics2)
        self.atten_cross = AttentionLayer(self.dim_out_feat_omics1, self.dim_out_feat_omics2)

    def forward(self, features_omics1, features_omics2, adj_spatial_omics1, adj_feature_omics1, adj_spatial_omics2, adj_feature_omics2):
        # 1. Spatial GNN embeddings
        emb_latent_spatial_omics1 = self.encoder_omics1(features_omics1, adj_spatial_omics1)
        emb_latent_spatial_omics2 = self.encoder_omics2(features_omics2, adj_spatial_omics2)

        # 2. Feature GNN embeddings
        emb_latent_feature_omics1 = self.encoder_omics1(features_omics1, adj_feature_omics1)
        emb_latent_feature_omics2 = self.encoder_omics2(features_omics2, adj_feature_omics2)

        # 3. Within-modality attention aggregation
        emb_latent_omics1, alpha_omics1 = self.atten_omics1(emb_latent_spatial_omics1, emb_latent_feature_omics1)
        emb_latent_omics2, alpha_omics2 = self.atten_omics2(emb_latent_spatial_omics2, emb_latent_feature_omics2)

        # 4. Between-modality cross-attention aggregation
        emb_latent_combined, alpha_cross = self.atten_cross(emb_latent_omics1, emb_latent_omics2)

        # 5. Reverse integrated representation back to original spaces
        emb_recon_omics1 = self.decoder_omics1(emb_latent_combined, adj_spatial_omics1)
        emb_recon_omics2 = self.decoder_omics2(emb_latent_combined, adj_spatial_omics2)

        # 6. Cross-modality consistency encoding
        emb_latent_omics1_across_recon = self.encoder_omics2(self.decoder_omics2(emb_latent_omics1, adj_spatial_omics2), adj_spatial_omics2)
        emb_latent_omics2_across_recon = self.encoder_omics1(self.decoder_omics1(emb_latent_omics2, adj_spatial_omics1), adj_spatial_omics1)

        return {
            'emb_latent_omics1': emb_latent_omics1,
            'emb_latent_omics2': emb_latent_omics2,
            'emb_latent_combined': emb_latent_combined,
            'emb_recon_omics1': emb_recon_omics1,
            'emb_recon_omics2': emb_recon_omics2,
            'emb_latent_omics1_across_recon': emb_latent_omics1_across_recon,
            'emb_latent_omics2_across_recon': emb_latent_omics2_across_recon,
            'alpha_omics1': alpha_omics1,
            'alpha_omics2': alpha_omics2,
            'alpha': alpha_cross
        }"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c6_code.split("\n")]
})

# ==============================================================================
# Cell 7: Clustering & SpatialGlue Training Engine
# ==============================================================================
c7_code = """# Cell 7: Clustering & SpatialGlue Training Engine
def init_r_mclust():
    try:
        import rpy2.robjects as robjects
        robjects.r.library("mclust")
        return True
    except Exception as e:
        return False

def mclust_R(adata_or_embeddings, num_cluster, modelNames='EEE', use_pca=True, n_comps=20, random_seed=42):
    np.random.seed(random_seed)
    if init_r_mclust():
        try:
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri, default_converter
            from rpy2.robjects.conversion import localconverter
            robjects.r.library("mclust")
            robjects.r["set.seed"](random_seed)
            rmclust = robjects.r["Mclust"]

            X = np.array(adata_or_embeddings, dtype=np.float64)
            if use_pca and X.shape[1] > n_comps:
                comps = min(n_comps, X.shape[1], X.shape[0] - 1)
                pca_model = PCA(n_components=comps, random_state=random_seed)
                X = pca_model.fit_transform(X)

            df = pd.DataFrame(X, columns=[f"PC{i+1}" for i in range(X.shape[1])])
            subset_size = min(300, X.shape[0])
            subset_indices = robjects.IntVector(list(np.random.choice(range(1, X.shape[0] + 1), subset_size, replace=False)))
            init_list = robjects.ListVector({'subset': subset_indices})

            res = None
            with localconverter(default_converter + pandas2ri.converter):
                try:
                    res = rmclust(df, G=num_cluster, modelNames=modelNames, initialization=init_list)
                except Exception:
                    res = rmclust(df, G=num_cluster)

            if res is not None and hasattr(res, 'names') and 'classification' in res.names:
                return np.array(res['classification']).astype(int)
            elif hasattr(res, 'rx2'):
                return np.array(res.rx2('classification')).astype(int)
        except Exception as e:
            print(f"[Notice] mclust fallback ({e}). Using KMeans.")
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_cluster, n_init=10, random_state=random_seed).fit_predict(adata_or_embeddings)

def cluster_embeddings(embeddings, num_clusters, method='mclust', random_seed=42):
    if method == 'mclust':
        return mclust_R(embeddings, num_cluster=num_clusters, random_seed=random_seed)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_clusters, n_init=10, random_state=random_seed).fit_predict(embeddings)

class Train_SpatialGlue:
    def __init__(
        self,
        data,
        datatype='SPOTS',
        device=torch.device('cpu'),
        epochval=None,
        random_seed=2022,
        learning_rate=0.0001,
        weight_decay=0.00,
        epochs=600,
        dim_output=64,
        weight_factors=None,
        true_labels=None,
        num_clusters=10,
        eval_interval=10
    ):
        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs if epochval is None else epochval
        self.dim_output = dim_output
        self.true_labels = true_labels
        self.num_clusters = num_clusters
        self.eval_interval = eval_interval

        if weight_factors is not None:
            self.weight_factors = weight_factors
        elif self.datatype == '10x':
            self.weight_factors = [1, 5, 1, 10]
        else:
            self.weight_factors = [1, 5, 1, 1]

        self.loss_history = []
        self.recon_loss_history = []
        self.corr_loss_history = []
        self.epoch_sil_history = []

        self.adata_omics1 = self.data['adata_omics1']
        self.adata_omics2 = self.data['adata_omics2']
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2)
        self.adj_spatial_omics1 = self.adj['adj_spatial_omics1'].to(self.device)
        self.adj_spatial_omics2 = self.adj['adj_spatial_omics2'].to(self.device)
        self.adj_feature_omics1 = self.adj['adj_feature_omics1'].to(self.device)
        self.adj_feature_omics2 = self.adj['adj_feature_omics2'].to(self.device)

        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm['feat'].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm['feat'].copy()).to(self.device)

        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]

    def train(self, verbose=True):
        self.model = Encoder_overall(self.dim_input1, self.dim_output, self.dim_input2, self.dim_output).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        best_sil = -1.0
        best_epoch = 1
        best_emb = None
        best_labels = None
        best_model_state = None

        print(f"Training SpatialGlue for {self.epochs} epochs (LR: {self.learning_rate}, Weight factors: {self.weight_factors})...")

        for epoch in range(self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            results = self.model(
                self.features_omics1, self.features_omics2,
                self.adj_spatial_omics1, self.adj_feature_omics1,
                self.adj_spatial_omics2, self.adj_feature_omics2
            )

            loss_recon_omics1 = F.mse_loss(self.features_omics1, results['emb_recon_omics1'])
            loss_recon_omics2 = F.mse_loss(self.features_omics2, results['emb_recon_omics2'])

            loss_corr_omics1 = F.mse_loss(results['emb_latent_omics1'], results['emb_latent_omics1_across_recon'])
            loss_corr_omics2 = F.mse_loss(results['emb_latent_omics2'], results['emb_latent_omics2_across_recon'])

            recon_total = self.weight_factors[0] * loss_recon_omics1 + self.weight_factors[1] * loss_recon_omics2
            corr_total = self.weight_factors[2] * loss_corr_omics1 + self.weight_factors[3] * loss_corr_omics2
            loss = recon_total + corr_total

            loss.backward()
            self.optimizer.step()

            self.loss_history.append(loss.item())
            self.recon_loss_history.append(recon_total.item())
            self.corr_loss_history.append(corr_total.item())

            # Evaluate intermediate embeddings periodically or at key epochs
            is_eval = (epoch % self.eval_interval == 0) or (epoch == self.epochs - 1)
            if is_eval:
                with torch.no_grad():
                    self.model.eval()
                    res_eval = self.model(
                        self.features_omics1, self.features_omics2,
                        self.adj_spatial_omics1, self.adj_feature_omics1,
                        self.adj_spatial_omics2, self.adj_feature_omics2
                    )
                    emb_norm = F.normalize(res_eval['emb_latent_combined'], p=2, eps=1e-12, dim=1).cpu().numpy()

                try:
                    km_labels = KMeans(n_clusters=self.num_clusters, n_init=5, random_state=self.random_seed).fit_predict(emb_norm)
                    curr_sil = float(silhouette_score(emb_norm, km_labels))
                except Exception:
                    curr_sil = -1.0

                self.epoch_sil_history.append(curr_sil)

                if curr_sil > best_sil:
                    best_sil = curr_sil
                    best_epoch = epoch + 1
                    best_emb = emb_norm.copy()
                    best_labels = km_labels.copy()
                    best_model_state = copy.deepcopy(self.model.state_dict())

                if verbose and ((epoch + 1) % 50 == 0 or epoch == 0 or epoch == self.epochs - 1):
                    print(f"Epoch {epoch+1:4d}/{self.epochs} | Total Loss: {loss.item():.4f} | Recon: {recon_total.item():.4f} | Corr: {corr_total.item():.4f} | Sil: {curr_sil:.4f} (Peak: {best_sil:.4f} @ Ep {best_epoch})")
            else:
                self.epoch_sil_history.append(self.epoch_sil_history[-1] if self.epoch_sil_history else 0.0)

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        with torch.no_grad():
            self.model.eval()
            results = self.model(
                self.features_omics1, self.features_omics2,
                self.adj_spatial_omics1, self.adj_feature_omics1,
                self.adj_spatial_omics2, self.adj_feature_omics2
            )

        emb_combined = F.normalize(results['emb_latent_combined'], p=2, eps=1e-12, dim=1).detach().cpu().numpy()
        alpha_cross = results['alpha'].detach().cpu().numpy()

        history = {
            'total_loss': self.loss_history,
            'recon_loss': self.recon_loss_history,
            'corr_loss': self.corr_loss_history,
            'silhouette': self.epoch_sil_history
        }

        return emb_combined, alpha_cross, best_epoch, best_sil, history"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c7_code.split("\n")]
})

# ==============================================================================
# Cell 8: Dataset Directory & Automatic Download Resolver
# ==============================================================================
c8_code = """# Cell 8: Dataset Directory & Automatic Download Resolver
CHOICES = [
    ("10x_human_lymph_node_A1", "https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC"),
    ("10x_human_lymph_node_D1", "https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz"),
    ("Mouse_Brain_E11_S1", "https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo"),
    ("Mouse_Brain_E13_S1", "https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud"),
    ("Mouse_Brain_E15_S1", "https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD"),
    ("Mouse_Brain_E18_S1", "https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB"),
]

def resolve_dataset_files(dataset_name: str, folder_url: str):
    candidate_dirs = [
        f"data/{dataset_name}",
        f"/content/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/ARISE/data/{dataset_name}",
        f"/content/drive/MyDrive/Colab/{dataset_name}"
    ]
    base_dir = None
    for c_dir in candidate_dirs:
        if os.path.exists(c_dir):
            base_dir = c_dir
            break

    if base_dir is None:
        base_dir = f"data/{dataset_name}"
        os.makedirs(base_dir, exist_ok=True)
        print(f"Downloading dataset {dataset_name} using gdown...")
        gdown_cmd = ".venv/bin/gdown" if os.path.exists(".venv/bin/gdown") else "gdown"
        os.system(f'{gdown_cmd} --folder "{folder_url}" --output "{base_dir}"')

    rna_path = os.path.join(base_dir, "adata_RNA.h5ad")
    if dataset_name.startswith("10x"):
        aux_path = os.path.join(base_dir, "adata_ADT.h5ad")
        anno_path = os.path.join(base_dir, "annotation.csv")
        gt_col = "manual-anno"
    else:
        aux_path = os.path.join(base_dir, "adata_ATAC.h5ad")
        anno_path = os.path.join(base_dir, "anno.csv")
        gt_col = "cluster"

    if not (os.path.exists(rna_path) and os.path.exists(aux_path) and os.path.exists(anno_path)):
        print(f"Re-downloading {dataset_name}...")
        gdown_cmd = ".venv/bin/gdown" if os.path.exists(".venv/bin/gdown") else "gdown"
        os.system(f'{gdown_cmd} --folder "{folder_url}" --output "{base_dir}"')

    return rna_path, aux_path, anno_path, gt_col"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c8_code.split("\n")]
})

# ==============================================================================
# Cell 9: Main Execution Loop across Datasets & Seeds (SpatialGlue)
# ==============================================================================
c9_code = """# Cell 9: Main Execution Loop across Datasets & Seeds (SpatialGlue)
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results') if 'OUTPUT_DIR' in locals() else 'SpatialGlue_outputs/results'
os.makedirs(RESULTS_DIR, exist_ok=True)

all_results = []
all_histories = {}
all_dataset_adata = {}

for d_idx in DATASET_INDICES:
    dataset_name, folder_url = CHOICES[d_idx]
    print(f"\\n{'#'*80}\\n STARTING DATASET: {dataset_name} (SpatialGlue)\\n{'#'*80}")

    rna_path, aux_path, anno_path, gt_col = resolve_dataset_files(dataset_name, folder_url)
    adata_RNA = sc.read_h5ad(rna_path)
    adata_aux = sc.read_h5ad(aux_path)
    anno_df = pd.read_csv(anno_path, index_col=0)

    # Safe ground truth extraction
    gt_values = anno_df[gt_col] if isinstance(anno_df[gt_col], pd.Series) else anno_df[gt_col].iloc[:, 0]
    adata_RNA.obs['ground_truth'] = gt_values.values
    adata_aux.obs['ground_truth'] = gt_values.values

    # Preprocessing
    adata_RNA, adata_aux, data_type, default_epochs, weight_factors = preprocess_spatialglue(adata_RNA, adata_aux, dataset_name)

    # Neighbor graph construction
    data_dict = construct_neighbor_graph(adata_RNA, adata_aux, datatype=data_type)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f"[+] Ground Truth Spatial Domains: {n_clusters} clusters | Epochs: {default_epochs} | Weight factors: {weight_factors}")

    best_dataset_ari = -1.0
    top_emb = None
    top_labels = None
    top_alpha = None
    top_seed = SEEDS[0]

    for seed in SEEDS:
        print(f"\\n{'-'*65}\\n Dataset: {dataset_name} | Seed: {seed} | SpatialGlue ({default_epochs} Ep)\\n{'-'*65}")
        fix_seed(seed)

        data_copy = {
            'adata_omics1': data_dict['adata_omics1'].copy(),
            'adata_omics2': data_dict['adata_omics2'].copy()
        }

        trainer = Train_SpatialGlue(
            data=data_copy,
            datatype=data_type,
            device=device,
            epochval=default_epochs,
            random_seed=seed,
            learning_rate=LR,
            weight_decay=WEIGHT_DECAY,
            dim_output=DIM_OUTPUT,
            weight_factors=weight_factors,
            true_labels=adata_RNA.obs['ground_truth'].values,
            num_clusters=n_clusters,
            eval_interval=EVAL_INTERVAL
        )

        start_time = time.time()
        emb_combined, alpha_cross, best_ep, best_sil_val, hist = trainer.train(verbose=True)
        duration = time.time() - start_time

        # Spatial Clustering
        labels = cluster_embeddings(emb_combined, num_clusters=n_clusters, method=TOOL, random_seed=seed)

        y_true = adata_RNA.obs['ground_truth'].astype(str).values
        y_pred = labels.astype(str)

        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))
        ami = float(adjusted_mutual_info_score(y_true, y_pred))
        homo = float(homogeneity_score(y_true, y_pred))
        v_meas = float(v_measure_score(y_true, y_pred))
        fmi = float(fowlkes_mallows_score(y_true, y_pred))
        sil = float(silhouette_score(emb_combined, labels))
        chi = float(calinski_harabasz_score(emb_combined, labels))
        dbi = float(davies_bouldin_score(emb_combined, labels))

        if ari > best_dataset_ari or top_emb is None:
            best_dataset_ari = ari
            top_seed = seed
            top_emb = emb_combined
            top_labels = labels
            top_alpha = alpha_cross

        print(f"\\n[Final Result] {dataset_name} | Seed {seed} -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | Duration: {duration:.1f}s")

        if dataset_name not in all_histories:
            all_histories[dataset_name] = {}
        all_histories[dataset_name][seed] = hist

        all_results.append({
            'dataset': dataset_name,
            'seed': seed,
            'tool': TOOL,
            'ARI': ari,
            'NMI': nmi,
            'AMI': ami,
            'Homogeneity': homo,
            'V-Measure': v_meas,
            'FMI': fmi,
            'Silhouette': sil,
            'CHI': chi,
            'DBI': dbi,
            'best_epoch': best_ep,
            'Duration_s': round(duration, 2)
        })

    # Summary across all seeds
    dataset_rows = [r for r in all_results if r['dataset'] == dataset_name]
    df_d = pd.DataFrame(dataset_rows)
    metrics_to_report = ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']

    print(f"\\n{'='*80}")
    print(f" DATASET BENCHMARK SUMMARY (Mean ± Std over {len(SEEDS)} Seeds): {dataset_name} (SpatialGlue)")
    print(f"{'='*80}")
    for m in metrics_to_report:
        if m in df_d.columns:
            m_mean = df_d[m].mean()
            m_std = df_d[m].std()
            print(f"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}")
    if 'Duration_s' in df_d.columns:
        dur_mean = df_d['Duration_s'].mean()
        dur_std = df_d['Duration_s'].std()
        dur_mins = int(dur_mean // 60)
        dur_secs = int(dur_mean % 60)
        print(f"  • {'Duration (s)':<14}: {dur_mean:8.2f} ± {dur_std:7.2f} (~{dur_mins}m {dur_secs:02d}s per seed)")
    print(f"{'='*80}\\n")

    # Announce and save AnnData outputs for peak ARI seed
    print(f"\\n[Best ARI Seed Selected] {dataset_name} -> Seed {top_seed} achieved peak ARI ({best_dataset_ari:.4f}) and is preserved for spatial visualization.")
    adata_hvg = adata_RNA[:, adata_RNA.var['highly_variable']].copy()
    adata_hvg.obsm['SpatialGlue_emb'] = top_emb
    adata_hvg.obs['SpatialGlue_domain'] = pd.Categorical(top_labels.astype(str))
    adata_hvg.uns['selected_seed'] = int(top_seed)
    adata_hvg.uns['selected_ari'] = float(best_dataset_ari)
    if top_alpha is not None:
        adata_hvg.obsm['alpha_cross'] = top_alpha
        # alpha[:, 0] is modality 1 (RNA), alpha[:, 1] is modality 2 (Aux)
        adata_hvg.obs['mean_rna_attention'] = top_alpha[:, 0]

    adata_hvg.write_h5ad(os.path.join(RESULTS_DIR, f"SpatialGlue_adata_{dataset_name}.h5ad"))
    all_dataset_adata[dataset_name] = adata_hvg.copy()

    adata_RNA.obsm['SpatialGlue_emb'] = top_emb
    adata_RNA.obs['SpatialGlue_domain'] = pd.Categorical(top_labels.astype(str))
    adata_RNA.uns['selected_seed'] = int(top_seed)

df_results = pd.DataFrame(all_results)
df_results.to_csv(os.path.join(RESULTS_DIR, "SpatialGlue_benchmark_results.csv"), index=False)
print(f"\\nAll per-seed results saved to {RESULTS_DIR}/SpatialGlue_benchmark_results.csv")

# Comprehensive Summary Table: Mean ± Std for All Datasets
summary_records = []
for d_name, group in df_results.groupby('dataset', sort=False):
    rec = {'Dataset': d_name, 'Seeds': len(group)}
    for m in ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    if 'Duration_s' in group.columns:
        rec['Training Time (s)'] = f"{group['Duration_s'].mean():.2f} ± {group['Duration_s'].std():.2f}"
    summary_records.append(rec)

summary_df = pd.DataFrame(summary_records)
summary_csv_path = os.path.join(RESULTS_DIR, "SpatialGlue_benchmark_summary_mean_std.csv")
summary_df.to_csv(summary_csv_path, index=False)
print(f"Summary table saved to {summary_csv_path}\\n")
print("=== FINAL UNIVERSAL BENCHMARK SUMMARY: SpatialGlue (Mean ± Std across all Datasets) ===")
print(summary_df.to_string(index=False))

# =========================================================================
# FINAL EXECUTION TIME REPORT (FOR BENCHMARK & EFFICIENCY COMPARISON)
# =========================================================================
print("\\n" + "=" * 88)
print(" ⏱️ MODEL TRAINING EXECUTION TIME REPORT (FOR BENCHMARK COMPARISON) ".center(88, "="))
print("=" * 88)
total_train_seconds = float(df_results['Duration_s'].sum())
total_mins, total_secs = divmod(total_train_seconds, 60)
total_hrs, total_mins = divmod(total_mins, 60)

for d_name, group in df_results.groupby('dataset', sort=False):
    mean_dur = float(group['Duration_s'].mean())
    std_dur = float(group['Duration_s'].std())
    m_mins, m_secs = divmod(mean_dur, 60)
    ds_total = float(group['Duration_s'].sum())
    d_mins, d_secs = divmod(ds_total, 60)
    print(f" • {d_name:<30} : {mean_dur:6.2f}s ± {std_dur:5.2f}s per seed (~{int(m_mins)}m {int(m_secs):02d}s) | Total: {int(d_mins)}m {int(d_secs):02d}s ({len(group)} seeds)")

print("-" * 88)
mean_all_dur = float(df_results['Duration_s'].mean())
std_all_dur = float(df_results['Duration_s'].std())
m_all_mins, m_all_secs = divmod(mean_all_dur, 60)
print(f" • OVERALL AVERAGE PER SEED RUN : {mean_all_dur:6.2f}s ± {std_all_dur:5.2f}s (~{int(m_all_mins)}m {int(m_all_secs):02d}s per run)")
if total_hrs > 0:
    print(f" • TOTAL WALL-CLOCK TRAINING TIME: {int(total_hrs)}h {int(total_mins):02d}m {int(total_secs):02d}s ({total_train_seconds:.2f} seconds total)")
else:
    print(f" • TOTAL WALL-CLOCK TRAINING TIME: {int(total_mins)}m {int(total_secs):02d}s ({total_train_seconds:.2f} seconds total)")
print("=" * 88 + "\\n")"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c9_code.split("\n")]
})

# ==============================================================================
# Cell 10: Cross-Seed Linearity & Metric Spread Suite
# ==============================================================================
c10_code = """# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

csv_candidates = [
    os.path.join(RESULTS_DIR, "SpatialGlue_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "SpatialGlue_benchmark_results.csv") if 'OUTPUT_DIR' in locals() else ""
]
csv_fallback = next((p for p in csv_candidates if p and os.path.exists(p)), None)
if 'df_results' not in locals() or df_results is None or len(df_results) == 0:
    if csv_fallback is not None and os.path.exists(csv_fallback):
        df_results = pd.read_csv(csv_fallback)
        print(f"[Loaded] Retrieved {len(df_results)} benchmark rows from: {csv_fallback}")
    else:
        print("[Notice] No benchmark results found. Please execute Cell 9 first.")
        df_results = None

if df_results is not None and len(df_results) > 0:
    unique_datasets = df_results['dataset'].unique()
    n_datasets = len(unique_datasets)

    fig, axes = plt.subplots(n_datasets, 2, figsize=(18, 4.8 * n_datasets), squeeze=False)

    print("\\n" + "="*85)
    print(" CROSS-SEED LINEARITY & SPREAD DIAGNOSTICS (ARI & SILHOUETTE) - SPATIALGLUE")
    print("="*85)

    for idx, d_name in enumerate(unique_datasets):
        sub_df = df_results[df_results['dataset'] == d_name].copy()

        sub_df['seed_str'] = sub_df['seed'].astype(str)
        seeds_order = sub_df['seed_str'].tolist()
        x_indices = np.arange(len(seeds_order))

        # 1. Left Subplot: Adjusted Rand Index (ARI)
        ari_vals = sub_df['ARI'].values
        mean_ari = float(np.mean(ari_vals))
        std_ari = float(np.std(ari_vals))
        min_ari = float(np.min(ari_vals))
        max_ari = float(np.max(ari_vals))
        range_ari = max_ari - min_ari

        ax_ari = axes[idx, 0]
        ax_ari.plot(x_indices, ari_vals, marker='o', markersize=9, linewidth=2.4, color='#1f77b4', label='Seed ARI')
        ax_ari.axhline(mean_ari, color='#d62728', linestyle='--', linewidth=2.0, label=f'Mean ARI: {mean_ari:.4f}')
        ax_ari.fill_between(x_indices, mean_ari - std_ari, mean_ari + std_ari, color='#1f77b4', alpha=0.15, label=f'±1σ Band (±{std_ari:.4f})')

        for xi, yi in zip(x_indices, ari_vals):
            ax_ari.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=9, fontweight='bold', color='#0f4c81')

        ax_ari.set_title(f"{d_name}\\nCross-Seed ARI Stability (Mean: {mean_ari:.4f} ± {std_ari:.4f} | Range: {range_ari:.4f})",
                         fontsize=12, fontweight='bold', pad=10)
        ax_ari.set_xlabel("Benchmark Seed", fontsize=10, fontweight='bold')
        ax_ari.set_ylabel("Adjusted Rand Index (ARI)", fontsize=10, fontweight='bold')
        ax_ari.set_xticks(x_indices)
        ax_ari.set_xticklabels(seeds_order, fontsize=10)
        ax_ari.grid(True, linestyle=':', alpha=0.6)
        ax_ari.legend(loc='lower right', fontsize=9, framealpha=0.9)

        # 2. Right Subplot: Silhouette Score
        sil_vals = sub_df['Silhouette'].values
        mean_sil = float(np.mean(sil_vals))
        std_sil = float(np.std(sil_vals))
        min_sil = float(np.min(sil_vals))
        max_sil = float(np.max(sil_vals))
        range_sil = max_sil - min_sil

        ax_sil = axes[idx, 1]
        ax_sil.plot(x_indices, sil_vals, marker='s', markersize=9, linewidth=2.4, color='#2ca02c', label='Seed Silhouette')
        ax_sil.axhline(mean_sil, color='#d62728', linestyle='--', linewidth=2.0, label=f'Mean Silhouette: {mean_sil:.4f}')
        ax_sil.fill_between(x_indices, mean_sil - std_sil, mean_sil + std_sil, color='#2ca02c', alpha=0.15, label=f'±1σ Band (±{std_sil:.4f})')

        for xi, yi in zip(x_indices, sil_vals):
            ax_sil.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, 10),
                            ha='center', fontsize=9, fontweight='bold', color='#1b7837')

        ax_sil.set_title(f"{d_name}\\nCross-Seed Latent Silhouette Stability (Mean: {mean_sil:.4f} ± {std_sil:.4f} | Range: {range_sil:.4f})",
                         fontsize=12, fontweight='bold', pad=10)
        ax_sil.set_xlabel("Benchmark Seed", fontsize=10, fontweight='bold')
        ax_sil.set_ylabel("Silhouette Coefficient", fontsize=10, fontweight='bold')
        ax_sil.set_xticks(x_indices)
        ax_sil.set_xticklabels(seeds_order, fontsize=10)
        ax_sil.grid(True, linestyle=':', alpha=0.6)
        ax_sil.legend(loc='lower right', fontsize=9, framealpha=0.9)

        print(f"Dataset: {d_name:<28} | ARI: {mean_ari:.4f} ± {std_ari:.4f} | Sil: {mean_sil:.4f} ± {std_sil:.4f}")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.38)
    plt.suptitle("SpatialGlue: Cross-Seed Stability Diagnostics (Side-by-Side: ARI vs Silhouette across Benchmark Seeds)", fontsize=16, fontweight='bold', y=0.995)

    save_path = os.path.join(VISUALS_DIR, "SpatialGlue_cross_seed_linearity.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Publication-grade cross-seed linearity diagnostic saved to: {save_path}")
    plt.show()"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c10_code.split("\n")]
})

# ==============================================================================
# Cell 11: Per-Epoch Visual Analytics Suite
# ==============================================================================
c11_code = """# Cell 11: Per-Epoch Visual Analytics Suite (Unified Multi-Dataset Trajectory)
import os
import matplotlib.pyplot as plt
import numpy as np

VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'all_histories' not in locals() or all_histories is None or len(all_histories) == 0:
    print("[Notice] No per-epoch training histories found in memory. Please execute Cell 9 first.")
else:
    dataset_names = list(all_histories.keys())
    n_datasets = len(dataset_names)

    print("\\n" + "="*85)
    print(f" PER-EPOCH MULTI-LOSS & SILHOUETTE CONVERGENCE TRAJECTORIES ({n_datasets} DATASETS)")
    print("="*85)

    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.0 * n_datasets), squeeze=False)

    for idx, d_name in enumerate(dataset_names):
        seeds_dict = all_histories[d_name]
        any_hist = next(iter(seeds_dict.values()))
        epochs_total = len(any_hist['total_loss'])
        x_epochs = np.arange(1, epochs_total + 1)

        # 1. Total & Reconstruction Losses (Col 0)
        for s, hist in seeds_dict.items():
            axes[idx, 0].plot(x_epochs, hist['total_loss'], alpha=0.25, color='#1f77b4', lw=1.2)
        mean_tot = np.mean([hist['total_loss'] for hist in seeds_dict.values()], axis=0)
        axes[idx, 0].plot(x_epochs, mean_tot, color='#1f77b4', lw=2.4, label=f'Mean Total Loss (Final: {mean_tot[-1]:.4f})')
        axes[idx, 0].set_title(f"{d_name}\\nTotal Objective Loss Convergence", fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel(f"Epoch ({epochs_total} Total)", fontsize=10)
        axes[idx, 0].set_ylabel("Total Loss", fontsize=10)
        axes[idx, 0].legend(loc='upper right', fontsize=8.5)
        axes[idx, 0].grid(True, linestyle=':', alpha=0.5)

        # 2. Reconstruction vs Correspondence Loss (Col 1)
        mean_recon = np.mean([hist['recon_loss'] for hist in seeds_dict.values()], axis=0)
        mean_corr = np.mean([hist['corr_loss'] for hist in seeds_dict.values()], axis=0)
        axes[idx, 1].plot(x_epochs, mean_recon, color='#2ca02c', lw=2.2, label=f'Reconstruction Loss (Final: {mean_recon[-1]:.4f})')
        axes[idx, 1].plot(x_epochs, mean_corr, color='#d62728', lw=2.2, linestyle='--', label=f'Correspondence Loss (Final: {mean_corr[-1]:.4f})')
        axes[idx, 1].set_title(f"{d_name}\\nReconstruction vs Correspondence Components", fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel(f"Epoch ({epochs_total} Total)", fontsize=10)
        axes[idx, 1].set_ylabel("Component Loss", fontsize=10)
        axes[idx, 1].legend(loc='upper right', fontsize=8.5)
        axes[idx, 1].grid(True, linestyle=':', alpha=0.5)

        # 3. Continuous Silhouette Trajectory (Col 2)
        for s, hist in seeds_dict.items():
            axes[idx, 2].plot(x_epochs, hist['silhouette'], alpha=0.25, color='#e377c2', lw=1.2)
        mean_sil = np.mean([hist['silhouette'] for hist in seeds_dict.values()], axis=0)
        peak_idx = int(np.argmax(mean_sil))
        axes[idx, 2].plot(x_epochs, mean_sil, color='#9467bd', lw=2.4, label=f'Mean Silhouette (Peak: {mean_sil[peak_idx]:.4f} @ Ep {peak_idx+1})')
        axes[idx, 2].scatter([peak_idx + 1], [mean_sil[peak_idx]], color='#d62728', s=60, zorder=5)
        axes[idx, 2].set_title(f"{d_name}\\nContinuous Latent Silhouette Trajectory", fontsize=12, fontweight='bold')
        axes[idx, 2].set_xlabel(f"Epoch ({epochs_total} Total)", fontsize=10)
        axes[idx, 2].set_ylabel("Silhouette Score", fontsize=10)
        axes[idx, 2].legend(loc='lower right', fontsize=8.5)
        axes[idx, 2].grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.38)
    plt.suptitle("SpatialGlue: Per-Epoch Loss Decomposition & Silhouette Convergence Trajectories across Datasets", fontsize=16, fontweight='bold', y=0.995)

    save_path = os.path.join(VISUALS_DIR, "SpatialGlue_epoch_trajectories.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified per-epoch trajectories figure saved to: {save_path}")
    plt.show()"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c11_code.split("\n")]
})

# ==============================================================================
# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization
# ==============================================================================
c12_code = """# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets (Unified Figure)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

loaded_adatas = {}
for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(RESULTS_DIR, f"SpatialGlue_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"SpatialGlue_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else "",
            f"SpatialGlue_outputs/results/SpatialGlue_adata_{d_name}.h5ad",
            f"SpatialGlue_outputs/SpatialGlue_adata_{d_name}.h5ad"
        ]
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    adata_plot = sc.read_h5ad(p)
                    break
                except Exception:
                    pass

    if adata_plot is not None:
        loaded_adatas[d_name] = adata_plot

if len(loaded_adatas) == 0:
    print("[Notice] No spatial domain AnnData objects available to render. Please run Cell 9 first.")
else:
    valid_datasets = list(loaded_adatas.keys())
    n_datasets = len(valid_datasets)

    print("\\n" + "="*85)
    print(f" SPATIAL DOMAIN PARTITIONING & MODALITY ATTENTION VISUALIZATION ({n_datasets} DATASETS)")
    print("="*85)

    # Render ONE unified figure containing all datasets (n_datasets rows x 3 columns)
    # Natural auto-aspect (without set_aspect('equal')) prevents A1/D1 from shrinking!
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.2 * n_datasets), squeeze=False)

    for row_idx, d_name in enumerate(valid_datasets):
        adata_plot = loaded_adatas[d_name]

        coords = adata_plot.obsm.get('spatial', None)
        if coords is None:
            coords = np.zeros((adata_plot.n_obs, 2))

        gt_series = adata_plot.obs.get('ground_truth', None)
        gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(coords.shape[0])

        domain_col = 'SpatialGlue_domain' if 'SpatialGlue_domain' in adata_plot.obs else None
        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if (domain_col and domain_col in adata_plot.obs) else gt_labels

        has_att = 'mean_rna_attention' in adata_plot.obs
        mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

        row_metric_str = ""
        seed_label = adata_plot.uns.get('selected_seed', None)
        if 'df_results' in locals() and df_results is not None:
            sub_m = df_results[df_results['dataset'] == d_name]
            if len(sub_m) > 0:
                if seed_label is not None and (sub_m['seed'] == seed_label).any():
                    row_s = sub_m[sub_m['seed'] == seed_label].iloc[0]
                    row_metric_str = f" (Best ARI Seed: {seed_label} | ARI: {row_s['ARI']:.4f}, Sil: {row_s['Silhouette']:.4f})"
                else:
                    top_row = sub_m.sort_values(by='ARI', ascending=False).iloc[0]
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f}, Sil: {top_row['Silhouette']:.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})"

        # 1. Ground Truth Annotations (Col 0)
        ax0 = axes[row_idx, 0]
        is_bg = (gt_labels == -1)
        if is_bg.any():
            ax0.scatter(coords[is_bg, 0], coords[is_bg, 1], c='#e0e0e0', s=20, alpha=0.35, label='Unannotated')
        valid_mask = ~is_bg
        ax0.scatter(coords[valid_mask, 0], coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=20, alpha=0.9)
        ax0.set_title(f"{d_name}\\nGround Truth Annotations", fontsize=12, fontweight='bold')
        ax0.invert_yaxis()
        ax0.axis('off')

        # 2. SpatialGlue Spatial Domains (Col 1)
        ax1 = axes[row_idx, 1]
        ax1.scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=20, alpha=0.9)
        ax1.set_title(f"{d_name}\\nSpatialGlue Spatial Domains{row_metric_str}", fontsize=12, fontweight='bold')
        ax1.invert_yaxis()
        ax1.axis('off')

        # 3. Spatial Modality Attention Heatmap (Col 2)
        ax2 = axes[row_idx, 2]
        if has_att and mean_att is not None:
            sc_att = ax2.scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=20, vmin=0.0, vmax=1.0, alpha=0.95)
            cbar = plt.colorbar(sc_att, ax=ax2, fraction=0.046, pad=0.04)
            cbar.set_label('RNA Attention Weight (alpha_1)', fontsize=9, fontweight='bold')
            ax2.set_title(f"{d_name}\\nBetween-Modality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12, color='gray')
            ax2.set_title(f"{d_name}\\nModality Attention Map", fontsize=12, fontweight='bold')
        ax2.invert_yaxis()
        ax2.axis('off')

        print(f"Dataset: {d_name:<30} | Cells/Spots: {coords.shape[0]} | Domains Found: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("SpatialGlue: Side-by-Side Spatial Domain Partitioning & Modality Attention Heatmaps across Datasets", fontsize=16, fontweight='bold', y=0.995)

    save_path = os.path.join(VISUALS_DIR, "SpatialGlue_spatial_domains_and_attention.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified spatial domains & attention map figure ({n_datasets} datasets) saved to: {save_path}")
    plt.show()"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c12_code.split("\n")]
})

# ==============================================================================
# Cell 13: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite)
# ==============================================================================
c13_code = """# Cell 13: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite for ALL Datasets)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

loaded_adatas = {}
for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(RESULTS_DIR, f"SpatialGlue_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"SpatialGlue_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else "",
            f"SpatialGlue_outputs/results/SpatialGlue_adata_{d_name}.h5ad",
            f"SpatialGlue_outputs/SpatialGlue_adata_{d_name}.h5ad"
        ]
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    adata_plot = sc.read_h5ad(p)
                    break
                except Exception:
                    pass

    if adata_plot is not None and 'SpatialGlue_emb' in adata_plot.obsm:
        loaded_adatas[d_name] = adata_plot

if len(loaded_adatas) == 0:
    print("[Notice] No latent embeddings found to compute UMAP. Please execute Cell 9 first.")
else:
    valid_datasets = list(loaded_adatas.keys())
    n_datasets = len(valid_datasets)

    print("\\n" + "="*85)
    print(f" LATENT EMBEDDING MANIFOLD VISUALIZATION (UMAP) ({n_datasets} DATASETS - BEST ARI SEED)")
    print("="*85)

    for d_name in valid_datasets:
        adata_curr = loaded_adatas[d_name]
        if 'X_umap' not in adata_curr.obsm:
            print(f"Computing UMAP for {d_name} on SpatialGlue latent embedding...")
            sc.pp.neighbors(adata_curr, use_rep='SpatialGlue_emb', n_neighbors=15)
            sc.tl.umap(adata_curr)

    fig, axes = plt.subplots(n_datasets, 2, figsize=(16, 5.0 * n_datasets), squeeze=False)

    for row_idx, d_name in enumerate(valid_datasets):
        adata_plot = loaded_adatas[d_name]
        umap_coords = adata_plot.obsm['X_umap']

        gt_series = adata_plot.obs.get('ground_truth', None)
        gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(umap_coords.shape[0])

        domain_col = 'SpatialGlue_domain' if 'SpatialGlue_domain' in adata_plot.obs else None
        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if (domain_col and domain_col in adata_plot.obs) else gt_labels

        seed_label = adata_plot.uns.get('selected_seed', None)
        seed_str = f" (Seed: {seed_label})" if seed_label is not None else ""

        # 1. Left Subplot: UMAP Ground Truth
        ax0 = axes[row_idx, 0]
        is_bg = (gt_labels == -1)
        if is_bg.any():
            ax0.scatter(umap_coords[is_bg, 0], umap_coords[is_bg, 1], c='#e0e0e0', s=18, alpha=0.35, label='Unannotated')
        valid_mask = ~is_bg
        ax0.scatter(umap_coords[valid_mask, 0], umap_coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=18, alpha=0.85)
        ax0.set_title(f"{d_name}{seed_str}\\nLatent UMAP: Ground Truth Annotation", fontsize=11, fontweight='bold')
        ax0.set_xlabel("UMAP 1", fontsize=9)
        ax0.set_ylabel("UMAP 2", fontsize=9)
        ax0.grid(True, linestyle=':', alpha=0.4)

        # 2. Right Subplot: UMAP SpatialGlue Domains
        ax1 = axes[row_idx, 1]
        ax1.scatter(umap_coords[:, 0], umap_coords[:, 1], c=pred_labels, cmap='tab20', s=18, alpha=0.85)
        ax1.set_title(f"{d_name}{seed_str}\\nLatent UMAP: SpatialGlue Predicted Domains", fontsize=11, fontweight='bold')
        ax1.set_xlabel("UMAP 1", fontsize=9)
        ax1.set_ylabel("UMAP 2", fontsize=9)
        ax1.grid(True, linestyle=':', alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("SpatialGlue: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite for ALL Datasets)", fontsize=15, fontweight='bold', y=0.995)

    save_path = os.path.join(VISUALS_DIR, "SpatialGlue_latent_umap.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified latent UMAP projections saved to: {save_path}")
    plt.show()"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c13_code.split("\n")]
})

# ==============================================================================
# Cell 14: Dedicated Biological Biomarker Discovery
# ==============================================================================
c14_code = """# Cell 14: Dedicated Biological Biomarker Discovery & Statistical Differential Expression
import os
import numpy as np
import pandas as pd
import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/results"
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/biomarkers"
os.makedirs(BIOMARKERS_DIR, exist_ok=True)

datasets_to_process = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_process = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_process = list(pd.DataFrame(all_results)['dataset'].unique())
else:
    datasets_to_process = [CHOICES[i][0] for i in DATASET_INDICES]

print("\\n" + "="*85)
print(" BIOLOGICAL BIOMARKER DISCOVERY (WILCOXON RANK-SUM TEST ACROSS PREDICTED DOMAINS)")
print("="*85)

biomarker_tables = {}

for d_name in datasets_to_process:
    adata_markers = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_markers = all_dataset_adata[d_name].copy()
    else:
        h5ad_path = os.path.join(RESULTS_DIR, f"SpatialGlue_adata_{d_name}.h5ad")
        if os.path.exists(h5ad_path):
            adata_markers = sc.read_h5ad(h5ad_path)

    if adata_markers is None:
        continue

    cluster_col = 'SpatialGlue_domain' if 'SpatialGlue_domain' in adata_markers.obs else None
    if cluster_col is None:
        continue

    # Clean domain categories and guard against singleton clusters
    adata_markers.obs[cluster_col] = adata_markers.obs[cluster_col].astype(str).astype('category')
    counts = adata_markers.obs[cluster_col].value_counts()
    valid_clusters = counts[counts >= 3].index.tolist()

    if len(valid_clusters) < 2:
        print(f"Skipping {d_name}: insufficient clusters with >= 3 spots.")
        continue

    adata_sub = adata_markers[adata_markers.obs[cluster_col].isin(valid_clusters)].copy()
    adata_sub.obs[cluster_col] = adata_sub.obs[cluster_col].cat.remove_unused_categories()

    # Differential expression
    try:
        sc.tl.rank_genes_groups(adata_sub, groupby=cluster_col, method='wilcoxon', n_genes=50, use_raw=False)
        marker_df = sc.get.rank_genes_groups_df(adata_sub, group=None)
        marker_df.insert(0, 'dataset', d_name)

        out_csv = os.path.join(BIOMARKERS_DIR, f"SpatialGlue_markers_{d_name}.csv")
        marker_df.to_csv(out_csv, index=False)
        biomarker_tables[d_name] = marker_df

        print(f"[+] {d_name:<28}: Found {len(marker_df)} marker entries across {len(valid_clusters)} domains -> Saved: {out_csv}")

        # Interactive display preview of top markers
        top_preview = marker_df.groupby('group').head(3)[['dataset', 'group', 'names', 'scores', 'pvals_adj', 'logfoldchanges']]
        try:
            from IPython.display import display
            display(top_preview)
        except Exception:
            print(top_preview.to_string(index=False))
    except Exception as e:
        print(f"Notice: Marker discovery for {d_name} encountered: {e}")

print("\\n" + "="*85)
print(" BIOMARKER DISCOVERY COMPLETE")
print("="*85 + "\\n")"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c14_code.split("\n")]
})

# ==============================================================================
# Cell 15: Biomarker Visual Analytics (DotPlots & Concordance Heatmaps)
# ==============================================================================
c15_code = """# Cell 15: Biomarker Visual Analytics (Marker Gene DotPlots & Layer Concordance Heatmaps)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc

VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/visuals"
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers") if 'OUTPUT_DIR' in locals() else "SpatialGlue_outputs/biomarkers"
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'biomarker_tables' in locals() and len(biomarker_tables) > 0:
    datasets_with_markers = list(biomarker_tables.keys())
else:
    datasets_with_markers = [CHOICES[i][0] for i in DATASET_INDICES]

print("\\n" + "="*85)
print(" BIOMARKER VISUAL ANALYTICS: DOTPLOTS & DOMAIN CONCORDANCE HEATMAPS")
print("="*85)

for d_name in datasets_with_markers:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        h5ad_p = os.path.join(RESULTS_DIR, f"SpatialGlue_adata_{d_name}.h5ad")
        if os.path.exists(h5ad_p):
            adata_plot = sc.read_h5ad(h5ad_p)

    if adata_plot is None:
        continue

    cluster_col = 'SpatialGlue_domain' if 'SpatialGlue_domain' in adata_plot.obs else None
    if cluster_col is None:
        continue

    csv_p = os.path.join(BIOMARKERS_DIR, f"SpatialGlue_markers_{d_name}.csv")
    if not os.path.exists(csv_p):
        continue

    df_m = pd.read_csv(csv_p)
    top_genes_per_group = df_m.groupby('group').head(2)['names'].unique().tolist()
    top_genes = [g for g in top_genes_per_group if g in adata_plot.var_names][:16]

    # 1. Standardized Marker Gene DotPlot (Uniform figsize=(14, 5.5))
    if len(top_genes) >= 2:
        try:
            fig, ax = plt.subplots(figsize=(14, 5.5))
            sc.pl.dotplot(
                adata_plot,
                var_names=top_genes,
                groupby=cluster_col,
                standard_scale='var',
                ax=ax,
                show=False
            )
            plt.title(f"Top Domain Marker Genes - {d_name} (SpatialGlue)", fontsize=13, fontweight='bold', pad=15)
            dotplot_path = os.path.join(VISUALS_DIR, f"SpatialGlue_biomarker_dotplot_{d_name}.png")
            plt.savefig(dotplot_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"[Saved] DotPlot saved: {dotplot_path}")
        except Exception as e:
            print(f"Notice for DotPlot on {d_name}: {e}")

    # 2. Layer Concordance Heatmap (Uniform figsize=(13, 7))
    if 'ground_truth' in adata_plot.obs and cluster_col in adata_plot.obs:
        try:
            contingency = pd.crosstab(
                adata_plot.obs['ground_truth'],
                adata_plot.obs[cluster_col],
                normalize='index'
            )
            # Numerically sort columns for consistent domain order
            sorted_cols = sorted(contingency.columns, key=lambda x: int(x) if str(x).isdigit() else str(x))
            contingency = contingency[sorted_cols]

            fig, ax = plt.subplots(figsize=(13, 7))
            sns.heatmap(
                contingency,
                annot=True,
                fmt='.2f',
                cmap='YlGnBu',
                cbar_kws={'label': 'Concordance Fraction'},
                linewidths=0.5,
                ax=ax
            )
            ax.set_title(f"Domain Concordance: Ground Truth vs SpatialGlue ({d_name})", fontsize=13, fontweight='bold', pad=12)
            ax.set_xlabel("SpatialGlue Predicted Domain", fontsize=11, fontweight='bold')
            ax.set_ylabel("Ground Truth Annotation", fontsize=11, fontweight='bold')
            heatmap_path = os.path.join(VISUALS_DIR, f"SpatialGlue_domain_concordance_{d_name}.png")
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"[Saved] Concordance Heatmap saved: {heatmap_path}")
        except Exception as e:
            print(f"Notice for Heatmap on {d_name}: {e}")

print("\\n" + "="*85)
print(" BIOMARKER VISUAL ANALYTICS COMPLETE")
print("="*85 + "\\n")"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c15_code.split("\n")]
})

# ==============================================================================
# Cell 16: Upload & Synchronize All Outputs to Google Drive
# ==============================================================================
c16_code = """# Cell 16: Upload & Synchronize All Outputs to Google Drive
import os
import shutil
import datetime

# 1. Mount Google Drive if in Google Colab environment
try:
    from google.colab import drive
    print("[Drive Sync] Mounting Google Drive...")
    drive.mount('/content/drive')
    in_colab = True
except Exception as e:
    in_colab = False
    print(f"[Notice] Google Drive mount not available ({e}). Running in local environment.")

# 2. Upload output folder to Google Drive
OUTPUT_DIR = "SpatialGlue_outputs" if 'OUTPUT_DIR' not in locals() else OUTPUT_DIR

# Set local timezone offset (UTC+6 for Bangladesh Standard Time, or customize as needed)
TIMEZONE_OFFSET_HOURS = 6
local_tz = datetime.timezone(datetime.timedelta(hours=TIMEZONE_OFFSET_HOURS))
now_local = datetime.datetime.now(datetime.timezone.utc).astimezone(local_tz)

# Crystal-clear human-readable date and time (e.g., "31-Oct-2026_01-15-30AM")
timestamp_readable = now_local.strftime("%d-%b-%Y_%I-%M-%S%p")

if in_colab:
    drive_dest_dir = "/content/drive/MyDrive/SpatialGlue_outputs"
    os.makedirs(drive_dest_dir, exist_ok=True)

    print(f"\\n[Drive Sync] Uploading full output folder '{OUTPUT_DIR}' to: '{drive_dest_dir}'...")
    # Copy results, visuals, biomarkers recursively
    shutil.copytree(OUTPUT_DIR, drive_dest_dir, dirs_exist_ok=True)

    # Create a compressed human-readable ZIP archive in MyDrive
    zip_path_no_ext = f"/content/drive/MyDrive/SpatialGlue_outputs_{timestamp_readable}"
    print(f"[Drive Sync] Creating backup ZIP archive: '{zip_path_no_ext}.zip'...")
    shutil.make_archive(zip_path_no_ext, 'zip', OUTPUT_DIR)

    print("\\n" + "="*85)
    print(" [SUCCESS] SPATIALGLUE OUTPUT FOLDER FULLY SYNCHRONIZED TO GOOGLE DRIVE!")
    print(f" * Synced Folder : {drive_dest_dir}/")
    print(f"   |-- results/   : Benchmark CSVs & processed AnnData .h5ad files")
    print(f"   |-- visuals/   : 300 DPI publication charts, trajectories & UMAPs")
    print(f"   +-- biomarkers/: Full Wilcoxon marker gene CSV tables")
    print(f" * Backup ZIP    : {zip_path_no_ext}.zip")
    print(f" * Timestamp     : {now_local.strftime('%A, %B %d, %Y at %I:%M:%S %p')} (UTC+{TIMEZONE_OFFSET_HOURS})")
    print("="*85 + "\\n")
else:
    print(f"\\n[Local Environment] All outputs safely stored locally at: '{os.path.abspath(OUTPUT_DIR)}'")"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in c16_code.split("\n")]
})

# Construct notebook dict
nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

# Verify Python syntax of each code cell using ast.parse
for i, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        # Exclude shell commands (!pip, !R) when validating ast
        clean_lines = [l for l in code.split("\n") if not l.strip().startswith("!")]
        clean_code = "\n".join(clean_lines)
        try:
            ast.parse(clean_code)
            print(f"Cell {i} syntax OK")
        except SyntaxError as e:
            print(f"ERROR in Cell {i}: {e}")
            raise e

out_path = "DualGate_DEC/spatialGlue_Colab.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Successfully generated {out_path} with {len(cells)} cells!")
