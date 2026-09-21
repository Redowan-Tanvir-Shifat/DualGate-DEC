# ASTRA v1: Adaptive Spatial-Transcriptomic & Multi-Omics Representation Architecture
### Comprehensive Technical Documentation, Pipeline Flow, & Algorithmic Foundations

---

## 1. Executive Summary & Architectural Philosophy

**ASTRA v1** is an unsupervised deep learning framework engineered for the joint representation learning and spatial domain identification of spatially resolved multi-omics data. It natively integrates:
1. **Spatial Transcriptomics (scRNA-seq / Visium / Stereo-seq)**: High-dimensional gene expression capturing cellular state and functional identity.
2. **Complementary Modalities**:
   - **Spatial Proteomics (CITE-seq / ADT)**: Surface protein abundance defining sharp phenotypic and immunological cell boundaries.
   - **Spatial Epigenomics (ATAC-seq)**: Chromatin accessibility profiles reflecting upstream gene regulatory states.

### Core Challenges in Spatial Multi-Omics
* **Modality Asymmetry**: Gene expression spans thousands of sparse, continuous count features ($d \approx 3,000$), while ADT covers compact antibody panels ($q \approx 10\text{–}30$) and ATAC spans sparse binary peak matrices ($q \approx 50\text{–}60$ components). Concatenating raw features causes the modality with larger raw variance to overshadow the other.
* **Spatial vs. Transcriptomic Divergence**: Cells that are physically adjacent may belong to distinct histological classes (e.g., tumor-stroma boundaries), while cells far apart in the tissue slice may share identical transcriptional states (e.g., circulating B cells or dispersed immune infiltrates).
* **The Over-Smoothing & Truncation Traps**: Standard multi-layer graph convolutions average features across spatial neighborhoods, washing out localized cell-type marker genes. Furthermore, introducing non-linear clamping (e.g., `ReLU`) at latent fusion bottlenecks truncates negative embedding coordinates, breaking downstream Gaussian Mixture Modeling (`mclust`) and destroying contrastive separation.

ASTRA v1 resolves these challenges through a **tri-stream dual-graph architecture**, **pure continuous linear cross-modal projections**, **calibrated multi-task decoupled decoders**, and **spatial neighborhood regularization**.

---

## 2. End-to-End Pipeline Flow

### Comprehensive Pipeline Flow (Tree Structure)

The complete end-to-end architecture of ASTRA v1 is organized as an integrated hierarchical tree, tracing data from raw multi-modal inputs, through dual-graph topologies and multi-stream encoders, to the unified latent space and downstream translational discovery:

```
                                 RAW MULTI-MODAL SPATIAL DATA
                                               │
               ┌───────────────────────────────┴───────────────────────────────┐
               ▼                                                               ▼
   Spatial Transcriptomics (RNA)                                Auxiliary Modality (ADT / ATAC)
  [Counts: N × G | Coordinates: N × 2]                        [CITE-seq ADT: N × Q | ATAC: N × Q]
               │                                                               │
               ▼                                                               ▼
    HARMONIZATION & FILTERING                                       MODALITY PREPROCESSING
  • Filter genes (min_cells = 10)                             • ADT: Centered Log-Ratio (CLR)
  • Seurat v3 HVG (Top 3,000 genes)                           • ATAC: TF-IDF + Log1p + PCA (50 PCs)
  • Library norm (1e4) + log1p                                • Feature-wise scaling (sc.pp.scale)
  • Feature-wise scaling (sc.pp.scale)                                         │
               │                                                               │
               ├───────────────────────────────┬───────────────────────────────┘
               ▼                               ▼
   Transcriptomic Similarity              Spatial Proximity
   k-NN Graph (Cosine, k=15)              k-NN Graph (Euclidean, k=15)
            (E_sim)                                 (E_dist)
               │                                       │
               │               ┌───────────────────────┤
               │               │                       │
               ├───────────────┼───────┐               │
               │               ▼       ▼               │
               │          Topological Consensus        │
               │             Set Intersection          │
               │        (E_common = E_sim ∩ E_dist)    │
               │                       │               │
               ▼                       ▼               ▼
   Stream 1: RNA Sim GCN       Stream 3: Aux GCN       Stream 2: RNA Spatial GCN
   [GCN(3000, 512) → ReLU →    [GCN(Q, 64) on          [GCN(3000, 512) → ReLU →
    GCN(512, 64) on E_sim]         E_common]            GCN(512, 64) on E_dist]
               │                       │                       │
            (z_sim)                 (z_aux)                 (z_dist)
               │                       │                       │
               └───────────────┬───────┼───────────────────────┘
                               ▼       │
                    Intra-RNA Linear Fusion
                    [z_sim || z_dist] (N × 128)
                               │
                               ▼
                     Linear(128 → 64, NO ReLU!)
                            (z_fused)
                               │
               ┌───────────────┴───────────────┐
               │                               │
               ▼                               ▼
    Spatial BCE Regularization      Cross-Modal Linear Fusion
    (Pull neighbors on E_dist;      [z_fused || z_aux] (N × 128)
     push non-neighbors)                       │
            (L_spatial)                        ▼
                                    Linear(128 → 64, NO ReLU!)
                                               │
                                               ▼
                                   UNIFIED LATENT SPACE (Z)
                                    (z_final ∈ ℝ^(N × 64))
                                               │
              ┌────────────────────────────────┼────────────────────────────────┐
              ▼                                ▼                                ▼
       Spatial Domains                Denoised Imputation              Regulatory Mapping
      (mclust / Leiden)            (adata.layers['imputed'])          (Peak-to-Gene Links)
     • PCA (20 PCs) + GMM           • Manifold Dec_RNA(z_sim)         • Cis-co-accessibility
     • Tissue microenvironments     • Rescues >70% dropout zeros      • Enhancer-promoter links
              │                                │                                │
              └────────────────┬───────────────┘                                │
                               ▼                                                │
                   Domain-Specific Biomarkers                                   │
                   (sc.tl.rank_genes_groups)                                    │
                  • Wilcoxon rank-sum on imputed layer                          │
                  • Top domain-defining marker genes                            │
                               │                                                │
               ┌───────────────┴───────────────┐                                │
               ▼                               ▼                                │
    Polygenic Disease Risk           Drug Target Discovery                      │
    (scDRS Genome Mapping)       (CMAP / LINCS L1000 Inversion)                 │
   • GWAS summary statistics    • Perturbational signature matching             │
   • Disease-enriched niches    • Disease-reversing compound nomination         │
               │                               │                                │
               └───────────────────────────────┼────────────────────────────────┘
                                               ▼
                               TRANSLATIONAL PRECISION DISCOVERY
```

### Complete Pipeline Architecture Flowchart

```mermaid
flowchart TD
    subgraph DataPrep ["Stage 1: Modality-Specific Harmonization & Preprocessing"]
        raw_rna["Raw Spatial RNA Counts (N x G)"] --> rna_filter["Filter (min_cells=10)"]
        rna_filter --> rna_hvg["Seurat v3 HVG Selection (Top 3,000 Genes)"]
        rna_hvg --> rna_norm["Normalize Total (1e4) + log1p"]
        rna_norm --> rna_scale["sc.pp.scale (Zero-Mean, Unit-Variance)"]
        
        raw_aux["Auxiliary Modality Matrix (N x Q)"] --> aux_check{"Modality Type?"}
        aux_check -- "10x ADT (Proteins)" --> clr["Per-Cell CLR Normalization"]
        clr --> adt_scale["sc.pp.scale (Variance Harmonization)"]
        
        aux_check -- "Spatial ATAC (Epigenomics)" --> tfidf["TF-IDF Normalization"]
        tfidf --> atac_norm["Normalize Counts + log1p"]
        atac_norm --> atac_pca["PCA Dimensionality Reduction (50 PCs)"]
    end

    subgraph Topology ["Stage 2: Dual-Graph Topology Construction"]
        rna_scale --> cos_sim["Pairwise Cosine Feature Similarity"]
        cos_sim --> sim_graph["Transcriptomic Similarity Graph E_sim (KNN, k=15)"]
        
        coord["Spatial Coordinates (x, y)"] --> euc_dist["Spatial Euclidean Distance KNN (k=15)"]
        euc_dist --> dist_graph["Physical Proximity Graph E_dist (Undirected)"]
        
        sim_graph & dist_graph --> intersect["Topological Consensus (E_sim ∩ E_dist)"]
        intersect --> common_graph["Common Consensus Graph E_common"]
    end

    subgraph Encoders ["Stage 3: Multi-Stream Graph Convolutional Encoders"]
        rna_scale & sim_graph --> stream1["Stream 1: RNA Sim GCN<br/>GCN(3000, 512) -> ReLU -> GCN(512, 64) -> z_sim"]
        rna_scale & dist_graph --> stream2["Stream 2: RNA Spatial GCN<br/>GCN(3000, 512) -> ReLU -> GCN(512, 64) -> z_dist"]
        adt_scale & common_graph --> stream3["Stream 3: Aux Modality GCN<br/>GCN(q, 64) -> z_aux"]
        atac_pca & common_graph --> stream3
    end

    subgraph Fusion ["Stage 4: Pure Linear Hierarchical Fusion"]
        stream1 & stream2 --> concat1["Concatenate [z_sim || z_dist] (N x 128)"]
        concat1 --> fuse1["Linear Projection (128 -> 64, NO ReLU!) -> z_fused"]
        fuse1 & stream3 --> concat2["Concatenate [z_fused || z_aux] (N x 128)"]
        concat2 --> fuse2["Linear Projection (128 -> 64, NO ReLU!) -> z_final (fused_pro)"]
    end

    subgraph LossOpt ["Stage 5: Multi-Objective Calibrated Loss Optimization (150 Epochs)"]
        stream1 --> dec_rna1["RNA Decoder -> L_sim (MSE)"]
        stream2 --> dec_rna2["RNA Decoder -> L_dist (MSE)"]
        stream3 --> dec_aux["Aux Decoder -> L_aux (MSE)"]
        fuse2 --> dec_joint["Joint Decoder -> L_rec (MSE)"]
        
        fuse1 & dist_graph --> spatial_reg["Spatial Regularization BCE Loss -> L_spatial"]
        
        dec_rna1 & dec_rna2 & dec_aux & dec_joint & spatial_reg --> total_loss["Total Loss = β*(L_rec + L_sim + L_dist + L_aux) + γ*L_spatial + δ*L_reg"]
    end

    subgraph Downstream ["Stage 6: Downstream Translational Discovery Architecture"]
        fuse2["Unified Latent Space (Z)<br/>(z_final ∈ ℝ^{N x 64})"]
        
        fuse2 --> SD["Spatial Domains<br/>(mclust / Leiden)"]
        fuse2 --> DI["Denoised Imputation<br/>(adata.layers['imputed'])"]
        fuse2 --> RM["Regulatory Mapping<br/>(Peak-to-Gene Links)"]
        
        SD & DI --> BM["Domain-Specific Biomarkers<br/>(sc.tl.rank_genes_groups)"]
        
        BM --> PDR["Polygenic Disease Risk<br/>(scDRS Genome Mapping)"]
        BM --> DTD["Drug Target Discovery<br/>(CMAP / LINCS L1000 Inversion)"]
    end
```

---

## 3. Module-by-Module Technical Deep Dive: Why & How

### Stage 1: Modality-Specific Harmonization & Preprocessing

```
Source: Cell 3 in ASTRA_Colab_Universal_v1.ipynb
```

#### 1. Transcriptomics (scRNA-seq)
* **Mathematical Operations**:
  1. Gene filtering: Genes detected in fewer than $10$ cells are pruned: $\sum_i \mathbb{I}(X_{ij} > 0) \ge 10$.
  2. Highly Variable Gene (**HVG**) Selection: Identifies the top $3,000$ informative biological features using `flavor="seurat_v3"` directly on raw counts.
  3. Depth Normalization & Log Transformation:
     $$\tilde{X}_{ij} = \ln\left(1 + \frac{X_{ij}}{\sum_k X_{ik}} \times 10^4\right)$$
  4. Feature-wise Standardization (`sc.pp.scale`):
     $$Z_{ij} = \frac{\tilde{X}_{ij} - \mu_j}{\sigma_j + \epsilon}$$
* **Why**:
  - Highly expressed housekeeping genes (e.g., ribosomal or mitochondrial genes) have raw count magnitudes $10\text{–}100\times$ larger than critical lineage transcription factors.
  - Without z-score scaling, MSE reconstruction and cosine similarity are dominated by housekeeping genes, blinding the model to subtle cell-type boundary markers. Scaling equalizes feature variance across all 3,000 HVGs.

#### 2. Proteomics (ADT / CITE-seq)
* **Mathematical Operations**: Spot-wise Centered Log-Ratio (**CLR**) Normalization:
  $$\text{CLR}(x_i) = \ln\left(1 + \frac{x_i}{g(x_i) + \epsilon}\right), \quad g(x_i) = \exp\left(\frac{1}{D}\sum_{j=1}^D \ln(1 + x_{ij})\right)$$
  Followed by feature-wise z-score scaling (`sc.pp.scale`).
* **Why**:
  - Antibody-derived tag counts exhibit high non-specific background binding and variable capture efficiency across spots. Standard transcriptomic library size scaling is biologically invalid for ADT.
  - CLR normalizes each protein relative to the geometric mean of all proteins captured in that spot, accurately reflecting relative surface abundance.

#### 3. Epigenomics (ATAC-seq)
* **Mathematical Operations**:
  1. Term Frequency - Inverse Document Frequency (**TF-IDF**):
     $$\text{TF}_{ij} = \frac{X_{ij}}{\sum_k X_{ik} + \epsilon}, \quad \text{IDF}_j = \frac{N}{\sum_i X_{ij} + \epsilon}, \quad \text{TF-IDF}_{ij} = \text{TF}_{ij} \times \text{IDF}_j$$
  2. Cell count normalization (`target_sum=1e4`) + $\ln(1 + x)$.
  3. Principal Component Analysis (**PCA**): Projection to $q = 50$ continuous chromatin accessibility components.
* **Why**:
  - Raw ATAC peak matrices are hyper-sparse ($>95\%$ zeros) and high-dimensional ($>50,000$ genomic regions).
  - TF-IDF down-weights ubiquitously accessible peaks (structural chromatin) while boosting peaks with domain-specific accessibility. PCA concentrates chromatin variance into 50 informative orthogonal dimensions.

---

### Stage 2: Dual-Graph Topology Construction

```
Source: Cell 4 in ASTRA_Colab_Universal_v1.ipynb
```

Tissue organization is governed by two complementary graphs:

| Graph Scaffold | Mathematical Definition | Biological Role |
| :--- | :--- | :--- |
| **RNA Similarity Graph** ($\mathcal{G}_{\text{sim}}$) | $k\text{-NN}$ ($k=15$) on cosine similarity of scaled RNA expression: $S_{ij} = \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\|_2 \|\mathbf{x}_j\|_2}$ | Connects cells with identical transcriptional states regardless of their physical distance on the slide. |
| **Spatial Distance Graph** ($\mathcal{G}_{\text{dist}}$) | $k\text{-NN}$ ($k=15$) on 2D Euclidean slide coordinates: $D_{ij} = \|\mathbf{p}_i - \mathbf{p}_j\|_2$ | Connects immediate spatial neighbors in the intact tissue microenvironment. |
| **Common Consensus Graph** ($\mathcal{G}_{\text{common}}$) | Pure topological edge intersection: $\mathcal{E}_{\text{common}} = \mathcal{E}_{\text{sim}} \cap \mathcal{E}_{\text{dist}}$ | Connects spots that share **both** spatial proximity and transcriptional alignment. |

#### Why the Pure Intersection Graph?
* If the auxiliary modality (ADT / ATAC) aggregates messages across purely spatial neighbors, antibody markers bleed across cell-type boundaries.
* If it aggregates across global similarity neighbors, spatial localization is lost.
* The consensus graph $\mathcal{E}_{\text{common}}$ restricts auxiliary message passing to spots that are verified to belong to the same local cellular niche. PyTorch Geometric natively supports isolated nodes in $\mathcal{E}_{\text{common}}$ without requiring artificial Euclidean edge injection.

---

### Stage 3: Multi-Stream Graph Convolutional Encoders

```
Source: Cell 5 in ASTRA_Colab_Universal_v1.ipynb
```

Each graph convolution layer implements localized first-order spectral message passing:
$$\mathbf{H}^{(l+1)} = \sigma\left(\mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{H}^{(l)} \mathbf{W}^{(l)}\right)$$
Where $\mathbf{\tilde{A}} = \mathbf{A} + \mathbf{I}_N$ is the self-loop augmented adjacency matrix, and $\mathbf{\tilde{D}}_{ii} = \sum_j \mathbf{\tilde{A}}_{ij}$ is the diagonal degree normalization matrix.

#### Stream Architecture:
1. **Stream 1: Transcriptomic Phenotype Encoder (Similarity Graph)**:
   $$\mathbf{H}_{\text{sim}}^{(1)} = \text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}})\right) \quad [N \times 3000 \to N \times 512]$$
   $$\mathbf{z}_{\text{sim}} = \text{GCNConv}(\mathbf{H}_{\text{sim}}^{(1)}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}}) \quad [N \times 512 \to N \times 64]$$
2. **Stream 2: Spatial Microenvironment Encoder (Spatial Graph)**:
   $$\mathbf{H}_{\text{dist}}^{(1)} = \text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}})\right) \quad [N \times 3000 \to N \times 512]$$
   $$\mathbf{z}_{\text{dist}} = \text{GCNConv}(\mathbf{H}_{\text{dist}}^{(1)}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}}) \quad [N \times 512 \to N \times 64]$$
3. **Stream 3: Auxiliary Modality Encoder (Consensus Graph)**:
   $$\mathbf{z}_{\text{aux}} = \text{GCNConv}(\mathbf{X}_{\text{ADT}}, \mathcal{E}_{\text{common}}, \mathbf{W}_{\text{common}}) \quad [N \times q \to N \times 64]$$

---

### Stage 4: Pure Linear Hierarchical Fusion

```
Source: Cell 5 in ASTRA_Colab_Universal_v1.ipynb
```

After the 3 topological streams produce their representations ($\mathbf{z}_{\text{sim}}, \mathbf{z}_{\text{dist}}, \mathbf{z}_{\text{aux}} \in \mathbb{R}^{N \times 64}$), they are integrated in a two-stage hierarchy:

1. **Stage 1: Intra-RNA Fusion**:
   $$\mathbf{z}_{\text{fused}} = \left[\mathbf{z}_{\text{sim}} \,\|\, \mathbf{z}_{\text{dist}}\right] \mathbf{W}_{f1} + \mathbf{b}_{f1} \quad [\mathbb{R}^{N \times 128} \to \mathbb{R}^{N \times 64}]$$
2. **Stage 2: Cross-Modality Multi-Omics Fusion**:
   $$\mathbf{z}_{\text{final}} = \left[\mathbf{z}_{\text{fused}} \,\|\, \mathbf{z}_{\text{aux}}\right] \mathbf{W}_{f2} + \mathbf{b}_{f2} \quad [\mathbb{R}^{N \times 128} \to \mathbb{R}^{N \times 64}]$$

#### CRITICAL DESIGN PRINCIPLE: Why Pure Linear Fusion (NO ReLU)?
In earlier iterations, `nn.ReLU()` was appended after `fusion_layer1` and `fusion_layer2`. Detailed diagnostic tests revealed that adding `ReLU` at the fusion bottleneck causes catastrophic performance degradation:
1. **The 51.2% Zero-Clamping Trap**: Clamping latent features with `ReLU` forces over half of all coordinates to exactly $0.0$.
2. **Failure of Spatial Repulsion**:
   When $\mathbf{z}_{\text{fused}} \ge 0$, cosine similarity between two spots is strictly non-negative ($\cos \theta \ge 0$). Non-neighbors can never achieve negative cosine similarity ($\sigma(\text{cos}) \ge 0.5$). The contrastive push loss $\mathcal{L}_{\text{neg}} = -\log(1 - \sigma(\text{cos}))$ is permanently penalized with high gradients, severely warping the manifold.
3. **Destruction of Gaussian Mixture Assumptions**:
   `mclust` fits continuous Gaussian distributions $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$. Clamping features at zero creates a massive discrete delta spike at the boundary, violating normality and destroying cluster separation.
*By utilizing pure linear projections, embeddings span the full spherical continuous space $\mathbb{R}^{64}$, unlocking true negative contrast ($\cos \theta < 0$) and pristine Gaussianity.*

---

### Stage 5: Multi-Objective Calibrated Loss Optimization

```
Source: Cell 5 in ASTRA_Colab_Universal_v1.ipynb
```

The overall loss balances multi-task feature reconstruction, spatial regularization, and parameter decay:
$$\mathcal{L}_{\text{total}} = \beta \cdot \mathcal{L}_{\text{rec\_all}} + \gamma \cdot \mathcal{L}_{\text{spatial}} + \delta \cdot \mathcal{L}_{\text{reg}}$$

#### 1. Multi-Task Decoupled Reconstruction Loss ($\beta = 25.0$)
$$\mathcal{L}_{\text{rec\_all}} = \mathcal{L}_{\text{joint}} + \mathcal{L}_{\text{sim}} + \mathcal{L}_{\text{dist}} + \mathcal{L}_{\text{aux}}$$
* $\mathcal{L}_{\text{joint}} = \text{MSE}\left([\mathbf{X}_{\text{RNA}} \,\|\, \mathbf{X}_{\text{ADT}}], \text{Dec}_{\text{joint}}(\mathbf{z}_{\text{final}})\right)$
* $\mathcal{L}_{\text{sim}} = \text{MSE}\left(\mathbf{X}_{\text{RNA}}, \text{Dec}_{\text{RNA}}(\mathbf{z}_{\text{sim}})\right)$
* $\mathcal{L}_{\text{dist}} = \text{MSE}\left(\mathbf{X}_{\text{RNA}}, \text{Dec}_{\text{RNA}}(\mathbf{z}_{\text{dist}})\right)$
* $\mathcal{L}_{\text{aux}} = \text{MSE}\left(\mathbf{X}_{\text{ADT}}, \text{Dec}_{\text{aux}}(\mathbf{z}_{\text{aux}})\right)$

**Why Decoupled Decoders?**
Forcing individual encoders ($\mathbf{z}_{\text{sim}}, \mathbf{z}_{\text{dist}}, \mathbf{z}_{\text{aux}}$) to reconstruct their respective inputs independently prevents stream collapse, ensuring that every topological branch maintains meaningful biological representations.

#### 2. Smooth Spatial Regularization Loss ($\gamma = 10.0$)
Encourages physical neighbors to share representations while driving non-neighbors apart in latent space:
$$\mathcal{L}_{\text{spatial}} = -\frac{1}{2} \left[\frac{1}{|\mathcal{E}_{\text{dist}}|} \sum_{(i,j) \in \mathcal{E}_{\text{dist}}} \ln(\sigma(S_{ij}) + \epsilon) + \frac{1}{|\mathcal{E}_{\text{neg}}|} \sum_{(i,j) \notin \mathcal{E}_{\text{dist}}} \ln(1 - \sigma(S_{ij}) + \epsilon)\right]$$
Where $S_{ij} = \frac{\mathbf{z}_i \cdot \mathbf{z}_j}{\|\mathbf{z}_i\|_2 \|\mathbf{z}_j\|_2}$ is the pairwise cosine similarity on $\mathbf{z}_{\text{fused}}$ with zero diagonal.

#### 3. Parameter Regularization ($\delta = 1.0, \lambda_1 = 10^{-4}, \lambda_2 = 10^{-3}$)
$$\mathcal{L}_{\text{reg}} = \lambda_1 \sum_{\theta \in \mathbf{\Theta}} |\theta| + \lambda_2 \sum_{\theta \in \mathbf{\Theta}} \theta^2$$
Disciplines weight growth in the high-dimensional gene projection layers ($512 \to 3000$).

---

### Stage 6: Downstream Translational Discovery Architecture (Tree-Structured Flow)

```
Source: Cells 6 & 8 in ASTRA_Colab_Universal_v1.ipynb
```

Once the multi-task GCN encoders and linear fusion layers converge, the unified latent representation $\mathbf{Z}$ branches into a hierarchical downstream biological discovery cascade. The information flow follows a rigorous tree-structured topology:

```
Unified Latent Space (Z)
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
Spatial Domains       Denoised Imputation     Regulatory Mapping
(mclust / Leiden)      (adata.layers['imputed'])  (Peak-to-Gene Links)
     │                       │
     └───────────┬───────────┘
                 ▼
     Domain-Specific Biomarkers
     (sc.tl.rank_genes_groups)
                 │
     ┌───────────┴───────────┐
     ▼                       ▼
Polygenic Disease Risk   Drug Target Discovery
(scDRS Genome Mapping)   (CMAP / LINCS L1000 Inversion)
```

```mermaid
graph TD
    Z["<b>Unified Latent Space (Z)</b><br/>z_final ∈ ℝ<sup>N × 64</sup><br/><i>Continuous Multi-Modal Embedding</i>"]
    
    Z --> SD["<b>Spatial Domains</b><br/>(mclust / Leiden)<br/><i>Histological Niching</i>"]
    Z --> DI["<b>Denoised Imputation</b><br/>(adata.layers['imputed'])<br/><i>Dropout-Free RNA Recovery</i>"]
    Z --> RM["<b>Regulatory Mapping</b><br/>(Peak-to-Gene Links)<br/><i>cCRE-Promoter Interaction</i>"]
    
    SD --> BM["<b>Domain-Specific Biomarkers</b><br/>(sc.tl.rank_genes_groups)<br/><i>Wilcoxon DE on Imputed Layer</i>"]
    DI --> BM
    
    BM --> PDR["<b>Polygenic Disease Risk</b><br/>(scDRS Genome Mapping)<br/><i>GWAS Trait Stratification</i>"]
    BM --> DTD["<b>Drug Target Discovery</b><br/>(CMAP / LINCS L1000 Inversion)<br/><i>Reverse-Phenotype Therapeutics</i>"]

    classDef root fill:#312e81,stroke:#6366f1,stroke-width:2px,color:#fff;
    classDef branch fill:#0369a1,stroke:#38bdf8,stroke-width:2px,color:#fff;
    classDef converge fill:#065f46,stroke:#34d399,stroke-width:2px,color:#fff;
    classDef leaf fill:#854d0e,stroke:#facc15,stroke-width:2px,color:#fff;
    
    class Z root;
    class SD,DI,RM branch;
    class BM converge;
    class PDR,DTD leaf;
```

#### 1. Root: Unified Multi-Omics Latent Space ($\mathbf{Z}$)
* **Mathematical Definition**:
  $$\mathbf{Z} = \mathbf{z}_{\text{final}} = \left[\mathbf{z}_{\text{fused}} \,\|\, \mathbf{z}_{\text{aux}}\right] \mathbf{W}_{f2} + \mathbf{b}_{f2} \in \mathbb{R}^{N \times 64}$$
* **Topological Properties**:
  - Unconstrained continuous linear projection spanning the full isotropic spherical geometry $\mathbb{R}^{64}$ (eliminating the 51.2% zero-clamping degradation of ReLU).
  - Unifies three distinct biological channels: transcriptomic cell states ($\mathbf{z}_{\text{sim}}$), spatial microenvironment niches ($\mathbf{z}_{\text{dist}}$), and auxiliary proteomic (ADT) or epigenomic (ATAC) profiles ($\mathbf{z}_{\text{aux}}$).
  - Serves as the single source of truth for all downstream clustering, reconstruction, epigenomic mapping, and translational scoring.

---

#### 2. Branch 1: Spatial Domain Segregation (`mclust` / `Leiden`)
* **Algorithm**:
  - **Primary (GMM / `mclust`)**: Projects $\mathbf{Z}$ to its top 20 principal components ($\mathbf{Z}_{\text{PCA}} \in \mathbb{R}^{N \times 20}$) and fits an ellipsoidal Gaussian Mixture Model with equal volume, shape, and orientation (`modelNames="EEE"`):
    $$\hat{y}_i = \arg\max_{k \in \{1,\dots,K\}} \pi_k \mathcal{N}\left(\mathbf{z}_{\text{PCA}, i} \,\big|\, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}\right)$$
  - **Secondary (Graph Modularity / `Leiden`)**: Constructs a shared nearest neighbor (SNN) graph on $\mathbf{Z}$ and optimizes modularity:
    $$\mathcal{H}_{\text{Leiden}} = \sum_c \left[ e_c - \gamma \frac{K_c^2}{2m} \right]$$
* **Biological Role**:
  Delineates anatomically coherent histological compartments (e.g., germinal centers, mantle zones, cortical layers I–VI, necrotic tumor cores, and invasive tumor-stroma boundaries) with sharp spatial boundaries.

---

#### 3. Branch 2: Denoised Continuous Imputation (`adata.layers['imputed']`)
* **Algorithm**:
  Manifold decoding directly from the phenotypic latent space through the dedicated non-linear RNA decoder:
  $$\hat{\mathbf{X}}_{\text{RNA}} = \text{Dec}_{\text{RNA}}(\mathbf{z}_{\text{sim}}) = \text{Linear}\left(\text{ReLU}\left(\mathbf{z}_{\text{sim}} \mathbf{W}_{d1} + \mathbf{b}_{d1}\right)\right) \mathbf{W}_{d2} + \mathbf{b}_{d2} \in \mathbb{R}^{N \times G}$$
  Stored persistently into AnnData: `adata.layers['imputed'] = rec_rna.detach().cpu().numpy()`.
* **Biological Role**:
  Spatial transcriptomics technologies (10x Visium, Stereo-seq, Slide-seq) suffer from massive technical dropout ($>70\text{–}90\%$ zeroes) due to low RNA capture efficiency. ASTRA's topological graph convolutions allow cells to borrow information from transcriptomic and spatial neighbors, restoring continuous biological expression gradients without artificial over-smoothing.

---

#### 4. Branch 3: Epigenomic Cis-Regulatory Mapping (Peak-to-Gene Links)
* **Algorithm**:
  In spatial ATAC-RNA co-profiling (e.g., Mouse Brain E11–E18), regulatory connections between candidate cis-regulatory elements (cCREs / open chromatin peaks) and target gene promoters are mapped across the intact tissue coordinate system:
  1. For each target gene $g$, define a genomic cis-regulatory window:
     $$W_g = \left[\text{TSS}_g - 500\text{ kb}, \; \text{TSS}_g + 500\text{ kb}\right]$$
  2. For all open peaks $p \in W_g$, compute the distance-decay-weighted Spearman rank correlation between peak accessibility $\mathbf{P}_{*p}$ and denoised gene expression $\hat{\mathbf{X}}_{*g}$:
     $$\text{LinkScore}(p, g) = \rho\left(\mathbf{P}_{*p}, \hat{\mathbf{X}}_{*g}\right) \times \exp\left(-\frac{|\text{dist}(p, \text{TSS}_g)|}{d_0}\right), \quad d_0 = 100\text{ kb}$$
  3. Filter significant links against a background permutation distribution ($q < 0.05$).
* **Biological Role**:
  Connects non-coding distal enhancers and proximal promoters to their target transcripts, uncovering lineage-specific transcription factor (TF) binding footprints and chromatin remodeling dynamics driving spatial tissue patterning.

---

#### 5. Convergence: Domain-Specific Biomarkers (`sc.tl.rank_genes_groups`)
* **Convergence Logic**:
  Branches 1 and 2 merge: the spatial domain labels $\hat{\mathbf{y}}$ (from Branch 1) provide the biological grouping, while the denoised imputation layer $\hat{\mathbf{X}}_{\text{RNA}}$ (from Branch 2) provides clean continuous feature values.
* **Algorithm**:
  Two-sided non-parametric Wilcoxon rank-sum test executed per domain:
  $$U_k = R_k - \frac{n_k(n_k + 1)}{2}, \quad z_k = \frac{U_k - \frac{n_k n_{\backslash k}}{2}}{\sqrt{\frac{n_k n_{\backslash k}(n_k + n_{\backslash k} + 1)}{12}}}$$
  Followed by Benjamini-Hochberg False Discovery Rate (FDR) control: $q_g \le 0.05$.
* **Why Convergence is Essential**:
  - Differential expression on raw counts suffers from high false-negative rates due to technical zeros, and false-positive rates due to spot-to-spot library size variance.
  - Computing DE on the imputed matrix guided by ASTRA's spatial domains yields crisp, statistically robust marker signatures with true biological log-fold changes ($\log_2\text{FC}$).

---

#### 6. Translational Downstream Leaf A: Polygenic Disease Risk Profiling (`scDRS`)
* **Algorithm**:
  Single-cell Disease Relevance Score (**`scDRS`**, Zhang et al., *Nature Genetics* 2022) links human Genome-Wide Association Study (GWAS) polygenic risk scores directly to spatial domains:
  1. Obtain GWAS trait-associated gene sets $\mathcal{G}_{\text{trait}}$ (e.g., Alzheimer's disease, Schizophrenia, Parkinson's, Multiple Sclerosis, Type 2 Diabetes) and gene effect weights $w_g$.
  2. Compute normalized spot-level disease relevance scores against $B=1,000$ expression-matched control gene sets:
     $$\text{scDRS}_i(\text{trait}) = \sum_{g \in \mathcal{G}_{\text{trait}}} w_g \hat{X}_{ig} - \frac{1}{B} \sum_{b=1}^B \sum_{g \in \mathcal{G}_{\text{ctrl}, b}} w_g \hat{X}_{ig}$$
  3. Aggregate spot scores within predicted spatial domains $\mathcal{C}_k$ using Monte Carlo permutation tests to compute domain-level disease enrichment $p$-values and FDRs.
* **Translational Impact**:
  Directly pinpoints which histological tissue microenvironments, cell niches, or cortical layers are primary anatomical substrates for polygenic human diseases, converting statistical genetics into spatial histopathology.

---

#### 7. Translational Downstream Leaf B: Therapeutic Discovery & Drug Repurposing (`CMAP` / `LINCS L1000`)
* **Algorithm**:
  Connectivity Map (**`CMap`**) / NIH **`LINCS L1000`** perturbational signature inversion:
  1. Formulate domain-specific pathological signatures:
     - $\mathbf{Q}_{\text{up}}$: Top 50 significantly upregulated biomarker genes in a target diseased domain (e.g., tumor core, fibrotic niche, inflamed stroma).
     - $\mathbf{Q}_{\text{down}}$: Top 50 downregulated genes.
  2. Screen against the LINCS L1000 database of $>30,000$ small-molecule perturbational gene expression profiles across diverse human cell lines.
  3. Calculate the bidirectional Kolmogorov-Smirnov enrichment connectivity score:
     $$\tau_c = \frac{\text{ES}_{\text{down}}(c) - \text{ES}_{\text{up}}(c)}{2} \in [-1, +1]$$
  4. Nominate candidate drugs exhibiting strong negative connectivity ($\tau_c \ll -0.80$, $p < 0.001$), signifying compounds that systematically reverse the pathological domain phenotype back toward normal tissue homeostasis.
* **Translational Impact**:
  Enables precision spatially-targeted drug repurposing, nominating FDA-approved compounds and small-molecule inhibitors tailored to specific pathogenic microenvironments without requiring de novo target development.

---

## 4. Hyperparameter Calibration & Alignment Table

| Hyperparameter | Symbol | Calibrated SOTA Value | Theoretical & Empirical Justification |
| :--- | :--- | :--- | :--- |
| **Reconstruction Weight** | $\beta$ | `25.0` | Balances scaled gene MSE gradients against spatial BCE loss gradients. |
| **Spatial Weight** | $\gamma$ | `10.0` | Enforces sharp domain boundaries and spatial smoothness. |
| **Regularization Weight**| $\delta$ | `1.0` | Keeps model weights disciplined; prevents feature explosion. |
| **L1 Penalty** | $\lambda_1$| `1e-4` | Promotes feature sparsity in high-dimensional gene decoder projections. |
| **L2 Penalty** | $\lambda_2$| `1e-3` | Enforces spherical, compact latent clustering geometries. |
| **Dropout Rate** | $p$ | `0.0` | Zero dropout prevents stochastic message-passing jitter on small spot graphs. |
| **Learning Rate** | $\eta$ | `1e-3` | Standard Adam optimizer ($\beta_1=0.9, \beta_2=0.999$). |
| **Training Epochs** | $T$ | `150` | The exact sweet spot proven in `res.txt` (prevents over-smoothing). |
| **Latent Dimension** | $d_{\text{out}}$ | `64` | Optimal capacity for representing complex multi-omics states. |
| **Hidden Dimension** | $d_{\text{hidden}}$ | `512` | GCN projection channel capacity. |
| **Mclust Components** | $n_{\text{comps}}$ | `20` | Prevents covariance singularity in R `Mclust(modelNames='EEE')`. |
| **Clustering Tool** | `TOOL` | `'mclust'` | Optimal Gaussian Mixture Modeling; fallback to KMeans if R is absent. |

---

## 5. Benchmark Performance Reference (`res.txt`)

When executed on the standard 6 spatial multi-omics benchmark datasets across random seeds, ASTRA v1 achieves state-of-the-art domain identification matching peak ARISE performance:

| Benchmark Dataset | Modality Pair | Ground Truth Domains ($K$) | SOTA Baseline ARI | SOTA Baseline NMI |
| :--- | :--- | :---: | :---: | :---: |
| **`10x_human_lymph_node_A1`** | Spatial RNA + ADT | 10 | **0.2911** | **0.3936** |
| **`10x_human_lymph_node_D1`** | Spatial RNA + ADT | 11 | **0.2604** | **0.3615** |
| **`Mouse_Brain_E11_S1`** | Spatial RNA + ATAC | 8 | **0.4202** | **0.5504** |
| **`Mouse_Brain_E13_S1`** | Spatial RNA + ATAC | 12 | **0.2018** | **0.4085** |
| **`Mouse_Brain_E15_S1`** | Spatial RNA + ATAC | 12 | **0.5525** | **0.5949** |
| **`Mouse_Brain_E18_S1`** | Spatial RNA + ATAC | 14 | **0.3632** | **0.5687** |

---

## 6. How to Run in Google Colab

1. **Upload Notebook**: Open [`ASTRA_Colab_Universal_v1.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/ASTRA_Colab_Universal_v1.ipynb) in Google Colab.
2. **Hardware Acceleration**: Navigate to **Runtime > Change runtime type** and select **T4 GPU**.
3. **Configure & Execute**: In **Cell 8**, edit the global configuration parameters directly:
   ```python
   DATASET_INDICES = [0]       # 0: Lymph Node A1, 1: D1, 2: Mouse Brain E11, etc.
   SEEDS = [42, 0, 1, 7, 123]  # Benchmark random seeds
   TOOL = 'mclust'             # Clustering tool: 'mclust' (recommended) or 'kmeans'
   EPOCHS = 150                # 150 epochs (Aligned with ARISE peak performance)
   DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   ```
4. Run all cells. The pipeline will automatically download dataset files, construct dual graphs, train for 150 epochs, cluster via `mclust`, log metrics to `results/ASTRA_v1_benchmark_results.csv`, and render side-by-side domain visualization plots.
