# ASTRA: Adaptive Spatial-Transcriptomic & Multi-Omics Representation Architecture

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-torch__geometric-green.svg)](https://pyg.org/)
[![Colab](https://img.shields.io/badge/Google_Colab-T4_Ready-yellow.svg)](https://colab.research.google.com/)

---

## Quick Links
- **Comprehensive Documentation**: [`ASTRA_v1_Documentation.md`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/ASTRA_v1_Documentation.md)
- **Universal Google Colab Notebook**: [`ASTRA_Colab_Universal_v1.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/ASTRA_Colab_Universal_v1.ipynb)
- **Standalone Python Script**: [`astra_v0.py`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/astra_v0.py)

---

## 1. Overview

**ASTRA v1** is an unsupervised deep learning framework designed to integrate spatially resolved multi-omics data (spatial transcriptomics paired with spatial proteomics/ADT or spatial epigenomics/ATAC-seq). 

It utilizes a **tri-stream dual-graph architecture**, **pure continuous linear cross-modal projections**, **calibrated multi-task decoupled decoders**, and **spatial neighborhood regularization** to discover spatial tissue domains and domain-specific biomarker genes.

---

## 2. End-to-End Pipeline Architecture

### Comprehensive Pipeline Flow (Tree Structure)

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

### End-to-End Mermaid Architecture

```mermaid
flowchart TD
    subgraph DataPrep ["1. Harmonized Multi-Modal Preprocessing"]
        raw_rna["Raw Spatial RNA (Counts)"] --> rna_norm["Filter (min 10 cells) + HVG (3000) + Log1p + Scale"]
        raw_aux["Auxiliary Modality"] --> aux_check{"Modality Type?"}
        aux_check -- "10x ADT (Proteomics)" --> clr["Per-Cell CLR Normalization + Scale"]
        aux_check -- "Spatial ATAC (Epigenomics)" --> tfidf["TF-IDF + Normalize + Log1p + PCA (50 PCs)"]
    end

    subgraph Topology ["2. Dual-Graph Topology Construction"]
        coord["Spatial Coordinates (x, y)"] --> dist_graph["Spatial Proximity Graph (KNN, k=15)"]
        rna_norm --> sim_graph["RNA Similarity Graph (Cosine KNN, k=15)"]
        dist_graph & sim_graph --> intersect["Topological Consensus (E_sim ∩ E_dist)"]
        intersect --> common_graph["Common Consensus Graph E_common"]
    end

    subgraph Encoders ["3. Hierarchical Graph Convolutional Encoders"]
        rna_norm & sim_graph --> stream1["Stream 1: RNA Sim GCN -> z_sim"]
        rna_norm & dist_graph --> stream2["Stream 2: RNA Spatial GCN -> z_dist"]
        clr & common_graph --> stream3["Stream 3: Aux Modality GCN -> z_aux"]
        tfidf & common_graph --> stream3
    end

    subgraph Fusion ["4. Pure Linear Hierarchical Fusion (No ReLU!)"]
        stream1 & stream2 --> fuse1["Intra-RNA Fusion: Linear(128 -> 64) -> z_fused"]
        fuse1 & stream3 --> fuse2["Cross-Modal Fusion: Linear(128 -> 64) -> z_final"]
    end

    subgraph LossOpt ["5. Multi-Objective Decoupled Loss (150 Epochs)"]
        stream1 --> dec_rna1["RNA Decoder -> L_sim"]
        stream2 --> dec_rna2["RNA Decoder -> L_dist"]
        stream3 --> dec_aux["Aux Decoder -> L_aux"]
        fuse2 --> dec_joint["Joint Decoder -> L_rec"]
        fuse1 & dist_graph --> spatial_reg["Spatial BCE Regularization -> L_spatial"]
        dec_rna1 & dec_rna2 & dec_aux & dec_joint & spatial_reg --> total_loss["Total Loss = β*L_recon + γ*L_spatial + δ*L_reg"]
    end

    subgraph Downstream ["6. Downstream Translational Discovery Architecture"]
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

## 3. Core Modules & Algorithmic Foundations

| Module | Algorithm / Model | Why It Is Used | How It Is Implemented |
| :--- | :--- | :--- | :--- |
| **RNA Preprocessing** | `Seurat v3` HVG + `sc.pp.scale` | Prevents high-abundance housekeeping genes from washing out cell markers. | Selects top 3,000 HVGs on raw counts, normalizes total to $10^4$, applies $\ln(1+x)$, and standardizes to zero mean and unit variance. |
| **ADT Preprocessing** | Centered Log-Ratio (**CLR**) + Scale | Normalizes discrete antibody capture dynamics relative to spot background. | Computes geometric mean across proteins per cell: $\text{CLR}(x_i) = \ln(1 + x_i / g(x_i))$, followed by z-score scaling. |
| **ATAC Preprocessing**| **TF-IDF** + PCA | Balances ubiquitously open chromatin peaks against domain-specific regulatory regions. | Term Frequency times Inverse Document Frequency, followed by depth normalization, $\ln(1+x)$, and PCA reduction to 50 dimensions. |
| **Similarity Graph** | Cosine $k\text{-NN}$ ($k=15$) | Connects cells with identical transcriptional states regardless of physical distance. | Pairwise cosine similarity matrix with $k+1$ nearest neighbors, symmetrized via adjacency OR. |
| **Spatial Graph** | Euclidean $k\text{-NN}$ ($k=15$) | Models immediate spatial microenvironment niches. | Scikit-learn `kneighbors_graph` with Euclidean distance mode, symmetrized via maximum. |
| **Common Graph** | Pure Edge Intersection | Restricts auxiliary modality message passing to confirmed local cell niches. | Set intersection: $\mathcal{E}_{\text{common}} = \mathcal{E}_{\text{sim}} \cap \mathcal{E}_{\text{dist}}$. |
| **Dual GCN Encoders** | 2-stage GCN (RNA), 1-stage GCN (Aux) | Propagates localized feature representations across respective topologies. | First-order spectral graph convolutions: $\mathbf{H}^{(l+1)} = \sigma(\mathbf{\tilde{D}}^{-1/2}\mathbf{\tilde{A}}\mathbf{\tilde{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)})$. |
| **Hierarchical Fusion**| **Pure Linear Projections** | Preserves Gaussianity and unlocks full $[-\pi, +\pi]$ cosine range. | Stage 1: `Linear(128 -> 64)`. Stage 2: `Linear(128 -> 64)`. **No `ReLU`** to avoid 51.2% zero-clamping collapse. |
| **Decoupled Decoders** | Independent MLPs | Prevents stream collapse during gradient backpropagation. | `Dec_RNA` reconstructs from $\mathbf{z}_{\text{sim}}$ and $\mathbf{z}_{\text{dist}}$; `Dec_Aux` from $\mathbf{z}_{\text{aux}}$; `Dec_Joint` from $\mathbf{z}_{\text{final}}$. |
| **Spatial Regularization**| Binary Cross-Entropy on Cosine Similarities | Pulls spatial neighbors together while pushing non-neighbors apart in latent space. | $-\frac{1}{2}[\text{mean}(\mathbf{A}_{\text{nei}} \odot \ln(\sigma(\mathbf{S})) + \text{mean}((1-\mathbf{A}_{\text{nei}}) \odot \ln(1-\sigma(\mathbf{S})))]$. |
| **Domain Clustering** | R `Mclust(modelNames='EEE')` / `Leiden` | Identifies ellipsoidal spatial domains with equal shape, volume, and orientation. | PCA pre-reduction to 20 components, subset initialization (300 spots), and EM parameter estimation. |
| **Denoised Imputation**| Decoupled RNA Decoder | Rescues $>70\%$ technical dropout zeros for smooth marker expression gradients. | Manifold decoding $\hat{\mathbf{X}}_{\text{RNA}} = \text{Dec}_{\text{RNA}}(\mathbf{z}_{\text{sim}})$ stored in `adata.layers['imputed']`. |
| **Regulatory Mapping** | Cis-Regulatory Peak-to-Gene Links | Maps enhancer-promoter loops and transcription factor binding across space. | Distance-decay-weighted Spearman correlation between ATAC peak accessibility and imputed gene expression. |
| **Marker Discovery** | Wilcoxon Rank-Sum Test | Identifies domain-defining marker genes on continuous imputed data. | `sc.tl.rank_genes_groups` on `layers['imputed']` conditioned on spatial domain partitions. |
| **Disease Risk Mapping** | `scDRS` Genome Mapping | Pinpoints spatial niches driving polygenic human disease risk. | Integrates GWAS summary statistics with domain biomarker ranks via Monte Carlo permutation scoring. |
| **Drug Discovery** | `CMAP` / `LINCS L1000` Inversion | Discovers small molecules that reverse pathogenic domain expression signatures. | Bidirectional KS connectivity scoring against $>30,000$ perturbational compound profiles. |

---

## 4. Hyperparameter Calibration Table

| Hyperparameter | Symbol | Calibrated SOTA Value | Role in Optimization |
| :--- | :--- | :--- | :--- |
| **Reconstruction Weight** | $\beta$ | `25.0` | Balances scaled gene MSE gradients against spatial BCE loss. |
| **Spatial Regularization** | $\gamma$ | `10.0` | Enforces sharp domain boundaries and spatial coherence. |
| **Weight Regularization** | $\delta$ | `1.0` | Disciplines weight decay across model parameters. |
| **L1 Penalty** | $\lambda_1$| `1e-4` | Promotes feature sparsity in high-dimensional gene decoders. |
| **L2 Penalty** | $\lambda_2$| `1e-3` | Enforces spherical, compact latent clustering geometries. |
| **Dropout Rate** | $p$ | `0.0` | Eliminates message-passing variance on small spot graphs. |
| **Learning Rate** | $\eta$ | `1e-3` | Standard Adam optimizer ($\beta_1=0.9, \beta_2=0.999$). |
| **Training Epochs** | $T$ | `150` | Sweet spot in `res.txt` preventing over-smoothing. |
| **Latent Dimension** | $d_{\text{out}}$ | `64` | Multi-omics joint representation capacity. |
| **Hidden Dimension** | $d_{\text{hidden}}$ | `512` | GCN channel projection dimension. |
| **Mclust PCA Components**| $n_{\text{comps}}$ | `20` | Prevents singular covariance matrices in R `Mclust`. |

---

## 5. How to Run in Google Colab

1. Open [`ASTRA_Colab_Universal_v1.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/ASTRA_Colab_Universal_v1.ipynb) in Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. In **Cell 8**, configure your desired dataset index and random seeds:
   ```python
   DATASET_INDICES = [0]       # Choose: [0], [0, 1], or list(range(6))
   SEEDS = [42, 0, 1, 7, 123]  # Benchmark random seeds
   TOOL = 'mclust'             # SOTA GMM clustering tool
   EPOCHS = 150                # Calibrated SOTA epochs
   DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   ```
4. Run all cells. All outputs will be saved in `results/`:
   - `results/ASTRA_v1_benchmark_results.csv`: Iterative metric logs (ARI, NMI, AMI, Silhouette, DBI, CHI).
   - `results/ASTRA_v1_markers_{dataset_name}.csv`: Top 10 domain biomarker genes.
   - Interactive Matplotlib side-by-side spatial domain plots (Cell 9).
