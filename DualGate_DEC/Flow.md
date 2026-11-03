
```
                      ┌────────────────────────────────────────────────────────┐
                      │              INPUT SPATIAL MULTI-OMICS DATA            │
                      │  • Transcriptomics: Raw RNA matrix (N spots × G genes) │
                      │  • Auxiliary Omics: CITE-seq ADT (Proteomics) or       │
                      │                     MISAR-seq ATAC (Epigenomics)       │
                      │  • Spatial Coordinates: Physical (x, y) spot positions │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌──────────────────────────────────────────────────────────┐
                      │  STEP 1: ASSAY-AWARE UNIVERSAL PREPROCESSING             │
                      │  • X_RNA: Top 3,000 HVGs, Library Normalization, log1p   │
                      │  • X_ADT: Zero-Safe Centered Log-Ratio (CLR) per spot    │
                      │  • X_ATAC: TF-IDF → L1 Cell-Norm → log1p → PCA (50 PCs)  │
                      └──────────────────────────┬───────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 2: MULTI-VIEW CONSENSUS GRAPH CONSTRUCTION       │
                      │  • Similarity Graph (G_sim):  Cosine KNN on expression │
                      │  • Distance Graph (G_dist):    Euclidean KNN on space  │
                      │  • Consensus Graph (G_comm):   Pure Edge Intersection  │
                      │    (G_comm = G_sim ∩ G_dist, filters boundary noise)   │
                      │  • Row-Stochastic Potts Operator:                      │
                      │    A_norm = D^(-1) * (A_dist + I)  (Row sums to 1.0)   │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────────────────────┐
                      │  STEP 3: DUAL-GCN ENCODER FEATURE EXTRACTION                           │
                      │  • Stream 1: x_RNA, G_sim  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_sim    │
                      │  • Stream 2: x_RNA, G_dist  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_dist  │
                      │  • Stream 3: x_aux, G_comm  ─► GCN(Q→64) via G_comm         ─► Z_pro   │
                      └──────────────────────────┬─────────────────────────────────────────────┘
                                                 │
                                                 ▼
                      ┌──────────────────────────────────────────────────────────────┐
                      │  STEP 4: HIERARCHICAL SPOT-ADAPTIVE GATED FUSION             │
                      │                                                              │
                      │  [Level 1: Intra-Modality Spatial Boundary Gate]             │
                      │  g_spatial = Sigmoid(W_sp [Z_sim || Z_dist] + b_sp)          │
                      │  Z_fused   = W_out1 (g_spatial ⊙ Z_sim + (1-g_sp) ⊙ Z_dist)  │
                      │  (At boundaries: g_sp → 1 [keeps RNA]; in core: g_sp → 0)    │
                      │                                                              │
                      │  [Level 2: Cross-Omics Modality Gate]                        │
                      │  g_modality = Sigmoid(W_mod [Z_fused || Z_pro] + b_mod)      │
                      │  Z_final    = W_out2 (g_mod ⊙ Z_fused + (1-g_mod) ⊙ Z_pro)   │
                      │  (Dynamically balances RNA vs. Protein/Chromatin)            │
                      └──────────────────────────┬───────────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 5: DECOUPLED MULTI-TASK DECODER RECONSTRUCTION   │
                      │  Shared Intermediate Layer: H_dec = ReLU(W_dec1 Z)     │
                      │  Independent linear heads reconstruct:                 │
                      │  • Joint multi-omics: X̂_joint = W_dec5 H_dec(Z_final)   │
                      │  • RNA similarity:    X̂_sim   = W_dec2 H_dec(Z_sim)     │
                      │  • RNA spatial dist:  X̂_dist  = W_dec2 H_dec(Z_dist)    │
                      │  • Auxiliary omics:   X̂_aux   = W_dec4 H_dec(Z_pro)     │
                      │  (Decoupled heads prevent intermediate stream collapse)│
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 6: STAGE 1 REPRESENTATION PRE-TRAINING (80 Ep)   │
                      │  • Objective: L = 25*L_rec + 10*L_spatial + 1.0*L_reg  │
                      │  • L_rec = ||X_joint - X̂_joint||² + ||X_RNA - X̂_sim||² │
                      │            + ||X_RNA - X̂_dist||² + ||X_aux - X̂_aux||²  │
                      │  • L_spatial: Graph contrastive loss on Z_fused        │
                      │  • Evaluates unsupervised Silhouette score every epoch │
                      │  • Continuously tracks and saves peak checkpoint state │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 7: PEAK SILHOUETTE BRIDGE HANDOVER               │
                      │  1. Rewind model weights to peak Stage-1 state_dict:   │
                      │     Θ ← Θ*(t_peak) (Reverses late-epoch drift)         │
                      │  2. Forward pass extracts aligned manifold: Z*_final   │
                      │  3. Seed DEC cluster prototypes:                       │
                      │     μ_k = KMeans(Z*_final, n_clusters=K, n_init=20)    │
                      │     (Guarantees 100% coordinate alignment & zero shock)│
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 8: STAGE 2 CALIBRATED POTTS DEC FINE-TUNING      │
                      │          (100 Epochs | Gentle lr = 1e-4)               │
                      │                                                        │
                      │  1. Student-t Soft Probability:                        │
                      │     q_ik = (1 + ||z_i - μ_k||²)^(-1) / Sum             │
                      │  2. Potts Neighborhood Consensus (Frozen T = 5 Ep):    │
                      │     C_ik = (A_norm * Q)_ik (Neighbor probability avg)  │
                      │     p_ik ∝ p_dec_ik * exp(λ_spatial * C_ik)            │
                      │  3. Calibrated Loss Function:                          │
                      │     L = 5*L_rec + 10*L_sp + 1.0*L_reg + 1.0*KL(P || Q) │
                      │  4. Dual-Hypothesis Evaluation every epoch:            │
                      │     GPU Argmax Q vs. KMeans (Picks highest silhouette) │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌─────────────────────────────────────────────────────────────┐
                      │  STEP 9: OUTPUT ARTIFACTS & BIOLOGICAL INTERPRETABILITY     │
                      │  • AnnData with domain labels (.obs['DualGate_DEC_domain']) |
                      │  • Spatial attention maps (.obs['mean_rna_attention'])      │
                      │  • Denoised imputed RNA layer (.layers['imputed'])          │
                      │  • Automated Wilcoxon domain marker gene tables             │
                      └─────────────────────────────────────────────────────────────┘
```