# 3.1 Ablation Studies 

### 3.1.1 Ablation Study

To evaluate the contribution of each component in DualGate-DEC, we performed a controlled ablation study across all spatial multi-omics benchmark datasets. All variants were evaluated in a fully unsupervised manner: ground-truth labels were used only for *post hoc* metric calculation and were never used during feature learning, neighbor aggregation, or model selection. Unless otherwise noted, all variants use the same preprocessing pipeline, graph construction ($k=15$), latent dimension ($d=64$), and training settings so that differences in performance reflect architectural choices rather than implementation differences. Each variant was run across nine independent random seeds to evaluate stability, with results reported as the mean ± standard deviation.

To provide focused comparisons across both platforms, we report detailed results for two representative benchmarks in the main text: **Human Lymph Node D1** (**Table 3.1a**; spatial transcriptome–proteome co-profiling) and **Mouse Embryo Brain E18_S1** (**Table 3.1b**; spatial epigenome–transcriptome co-profiling). Complete ablation results across all six datasets are provided in the Supplementary Material (Supplementary Tables S1–S6).

---

#### Table 3.1a: Ablation study on 10x Human Lymph Node D1 (RNA + ADT)


| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | Sil ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.3334 ± 0.0157** | **0.3843 ± 0.0088** | **0.3789 ± 0.0088** | 0.3354 ± 0.0150 | 0.9129 ± 0.0726 |
| **1-Layer Encoder** | 0.2600 ± 0.0172 | 0.3679 ± 0.0086 | 0.3626 ± 0.0086 | 0.3169 ± 0.0087 | 0.9562 ± 0.0259 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.3180 ± 0.0237 | 0.3821 ± 0.0123 | 0.3768 ± 0.0124 | 0.2668 ± 0.0190 | 1.0635 ± 0.0746 |
| **w/o DEC (After Training Mclust)** | 0.3060 ± 0.0224 | 0.3721 ± 0.0083 | 0.3669 ± 0.0084 | 0.2270 ± 0.0177 | 1.1877 ± 0.0319 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.2681 ± 0.0070 | 0.3698 ± 0.0057 | 0.3644 ± 0.0058 | 0.2633 ± 0.0125 | 1.1019 ± 0.0411 |
| **w/o L1/L2 Regularization** | 0.2688 ± 0.0454 | 0.3645 ± 0.0192 | 0.3594 ± 0.0193 | 0.2069 ± 0.0108 | 1.2792 ± 0.0637 |
| **w/o Reconstruction Loss** | 0.2857 ± 0.0396 | 0.3656 ± 0.0184 | 0.3603 ± 0.0184 | 0.1860 ± 0.0178 | 1.3095 ± 0.1199 |
| **w/o Spatial Regularization** | 0.2055 ± 0.0115 | 0.3350 ± 0.0158 | 0.3295 ± 0.0160 | **0.3755 ± 0.0101** | **0.8409 ± 0.0219** |

---

#### Table 3.1b: Ablation study on Mouse Embryo Brain E18_S1 (RNA + ATAC)


| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | Sil ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.4888 ± 0.0179** | 0.5909 ± 0.0068 | 0.5833 ± 0.0069 | **0.2283 ± 0.0071** | 1.3680 ± 0.0714 |
| **1-Layer Encoder** | 0.4883 ± 0.0502 | **0.6032 ± 0.0086** | **0.5959 ± 0.0087** | 0.2187 ± 0.0113 | 1.5153 ± 0.0981 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.4823 ± 0.0223 | 0.5882 ± 0.0112 | 0.5805 ± 0.0114 | 0.2025 ± 0.0059 | 1.5001 ± 0.0730 |
| **w/o DEC (After Training Mclust)** | 0.3726 ± 0.0241 | 0.5663 ± 0.0114 | 0.5585 ± 0.0116 | 0.1274 ± 0.0080 | 2.1874 ± 0.0706 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.4669 ± 0.0266 | 0.5977 ± 0.0062 | 0.5904 ± 0.0063 | 0.1990 ± 0.0060 | 1.7156 ± 0.0700 |
| **w/o L1/L2 Regularization** | 0.4402 ± 0.0664 | 0.5774 ± 0.0189 | 0.5696 ± 0.0192 | 0.1827 ± 0.0071 | 1.9435 ± 0.1581 |
| **w/o Reconstruction Loss** | 0.3245 ± 0.0384 | 0.5226 ± 0.0327 | 0.5140 ± 0.0333 | 0.1852 ± 0.0053 | 1.7703 ± 0.1409 |
| **w/o Spatial Regularization** | 0.4139 ± 0.0158 | 0.5782 ± 0.0078 | 0.5704 ± 0.0080 | 0.2259 ± 0.0031 | **1.3386 ± 0.0233** |

---

Across all six benchmark datasets, removing either the reconstruction loss causes the largest drop in clustering accuracy. This confirms that reconstructing features preserves biological signal, while spatial regularization keeps tissue regions smooth and connected. While simpler models like a single-layer encoder or linear fusion perform reasonably on uniform tissue layers, they struggle on more heterogeneous tissues. We selected the **Full Model** as our default setting because it achieves the highest overall accuracy (macro-average ARI of $0.4001 \pm 0.1131$) and provides the most reliable clustering across both multi-omics platforms.

---

### 3.1.2 Hyperparameter Sensitivity Analysis

To examine model stability across different parameter settings, we evaluated DualGate-DEC across three key hyperparameters: the spatial regularization weight ($\gamma$), the number of neighbors ($k$), and the Potts consensus weight ($\lambda$) on Human Lymph Node D1 and Mouse Brain E18_S1 (**Fig. 2**). Complete sensitivity results and performance tables across all six benchmark datasets are provided in the Supplementary data (Supplementary Tables S7–S10).

Fig. 2. Hyperparameter sensitivity analysis of DualGate-DEC across three key parameters on (**a**) 10x Human Lymph Node D1 and (**b**) Mouse Embryo Brain E18_S1.

We selected the default parameter set ($k=15$, $\gamma=10.0$, and $\lambda=0.15$) because it provides the best balance between noise reduction and boundary sharpness across both datasets. Lower values do not provide enough spatial smoothing, leaving noisy domain boundaries, while excessively high values risk over-smoothing transitions between adjacent tissue regions. These default values ensure reliable and consistent domain identification across both lymphoid tissues and embryonic brain sections without requiring manual tuning for each dataset.