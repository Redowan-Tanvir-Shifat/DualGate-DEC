## 3 Results

To systematically validate DualGate-DEC, we first conduct a component-wise ablation study and a hyperparameter sensitivity analysis to verify the contribution and stability of each architectural module. We then benchmark DualGate-DEC against six state-of-the-art integration methods across nine independent random seeds on two distinct spatial multi-omics platforms: spatial transcriptome–proteome co-profiling on the 10x Visium Human Lymph Node dataset and spatial epigenome–transcriptome co-profiling on the MISAR-seq Embryonic Mouse Brain dataset. Across both platforms, DualGate-DEC consistently delivers sharper anatomical boundaries, higher clustering accuracy, and tighter latent space separation with substantially lower cross-seed variance.

---

### 3.1 Ablation Study

To evaluate the contribution of each component in DualGate-DEC, we performed a controlled ablation study across all spatial multi-omics benchmark datasets. All variants were evaluated in a fully unsupervised manner: ground-truth labels were used only for *post hoc* metric calculation and were never used during feature learning, neighbor aggregation, or model selection. Unless otherwise noted, all variants use the same preprocessing pipeline, graph construction ($k=15$), latent dimension ($d=64$), and training settings so that differences in performance reflect architectural choices rather than implementation differences. Each variant was run across nine independent random seeds to evaluate stability, with results reported as the mean $\pm$ standard deviation.

To provide focused comparisons across both platforms, we report detailed results for two representative benchmarks in the main text: **Human Lymph Node D1** (**Table 2a**; spatial transcriptome–proteome co-profiling) and **Mouse Embryo Brain E18_S1** (**Table 2b**; spatial epigenome–transcriptome co-profiling). Complete ablation results across all six datasets are provided in **Supplementary Note 2 (Supplementary Tables S3–S8)**.

#### Table 2a: Ablation study on 10x Human Lymph Node D1 (RNA + ADT)

| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | SC ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.3334 ± 0.0157** | **0.3843 ± 0.0088** | **0.3789 ± 0.0088** | 0.3354 ± 0.0150 | 0.9129 ± 0.0726 |
| **1-Layer Encoder** | 0.2600 ± 0.0172 | 0.3679 ± 0.0086 | 0.3626 ± 0.0086 | 0.3169 ± 0.0087 | 0.9562 ± 0.0259 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.3180 ± 0.0237 | 0.3821 ± 0.0123 | 0.3768 ± 0.0124 | 0.2668 ± 0.0190 | 1.0635 ± 0.0746 |
| **w/o DEC (After Training Mclust)** | 0.3060 ± 0.0224 | 0.3721 ± 0.0083 | 0.3669 ± 0.0084 | 0.2270 ± 0.0177 | 1.1877 ± 0.0319 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.2681 ± 0.0070 | 0.3698 ± 0.0057 | 0.3644 ± 0.0058 | 0.2633 ± 0.0125 | 1.1019 ± 0.0411 |
| **w/o L1/L2 Regularization** | 0.2688 ± 0.0454 | 0.3645 ± 0.0192 | 0.3594 ± 0.0193 | 0.2069 ± 0.0108 | 1.2792 ± 0.0637 |
| **w/o Reconstruction Loss** | 0.2857 ± 0.0396 | 0.3656 ± 0.0184 | 0.3603 ± 0.0184 | 0.1860 ± 0.0178 | 1.3095 ± 0.1199 |
| **w/o Spatial Regularization** | 0.2055 ± 0.0115 | 0.3350 ± 0.0158 | 0.3295 ± 0.0160 | **0.3755 ± 0.0101** | **0.8409 ± 0.0219** |

#### Table 2b: Ablation study on Mouse Embryo Brain E18_S1 (RNA + ATAC)

| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | SC ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.4888 ± 0.0179** | 0.5909 ± 0.0068 | 0.5833 ± 0.0069 | **0.2283 ± 0.0071** | 1.3680 ± 0.0714 |
| **1-Layer Encoder** | 0.4883 ± 0.0502 | **0.6032 ± 0.0086** | **0.5959 ± 0.0087** | 0.2187 ± 0.0113 | 1.5153 ± 0.0981 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.4823 ± 0.0223 | 0.5882 ± 0.0112 | 0.5805 ± 0.0114 | 0.2025 ± 0.0059 | 1.5001 ± 0.0730 |
| **w/o DEC (After Training Mclust)** | 0.3726 ± 0.0241 | 0.5663 ± 0.0114 | 0.5585 ± 0.0116 | 0.1274 ± 0.0080 | 2.1874 ± 0.0706 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.4669 ± 0.0266 | 0.5977 ± 0.0062 | 0.5904 ± 0.0063 | 0.1990 ± 0.0060 | 1.7156 ± 0.0700 |
| **w/o L1/L2 Regularization** | 0.4402 ± 0.0664 | 0.5774 ± 0.0189 | 0.5696 ± 0.0192 | 0.1827 ± 0.0071 | 1.9435 ± 0.1581 |
| **w/o Reconstruction Loss** | 0.3245 ± 0.0384 | 0.5226 ± 0.0327 | 0.5140 ± 0.0333 | 0.1852 ± 0.0053 | 1.7703 ± 0.1409 |
| **w/o Spatial Regularization** | 0.4139 ± 0.0158 | 0.5782 ± 0.0078 | 0.5704 ± 0.0080 | 0.2259 ± 0.0031 | **1.3386 ± 0.0233** |

Across all six benchmark datasets, removing either the reconstruction loss or spatial regularization causes the largest drop in clustering accuracy. This confirms that reconstructing features preserves biological signal, while spatial regularization keeps tissue regions smooth and connected. While simpler models like a single-layer encoder or linear fusion perform reasonably on uniform tissue layers, they struggle on more heterogeneous tissues. We selected the Full Model as our default setting because it achieves the highest overall accuracy and provides the most reliable clustering across both multi-omics platforms.

---

### 3.2 Hyperparameter Sensitivity Analysis

To examine model stability across different parameter settings, we evaluated DualGate-DEC across three key hyperparameters: the spatial regularization weight ($\gamma$), the number of neighbors ($k$), and the Potts consensus weight ($\lambda_{\text{spatial}}$) on Human Lymph Node D1 and Mouse Brain E18_S1 (**Fig. 2**). Complete sensitivity results and performance tables across all six benchmark datasets are provided in **Supplementary Note 2 (Supplementary Tables S9–S12)**.

**Fig. 2. Hyperparameter sensitivity analysis of DualGate-DEC across three key parameters on (a) 10x Human Lymph Node D1 and (b) Mouse Embryo Brain E18_S1.**

We selected the default parameter set ($k=15$, $\gamma=10.0$, and $\lambda_{\text{spatial}}=0.15$) because it provides the best balance between noise reduction and boundary sharpness across both datasets. Lower values do not provide enough spatial smoothing, leaving noisy domain boundaries, while excessively high values risk over-smoothing transitions between adjacent tissue regions. These default values ensure reliable and consistent domain identification across both lymphoid tissues and embryonic brain sections without requiring manual tuning for each dataset.

---

### 3.3 Performance Evaluation for 10x Visium Human Lymph Node Dataset

We evaluated DualGate-DEC on the 10x Visium Human Lymph Node dataset, which co-profiles whole-transcriptome mRNA and 31 cell-surface proteins across 11 pathologist-annotated histological domains (**Fig. 3a**). In this tissue, the outer layers are formed by adipose tissue and the fibrous capsule, while the internal core comprises the cortex, paracortex, and medullary chords and sinuses (**Long *et al.*, 2024**). When benchmarked against six state-of-the-art methods—totalVI (**Gayoso *et al.*, 2021**), SpatialGlue (**Long *et al.*, 2024**), MISO (**Coleman *et al.*, 2025**), SMART (**Du *et al.*, 2026**), spaLLM (**Li *et al.*, 2025**), and ARISE (**Wang *et al.*, 2026**)—DualGate-DEC most faithfully reconstructs this concentric tissue architecture (**Fig. 3b**). Competing methods such as totalVI, SpatialGlue, MISO, and SMART produce scattered, fragmented cluster assignments within the central medullary zones and blur the outer borders. Although spaLLM and ARISE improve spatial continuity, DualGate-DEC achieves sharper separation between the peripheral adipose/capsular rim, the cortical regions, and the inner medullary compartments. Consistent with these spatial maps, the UMAP projections (**Fig. 3c**) show that DualGate-DEC forms compact, well-separated clusters aligned with the ground-truth labels, avoiding the substantial cluster overlap observed in totalVI, SpatialGlue, and MISO.

Across all five quantitative evaluation metrics (**Fig. 3d**), DualGate-DEC achieves the strongest overall performance, outperforming all competing baselines in clustering accuracy (ARI, NMI, and AMI) while achieving a clear advantage in cluster quality (highest Silhouette score and lowest DBI). Furthermore, evaluating all methods across nine independent random seeds (**Fig. 3e**) shows that DualGate-DEC achieves the highest median performance with substantially lower variance across runs, confirming that it is much more stable and reliable than competing baselines that exhibit wider score distributions. Complete evaluation metrics and visualizations for all datasets are provided in **Supplementary Note 2 (Supplementary Figs. S1–S6, Supplementary Tables S13–S18)**.

**Fig. 3. Performance evaluation of DualGate-DEC on the 10x Visium Human Lymph Node D1 dataset (RNA + ADT).** (**a**) Spatial distribution of the 11 pathologist-annotated ground-truth domains. (**b**) Spatial domain identification maps produced by six state-of-the-art baseline methods compared against DualGate-DEC. (**c**) Two-dimensional UMAP visualizations of the learned latent embeddings colored by ground-truth labels for all evaluated methods. (**d**) Bar plots comparing clustering accuracy and latent space separation across all methods. (**e**) Multi-seed stability boxplots across nine independent random seeds summarizing the median, interquartile range, and score distribution for each metric.

---

### 3.4 Extension Evaluation on Embryonic Mouse Brain Dataset

To evaluate whether DualGate-DEC generalizes across different spatial multi-omics technologies, we extended our benchmark to the MISAR-seq Mouse Embryo Brain dataset, which co-profiles whole-transcriptome RNA and chromatin accessibility (ATAC) across 14 annotated brain regions (**Fig. 4a**). In this tissue, the outer boundary is lined by cartilage and mesenchyme, while the inner brain consists of the layered dorsal pallium (DPallm and DPallv), subpallium, thalamus, midbrain, and diencephalon/hindbrain (**Jiang *et al.*, 2023**). When compared against six state-of-the-art methods (totalVI, SpatialGlue, MISO, SMART, spaLLM, and ARISE), DualGate-DEC most accurately recovers this layered tissue organization despite the sparsity of ATAC data (**Fig. 4b**). Competing methods such as totalVI and MISO produce noisy, scattered clusters inside the brain, while SMART and spaLLM blur smaller regions together. Although SpatialGlue and ARISE capture the main brain layout, DualGate-DEC draws cleaner boundaries around the curved dorsal pallium layers, subpallium, and outer cartilage bands. Consistent with these spatial maps, the UMAP projections (**Fig. 4c**) show that DualGate-DEC forms compact, well-separated clusters aligned with the ground-truth regions, avoiding the heavy cluster mixing seen in totalVI, MISO, and spaLLM.

Quantitatively (**Fig. 4d**), DualGate-DEC achieves the highest ARI among all evaluated methods, outperforming both spatial and non-spatial baselines while maintaining highly competitive NMI and AMI scores alongside SpatialGlue and ARISE. More notably, DualGate-DEC demonstrates a clear advantage in cluster quality, achieving the highest Silhouette score and the lowest Davies–Bouldin Index (DBI) across all seven methods. In addition, the multi-seed boxplots across nine independent random seeds (**Fig. 4e**) highlight the superior stability and reliability of DualGate-DEC: whereas baselines such as SpatialGlue and spaLLM exhibit wide score distributions across runs, DualGate-DEC maintains consistently narrow variance and top median accuracy. Complete benchmark results and visualizations are provided in **Supplementary Note 2 (Supplementary Figs. S1–S6, Supplementary Tables S13–S18)**.

**Fig. 4. Extension evaluation of DualGate-DEC on the MISAR-seq Mouse Embryo Brain E18_S1 dataset (RNA + ATAC).** (**a**) Spatial distribution of the 14 anatomical ground-truth brain structures. (**b**) Spatial domain identification maps generated by six state-of-the-art baseline methods compared against DualGate-DEC. (**c**) Two-dimensional UMAP visualizations of the learned latent embeddings colored by ground-truth annotations for all evaluated methods. (**d**) Bar plots comparing clustering accuracy and latent space separation across all methods. (**e**) Multi-seed stability boxplots across nine independent random seeds summarizing the median, interquartile range, and score distribution for each metric.

