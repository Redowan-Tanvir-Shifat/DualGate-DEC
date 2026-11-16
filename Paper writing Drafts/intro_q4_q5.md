# Introduction Roadmap — Answers to Questions 4 & 5

### 4. Spatial Multi-Omics Methods: Approaches and Limitations

Recent spatial multi-omics methods aim to jointly model molecular profiles and physical tissue coordinates, yet each faces notable limitations. **SpatialGlue** (Long *et al.*, 2024) constructs separate spatial and feature graphs for each modality and combines them via dual attention, but building independent feature graphs on sparse or low-dimensional auxiliary assays (such as 31-protein ADTs or ATAC peaks) introduces noisy edges and run-to-run instability. **MISO** (Coleman *et al.*, 2025) extracts multi-modal features through deep interaction fusion, yet its uniform cross-modal weighting lacks spot-level adaptivity and can fragment heterogeneous tissue interiors under high assay sparsity. **SMART** (Du *et al.*, 2026) leverages modular graph neural networks with triplet metric learning for scalable integration, while **spaLLM** (Li *et al.*, 2025) incorporates pre-trained large language model gene priors into multi-view graph attention; however, SMART lacks spatially regularized deep clustering to sharpen fine boundaries, and spaLLM depends on external gene-level language priors that are less applicable to unannotated ATAC peaks or arbitrary antibody panels. More recently, **ARISE** (Wang *et al.*, 2026) introduced an RNA-anchored shared-edge consensus graph to suppress auxiliary noise, yet it still relies on static linear projections to fuse features uniformly across all spots and leaves clustering disconnected from end-to-end optimization.

---

### 5. Research Gap: What Specific Unresolved Problems Motivate DualGate-DEC?

These limitations highlight three unresolved challenges that motivate **DualGate-DEC**. First, existing frameworks either build noisy per-modality graphs (Long *et al.*, 2024) or apply fixed, uniform fusion weights across the entire tissue (Coleman *et al.*, 2025; Wang *et al.*, 2026), preventing individual spots from dynamically balancing spatial smoothing against local molecular identity or transcriptomics against auxiliary omics at sharp tissue boundaries. Second, most graph autoencoder approaches decouple representation learning from clustering—relying on *post hoc* K-Means or Mclust over static embeddings (Long *et al.*, 2024; Li *et al.*, 2025; Wang *et al.*, 2026)—which leaves cluster boundaries diffuse in latent space without an active, spatially regularized clustering objective. Third, several existing models exhibit noticeable variance across random initializations or depend on external pre-trained priors (Li *et al.*, 2025; Du *et al.*, 2026), underscoring the need for a fully unsupervised, end-to-end framework that unifies hierarchical spot-adaptive gating with spatial Potts deep embedding clustering (DEC) to achieve stable, accurate domain identification across diverse spatial multi-omics platforms.

---

### Verified References

* **Long *et al.* (2024):** Long, Y., Ang, K. S., Li, M., *et al.* Deciphering spatial domains from spatial multi-omics with SpatialGlue. *Nature Methods*, **21**(9), 1658–1667. DOI: [`10.1038/s41592-024-02316-4`](https://doi.org/10.1038/s41592-024-02316-4)
* **Coleman *et al.* (2025):** Coleman, K., Hu, J., Schroeder, A., *et al.* Resolving tissue complexity by multimodal spatial omics modeling with MISO. *Nature Methods*. DOI: [`10.1038/s41592-024-02574-2`](https://doi.org/10.1038/s41592-024-02574-2)
* **Li *et al.* (2025):** Li, L., Dong, L., Zhang, H., Xu, D., & Li, Y. spaLLM: enhancing spatial domain analysis in multi-omics data through large language model integration. *Briefings in Bioinformatics*, **26**(4), bbaf304. DOI: [`10.1093/bib/bbaf304`](https://doi.org/10.1093/bib/bbaf304)
* **Du *et al.* (2026):** Du, Z., Chen, Q., Huang, W., Chen, J., & Zheng, X. SMART: spatial multi-omic aggregation using graph neural networks and metric learning. *Nature Communications*. DOI: [`10.1038/s41467-026-70821-5`](https://doi.org/10.1038/s41467-026-70821-5)
* **Wang *et al.* (2026):** Wang, X., Su, Y., Hao, G., Wang, M., Wang, Y., & Li, X. ARISE: RNA-anchored shared-edge topology and hierarchical fusion for spatial multi-omics integration. *Bioinformatics*, **42**(7), btag465. DOI: [`10.1093/bioinformatics/btag465`](https://doi.org/10.1093/bioinformatics/btag465)

