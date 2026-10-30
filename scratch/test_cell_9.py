# Cell 9: Main Execution Loop across Datasets & Seeds (DualGate-DEC)

RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results') if 'OUTPUT_DIR' in locals() else 'DualGate_DEC_outputs/results'
os.makedirs(RESULTS_DIR, exist_ok=True)

all_results = []
all_histories = {}
all_dataset_adata = {}

for d_idx in DATASET_INDICES:
    dataset_name, folder_url = CHOICES[d_idx]
    print(f"\n{'#'*80}\n STARTING DATASET: {dataset_name} (DualGate-DEC)\n{'#'*80}")

    rna_path, aux_path, anno_path, gt_col = resolve_dataset_files(dataset_name, folder_url)
    adata_RNA = sc.read_h5ad(rna_path)
    adata_aux = sc.read_h5ad(aux_path)
    anno_df = pd.read_csv(anno_path, index_col=0)

    # Safe ground truth extraction
    gt_values = anno_df[gt_col] if isinstance(anno_df[gt_col], pd.Series) else anno_df[gt_col].iloc[:, 0]
    adata_RNA.obs['ground_truth'] = gt_values.values
    adata_aux.obs['ground_truth'] = gt_values.values

    RNA_data, ADT_data, adata_RNA, adata_aux = preprocess_universal(adata_RNA, adata_aux, dataset_name)
    cell_positions = adata_RNA.obsm['spatial']
    graph_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device)

    spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, RNA_data.shape[0], device=device)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f"[+] Ground Truth Spatial Domains: {n_clusters} clusters")

    # Track best-performing seed representation for spatial visualization & AnnData export
    best_dataset_ari = -1.0
    top_emb = None
    top_labels = None
    top_imputed = None
    top_gates = None
    top_seed = SEEDS[0]

    for seed in SEEDS:
        print(f"\n{'-'*65}\n Dataset: {dataset_name} | Seed: {seed} | DualGate-DEC (180 Ep)\n{'-'*65}")
        set_seed(seed)

        model = DualGate_DEC(
            in_channels=RNA_data.shape[1],
            hidden_channels=512,
            out_channels=64,
            q_dim=ADT_data.shape[1],
            num_clusters=n_clusters,
            beta=25.0,
            gamma=10.0,
            delta=1.0,
            lambda_dec=LAMBDA_DEC,
            lambda_spatial=LAMBDA_SPATIAL
        ).to(device)

        best_emb, best_labels, best_imputed_rna, best_gates, best_ep, best_stg, hist = train_DualGate_DEC(
            model=model,
            data=graph_data,
            spatial_adj_norm=spatial_adj_norm,
            pretrain_epochs=PRETRAIN_EPOCHS,
            finetune_epochs=FINETUNE_EPOCHS,
            lr=LR,
            num_clusters=n_clusters,
            tool=TOOL,
            seed=seed,
            p_update_interval=P_UPDATE_INTERVAL
        )

        y_true = adata_RNA.obs['ground_truth'].astype(str)
        y_pred = best_labels.astype(str)

        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))
        ami = float(adjusted_mutual_info_score(y_true, y_pred))
        homo = float(homogeneity_score(y_true, y_pred))
        v_meas = float(v_measure_score(y_true, y_pred))
        fmi = float(fowlkes_mallows_score(y_true, y_pred))
        sil = float(silhouette_score(best_emb, best_labels))
        chi = float(calinski_harabasz_score(best_emb, best_labels))
        dbi = float(davies_bouldin_score(best_emb, best_labels))

        # Check if current seed achieves highest ARI for spatial export
        if ari > best_dataset_ari or top_emb is None:
            best_dataset_ari = ari
            top_seed = seed
            top_emb = best_emb
            top_labels = best_labels
            top_imputed = best_imputed_rna
            top_gates = best_gates

        print(f"\n[Final Result] {dataset_name} | Seed {seed} -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | Best Ep: {best_ep} [{best_stg}]")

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
            'best_stage': best_stg
        })

    # Dataset Summary across all seeds: Mean ± Standard Deviation
    dataset_rows = [r for r in all_results if r['dataset'] == dataset_name]
    df_d = pd.DataFrame(dataset_rows)
    metrics_to_report = ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']

    print(f"\n{'='*80}")
    print(f" DATASET BENCHMARK SUMMARY (Mean ± Std over {len(SEEDS)} Seeds): {dataset_name} (DualGate-DEC)")
    print(f"{'='*80}")
    for m in metrics_to_report:
        if m in df_d.columns:
            m_mean = df_d[m].mean()
            m_std = df_d[m].std()
            print(f"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}")
    print(f"{'='*80}\n")

    # Announce and save AnnData outputs for top-performing seed (Peak ARI)
    print(f"\n[Best ARI Seed Selected] {dataset_name} -> Seed {top_seed} achieved peak ARI ({best_dataset_ari:.4f}) and is preserved for spatial visualization and biomarker discovery.")
    adata_hvg = adata_RNA[:, adata_RNA.var['highly_variable']].copy()
    adata_hvg.obsm['DualGate_DEC_emb'] = top_emb
    adata_hvg.obs['DualGate_DEC_domain'] = pd.Categorical(top_labels.astype(str))
    adata_hvg.uns['selected_seed'] = int(top_seed)
    adata_hvg.uns['selected_ari'] = float(best_dataset_ari)
    if top_imputed is not None:
        adata_hvg.layers['imputed'] = top_imputed
    if top_gates is not None:
        g_sp, g_mod = top_gates
        adata_hvg.obsm['gate_spatial'] = g_sp
        adata_hvg.obsm['gate_modality'] = g_mod
        adata_hvg.obs['mean_rna_attention'] = g_mod.mean(axis=1)

    adata_hvg.write_h5ad(os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{dataset_name}.h5ad"))
    all_dataset_adata[dataset_name] = adata_hvg.copy()

    # Update parent adata_RNA
    adata_RNA.obsm['DualGate_DEC_emb'] = top_emb
    adata_RNA.obs['DualGate_DEC_domain'] = pd.Categorical(top_labels.astype(str))
    adata_RNA.uns['selected_seed'] = int(top_seed)
    if top_imputed is not None:
        imputed_full = (adata_RNA.X.toarray() if sp.issparse(adata_RNA.X) else np.array(adata_RNA.X, dtype=np.float32)).copy()
        hvg_mask = adata_RNA.var['highly_variable'].values
        imputed_full[:, hvg_mask] = top_imputed
        adata_RNA.layers['imputed'] = imputed_full



df_results = pd.DataFrame(all_results)
df_results.to_csv(os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"), index=False)
print(f"\nAll per-seed results saved to {RESULTS_DIR}/DualGate_DEC_benchmark_results.csv")

# Comprehensive Summary Table: Mean ± Std for All Datasets
summary_records = []
for d_name, group in df_results.groupby('dataset', sort=False):
    rec = {'Dataset': d_name, 'Seeds': len(group)}
    for m in ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    summary_records.append(rec)

summary_df = pd.DataFrame(summary_records)
summary_csv_path = os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_summary_mean_std.csv")
summary_df.to_csv(summary_csv_path, index=False)
print(f"Summary table saved to {summary_csv_path}\n")
print("=== FINAL UNIVERSAL BENCHMARK SUMMARY: DualGate-DEC (Mean ± Std across all Datasets) ===")
print(summary_df.to_string(index=False))
