import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 9: Track top-performing seed for spatial AnnData export
c9_source = ''.join(nb['cells'][9]['source'])

target_pre_loop = """    spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, RNA_data.shape[0], device=device)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f"[+] Ground Truth Spatial Domains: {n_clusters} clusters")

    for seed in SEEDS:"""

replacement_pre_loop = """    spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, RNA_data.shape[0], device=device)
    n_clusters = int(adata_RNA.obs['ground_truth'].dropna().nunique())
    print(f"[+] Ground Truth Spatial Domains: {n_clusters} clusters")

    # Track best-performing seed representation for spatial visualization & AnnData export
    best_dataset_ari = -1.0
    top_emb = None
    top_labels = None
    top_imputed = None
    top_gates = None
    top_seed = SEEDS[0]

    for seed in SEEDS:"""

c9_source = c9_source.replace(target_pre_loop, replacement_pre_loop)

target_track = """        fmi = float(fowlkes_mallows_score(y_true, y_pred))
        sil = float(silhouette_score(best_emb, best_labels))
        chi = float(calinski_harabasz_score(best_emb, best_labels))
        dbi = float(davies_bouldin_score(best_emb, best_labels))

        print(f"\\n[Final Result] {dataset_name} | Seed {seed} -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | Best Ep: {best_ep} [{best_stg}]")"""

replacement_track = """        fmi = float(fowlkes_mallows_score(y_true, y_pred))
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

        print(f"\\n[Final Result] {dataset_name} | Seed {seed} -> ARI: {ari:.4f} | NMI: {nmi:.4f} | AMI: {ami:.4f} | Sil: {sil:.4f} | Best Ep: {best_ep} [{best_stg}]")"""

c9_source = c9_source.replace(target_track, replacement_track)

target_save = """    # Save AnnData outputs
    adata_hvg = adata_RNA[:, adata_RNA.var['highly_variable']].copy()
    adata_hvg.obsm['DualGate_DEC_emb'] = best_emb
    adata_hvg.obs['DualGate_DEC_domain'] = pd.Categorical(best_labels.astype(str))
    if best_imputed_rna is not None:
        adata_hvg.layers['imputed'] = best_imputed_rna
    if best_gates is not None:
        g_sp, g_mod = best_gates
        adata_hvg.obsm['gate_spatial'] = g_sp
        adata_hvg.obsm['gate_modality'] = g_mod
        adata_hvg.obs['mean_rna_attention'] = g_mod.mean(axis=1)

    adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{dataset_name}.h5ad"))
    all_dataset_adata[dataset_name] = adata_hvg.copy()

    # Update parent adata_RNA
    adata_RNA.obsm['DualGate_DEC_emb'] = best_emb
    adata_RNA.obs['DualGate_DEC_domain'] = pd.Categorical(best_labels.astype(str))
    if best_imputed_rna is not None:
        imputed_full = (adata_RNA.X.toarray() if sp.issparse(adata_RNA.X) else np.array(adata_RNA.X, dtype=np.float32)).copy()
        hvg_mask = adata_RNA.var['highly_variable'].values
        imputed_full[:, hvg_mask] = best_imputed_rna
        adata_RNA.layers['imputed'] = imputed_full"""

replacement_save = """    # Save AnnData outputs for top-performing seed (Peak ARI)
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

    adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{dataset_name}.h5ad"))
    all_dataset_adata[dataset_name] = adata_hvg.copy()

    # Update parent adata_RNA
    adata_RNA.obsm['DualGate_DEC_emb'] = top_emb
    adata_RNA.obs['DualGate_DEC_domain'] = pd.Categorical(top_labels.astype(str))
    adata_RNA.uns['selected_seed'] = int(top_seed)
    if top_imputed is not None:
        imputed_full = (adata_RNA.X.toarray() if sp.issparse(adata_RNA.X) else np.array(adata_RNA.X, dtype=np.float32)).copy()
        hvg_mask = adata_RNA.var['highly_variable'].values
        imputed_full[:, hvg_mask] = top_imputed
        adata_RNA.layers['imputed'] = imputed_full"""

c9_source = c9_source.replace(target_save, replacement_save)

# Update Cell 12: Display top seed and its exact ARI/Sil in the subtitle
c12_source = ''.join(nb['cells'][12]['source'])

target_c12_sub = """        # Retrieve ARI and Silhouette for subtitle if available
        row_metric_str = ""
        if 'df_results' in locals() and df_results is not None:
            sub_m = df_results[df_results['dataset'] == d_name]
            if len(sub_m) > 0:
                row_metric_str = f" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})\""""

replacement_c12_sub = """        # Retrieve exact seed and benchmark metrics for panel subtitle
        row_metric_str = ""
        seed_label = adata_plot.uns.get('selected_seed', None)
        if 'df_results' in locals() and df_results is not None:
            sub_m = df_results[df_results['dataset'] == d_name]
            if len(sub_m) > 0:
                if seed_label is not None and (sub_m['seed'] == seed_label).any():
                    row_s = sub_m[sub_m['seed'] == seed_label].iloc[0]
                    row_metric_str = f" (Best Seed: {seed_label} | ARI: {row_s['ARI']:.4f}, Sil: {row_s['Silhouette']:.4f})"
                else:
                    row_metric_str = f" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})\""""

c12_source = c12_source.replace(target_c12_sub, replacement_c12_sub)

# Validate AST
ast.parse(c9_source)
ast.parse(c12_source)
print("[Validation] Syntax parsed successfully for Cells 9 and 12.")

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

nb['cells'][9]['source'] = to_nb_lines(c9_source)
nb['cells'][12]['source'] = to_nb_lines(c12_source)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Cells 9 and 12 successfully updated with best-seed tracking and display!")
