import json
import ast
import os
import copy

def build_epoch_profiling_notebook(src_path: str, dst_path: str, prefix: str, title_suffix: str):
    print(f"\n{'='*70}\nBuilding {dst_path} from {src_path}...\n{'='*70}")
    with open(src_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # 1. Update Markdown Title (Cell 0)
    cell0 = ''.join(nb['cells'][0]['source'])
    cell0 = cell0.replace(
        '# ASTRA v1 DEC',
        f'# ASTRA v1 DEC Epoch Profiling {title_suffix}'
    )
    if 'Epoch Profiling' not in cell0:
        cell0 = f"# ASTRA v1 DEC Epoch Profiling {title_suffix}\n### Per-Epoch Silhouette & ARI Trajectory Profiling Suite\n\n" + cell0
    nb['cells'][0]['source'] = [l + '\n' for l in cell0.splitlines()]

    # 2. Update Cell 6: train_model_dec signature & per-epoch logging
    cell6 = ''.join(nb['cells'][6]['source'])

    # Add y_true to function signature
    old_sig = "p_update_interval: int = 5\n):"
    new_sig = "p_update_interval: int = 5,\n    y_true: Optional[np.ndarray] = None\n):"
    assert old_sig in cell6, f"Function signature not found in {src_path} Cell 6"
    cell6 = cell6.replace(old_sig, new_sig, 1)

    # Initialize history with epoch, stage, ari, nmi
    old_hist = """    history = {
        'total_loss': [],
        'recon_loss': [],
        'spatial_loss': [],
        'kl_loss': [],
        'silhouette': []
    }"""
    new_hist = """    history = {
        'epoch': [],
        'stage': [],
        'total_loss': [],
        'recon_loss': [],
        'spatial_loss': [],
        'kl_loss': [],
        'silhouette': [],
        'ari': [],
        'nmi': []
    }"""
    assert old_hist in cell6, f"Old history not found in {src_path} Cell 6"
    cell6 = cell6.replace(old_hist, new_hist, 1)

    # In Stage 1: log epoch, stage, ari, nmi
    old_stage1_hist = """        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(0.0)
        history['silhouette'].append(sil)"""
    new_stage1_hist = """        epoch_ari = float(adjusted_rand_score(y_true, epoch_labels.astype(str))) if y_true is not None else -1.0
        epoch_nmi = float(normalized_mutual_info_score(y_true, epoch_labels.astype(str))) if y_true is not None else -1.0

        history['epoch'].append(epoch + 1)
        history['stage'].append('Pre-train')
        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(0.0)
        history['silhouette'].append(sil)
        history['ari'].append(epoch_ari)
        history['nmi'].append(epoch_nmi)"""
    assert old_stage1_hist in cell6, f"Old Stage 1 history not found in {src_path} Cell 6"
    cell6 = cell6.replace(old_stage1_hist, new_stage1_hist, 1)

    # In Stage 1 print: include ARI
    old_p_print = """print(f"Pretrain Ep {epoch+1:3d}/{pretrain_epochs} | Loss: {loss.item():.4f} | Recon: {l_rec.item():.4f} | Sil: {sil:.4f} (Best: {best_sil:.4f} @ Ep {best_epoch})")"""
    new_p_print = """print(f"Pretrain Ep {epoch+1:3d}/{pretrain_epochs} | Loss: {loss.item():.4f} | Recon: {l_rec.item():.4f} | Sil: {sil:.4f} (Best: {best_sil:.4f} @ Ep {best_epoch}) | ARI: {epoch_ari:.4f}")"""
    if old_p_print in cell6:
        cell6 = cell6.replace(old_p_print, new_p_print, 1)

    # In Stage 2: log epoch, stage, ari, nmi
    old_stage2_hist = """        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(kl_val)
        history['silhouette'].append(sil)"""
    new_stage2_hist = """        epoch_ari = float(adjusted_rand_score(y_true, epoch_labels.astype(str))) if y_true is not None else -1.0
        epoch_nmi = float(normalized_mutual_info_score(y_true, epoch_labels.astype(str))) if y_true is not None else -1.0

        history['epoch'].append(curr_epoch)
        history['stage'].append('DEC-Potts')
        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(kl_val)
        history['silhouette'].append(sil)
        history['ari'].append(epoch_ari)
        history['nmi'].append(epoch_nmi)"""
    assert old_stage2_hist in cell6, f"Old Stage 2 history not found in {src_path} Cell 6"
    cell6 = cell6.replace(old_stage2_hist, new_stage2_hist, 1)

    # In Stage 2 print: include ARI
    old_d_print = """print(f"DEC Ep {epoch+1:3d}/{finetune_epochs} (Total {curr_epoch:3d}) | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil: {sil:.4f} (Peak: {best_sil:.4f} [{best_stage}] @ Ep {best_epoch})")"""
    new_d_print = """print(f"DEC Ep {epoch+1:3d}/{finetune_epochs} (Total {curr_epoch:3d}) | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil: {sil:.4f} (Peak: {best_sil:.4f} [{best_stage}] @ Ep {best_epoch}) | ARI: {epoch_ari:.4f}")"""
    if old_d_print in cell6:
        cell6 = cell6.replace(old_d_print, new_d_print, 1)

    ast.parse(cell6)
    nb['cells'][6]['source'] = [l + '\n' for l in cell6.splitlines()]
    print("Cell 6 updated and verified.")

    # 3. Update Cell 8: Pass y_true & collect/export per-epoch trajectory table
    cell8 = ''.join(nb['cells'][8]['source'])

    # Ensure all_epoch_trajectories is initialized
    if 'all_epoch_trajectories = []' not in cell8:
        cell8 = cell8.replace(
            'all_dataset_adata = {}\n',
            'all_dataset_adata = {}\nall_epoch_trajectories = []\n'
        )

    # Pass y_true to train_model_dec
    old_call = """            seed=seed,
            p_update_interval=5
        )"""
    new_call = """            seed=seed,
            p_update_interval=5,
            y_true=adata_RNA.obs['ground_truth'].values
        )"""
    assert old_call in cell8, f"train_model_dec call not found in {src_path} Cell 8"
    cell8 = cell8.replace(old_call, new_call, 1)

    # Record trajectory rows after training
    record_block = """        # Record per-epoch trajectory profile
        for i_ep in range(len(hist['epoch'])):
            all_epoch_trajectories.append({
                'dataset': dataset_name,
                'seed': seed,
                'epoch': hist['epoch'][i_ep],
                'stage': hist['stage'][i_ep],
                'total_loss': hist['total_loss'][i_ep],
                'recon_loss': hist['recon_loss'][i_ep],
                'spatial_loss': hist['spatial_loss'][i_ep],
                'kl_loss': hist['kl_loss'][i_ep],
                'silhouette': hist['silhouette'][i_ep],
                'ari': hist['ari'][i_ep],
                'nmi': hist['nmi'][i_ep]
            })
"""
    if 'Record per-epoch trajectory profile' not in cell8:
        target_after_train = "all_histories[dataset_name][seed] = hist\n"
        assert target_after_train in cell8, f"Target after train not found in {src_path} Cell 8"
        cell8 = cell8.replace(target_after_train, target_after_train + record_block, 1)

    # Export trajectory database at end of Cell 8
    traj_export_code = f"""
# Export Complete Per-Epoch Trajectory Profile Database
df_trajectories = pd.DataFrame(all_epoch_trajectories)
traj_csv_path = os.path.join(OUTPUT_DIR, "{prefix}_epoch_trajectories.csv")
df_trajectories.to_csv(traj_csv_path, index=False)
print(f"\\n[Trajectory Profiling] Exported complete {{len(df_trajectories)}} rows to: {{traj_csv_path}}")
"""
    if 'Export Complete Per-Epoch Trajectory Profile Database' not in cell8:
        cell8 += traj_export_code

    ast.parse(cell8)
    nb['cells'][8]['source'] = [l + '\n' for l in cell8.splitlines()]
    print("Cell 8 updated and verified.")

    # 4. Add Cell 12: Dual-Axis Epoch Trajectory & Optimal Epoch Analysis Suite
    cell12_code = f"""# Cell 12: Dual-Axis Epoch Trajectory & Optimal Convergence Diagnostics
# Evaluates where Silhouette vs. ARI peak across Pre-training (Stage 1) and DEC (Stage 2)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load trajectory database from memory or disk
traj_file = os.path.join(OUTPUT_DIR, "{prefix}_epoch_trajectories.csv")
if 'df_trajectories' not in locals() or df_trajectories is None or len(df_trajectories) == 0:
    if os.path.exists(traj_file):
        df_trajectories = pd.read_csv(traj_file)
        print(f"[Loaded] Retrieved {{len(df_trajectories)}} epoch rows from: {{traj_file}}")
    else:
        print("[Notice] No trajectory data found. Please run Cell 8 first.")
        df_trajectories = None

if df_trajectories is not None and len(df_trajectories) > 0:
    datasets = df_trajectories['dataset'].unique()
    n_d = len(datasets)

    fig, axes = plt.subplots(n_d, 2, figsize=(18, 5.2 * n_d), squeeze=False)
    plt.subplots_adjust(hspace=0.35, wspace=0.28)

    print("\\n" + "="*90)
    print(" EPOCH CONVERGENCE & DIVERGENCE DIAGNOSTICS: PEAK SILHOUETTE vs PEAK ARI")
    print("="*90)

    recommendations = []

    for i_d, d_name in enumerate(datasets):
        sub_d = df_trajectories[df_trajectories['dataset'] == d_name]

        # -----------------------------------------------------------------
        # Panel 1: Stage 1 Pre-training Trajectory (Epochs 1 to 250)
        # -----------------------------------------------------------------
        ax1_ari = axes[i_d, 0]
        ax1_sil = ax1_ari.twinx()

        p_df = sub_d[sub_d['stage'] == 'Pre-train']
        p_agg = p_df.groupby('epoch').agg({{
            'ari': ['mean', 'std'],
            'silhouette': ['mean', 'std']
        }}).reset_index()
        p_epochs = p_agg['epoch'].values

        # ARI (Left Y-Axis - Blue)
        p_ari_mean = p_agg['ari']['mean'].values
        p_ari_std = p_agg['ari']['std'].values
        line1 = ax1_ari.plot(p_epochs, p_ari_mean, color='#1f77b4', linewidth=2.4, label='Mean ARI (Ground Truth)')
        ax1_ari.fill_between(p_epochs, p_ari_mean - p_ari_std, p_ari_mean + p_ari_std, color='#1f77b4', alpha=0.15)

        # Silhouette (Right Y-Axis - Dark Orange)
        p_sil_mean = p_agg['silhouette']['mean'].values
        p_sil_std = p_agg['silhouette']['std'].values
        line2 = ax1_sil.plot(p_epochs, p_sil_mean, color='#ff7f0e', linewidth=2.2, linestyle='--', label='Mean Silhouette')
        ax1_sil.fill_between(p_epochs, p_sil_mean - p_sil_std, p_sil_mean + p_sil_std, color='#ff7f0e', alpha=0.12)

        # Identify Peak Pretrain Epochs
        p_best_sil_idx = int(np.argmax(p_sil_mean))
        p_best_sil_ep = int(p_epochs[p_best_sil_idx])
        p_best_sil_val = float(p_sil_mean[p_best_sil_idx])

        p_best_ari_idx = int(np.argmax(p_ari_mean))
        p_best_ari_ep = int(p_epochs[p_best_ari_idx])
        p_best_ari_val = float(p_ari_mean[p_best_ari_idx])

        ax1_sil.axvline(p_best_sil_ep, color='#ff7f0e', linestyle=':', linewidth=1.8, label=f'Peak Sil (Ep {{p_best_sil_ep}})')
        ax1_ari.axvline(p_best_ari_ep, color='#1f77b4', linestyle='-.', linewidth=1.8, label=f'Peak ARI (Ep {{p_best_ari_ep}})')

        ax1_ari.set_title(f"{{d_name}}\\n[Stage 1: Pre-training] Peak Sil: {{p_best_sil_val:.4f}} @ Ep {{p_best_sil_ep}} | Peak ARI: {{p_best_ari_val:.4f}} @ Ep {{p_best_ari_ep}}", fontsize=11, fontweight='bold')
        ax1_ari.set_xlabel("Pre-training Epoch (1 - 250)", fontsize=10)
        ax1_ari.set_ylabel("Adjusted Rand Index (ARI)", color='#1f77b4', fontsize=10, fontweight='bold')
        ax1_sil.set_ylabel("Silhouette Score", color='#ff7f0e', fontsize=10, fontweight='bold')
        ax1_ari.grid(True, linestyle=':', alpha=0.4)

        # Combined Legend
        lines_p = line1 + line2
        labels_p = [l.get_label() for l in lines_p]
        ax1_ari.legend(lines_p, labels_p, loc='upper left', fontsize=8.5)

        # -----------------------------------------------------------------
        # Panel 2: Stage 2 DEC Fine-Tuning Trajectory (Epochs 251 to 400)
        # -----------------------------------------------------------------
        ax2_ari = axes[i_d, 1]
        ax2_sil = ax2_ari.twinx()

        d_df = sub_d[sub_d['stage'] == 'DEC-Potts']
        d_agg = d_df.groupby('epoch').agg({{
            'ari': ['mean', 'std'],
            'silhouette': ['mean', 'std']
        }}).reset_index()
        d_epochs = d_agg['epoch'].values

        # ARI (Left Y-Axis - Green)
        d_ari_mean = d_agg['ari']['mean'].values
        d_ari_std = d_agg['ari']['std'].values
        line3 = ax2_ari.plot(d_epochs, d_ari_mean, color='#2ca02c', linewidth=2.4, label='Mean ARI (Ground Truth)')
        ax2_ari.fill_between(d_epochs, d_ari_mean - d_ari_std, d_ari_mean + d_ari_std, color='#2ca02c', alpha=0.15)

        # Silhouette (Right Y-Axis - Purple)
        d_sil_mean = d_agg['silhouette']['mean'].values
        d_sil_std = d_agg['silhouette']['std'].values
        line4 = ax2_sil.plot(d_epochs, d_sil_mean, color='#9467bd', linewidth=2.2, linestyle='--', label='Mean Silhouette')
        ax2_sil.fill_between(d_epochs, d_sil_mean - d_sil_std, d_sil_mean + d_sil_std, color='#9467bd', alpha=0.12)

        # Identify Peak DEC Epochs
        d_best_ari_idx = int(np.argmax(d_ari_mean))
        d_best_ari_ep = int(d_epochs[d_best_ari_idx])
        d_best_ari_val = float(d_ari_mean[d_best_ari_idx])

        d_final_ari_val = float(d_ari_mean[-1])
        d_final_sil_val = float(d_sil_mean[-1])
        d_best_sil_val = float(np.max(d_sil_mean))

        ax2_ari.axvline(d_best_ari_ep, color='#2ca02c', linestyle='-.', linewidth=2.0, label=f'Peak ARI (Ep {{d_best_ari_ep}})')

        # Annotate Divergence if ARI peaked before final epoch
        dec_offset = d_best_ari_ep - 250
        delta_ari = (d_best_ari_val - d_final_ari_val)

        divergence_text = f"DEC Over-Clustering Penalty: -{{delta_ari:.4f}}" if delta_ari > 0.005 else "Stable DEC"
        ax2_ari.set_title(f"{{d_name}}\\n[Stage 2: DEC Potts] Peak ARI: {{d_best_ari_val:.4f}} @ Total Ep {{d_best_ari_ep}} (DEC +{{dec_offset}} ep) | Ep 400 ARI: {{d_final_ari_val:.4f}}", fontsize=11, fontweight='bold')
        ax2_ari.set_xlabel("Total Training Epoch (251 - 400)", fontsize=10)
        ax2_ari.set_ylabel("Adjusted Rand Index (ARI)", color='#2ca02c', fontsize=10, fontweight='bold')
        ax2_sil.set_ylabel("Silhouette Score", color='#9467bd', fontsize=10, fontweight='bold')
        ax2_ari.grid(True, linestyle=':', alpha=0.4)

        lines_d = line3 + line4
        labels_d = [l.get_label() for l in lines_d]
        ax2_ari.legend(lines_d, labels_d, loc='upper left', fontsize=8.5)

        recommendations.append({{
            'Dataset': d_name,
            'Stage1_Peak_Sil_Epoch': p_best_sil_ep,
            'Stage1_Peak_Sil_Val': p_best_sil_val,
            'Stage1_Peak_ARI_Epoch': p_best_ari_ep,
            'Stage1_Peak_ARI_Val': p_best_ari_val,
            'Stage2_Peak_ARI_Epoch': d_best_ari_ep,
            'Stage2_DEC_Offset_Epoch': dec_offset,
            'Stage2_Peak_ARI_Val': d_best_ari_val,
            'Stage2_Epoch400_ARI_Val': d_final_ari_val,
            'ARI_Gain_from_Optimal_Stopping': delta_ari
        }})

    plt.show()

    # -----------------------------------------------------------------
    # Summary Recommendation Table across All 6 Datasets
    # -----------------------------------------------------------------
    rec_df = pd.DataFrame(recommendations)
    print("\\n" + "="*95)
    print(" EMPIRICAL OPTIMAL EPOCH RECOMMENDATION SUMMARY")
    print("="*95)
    print(rec_df.to_string(index=False))

    mean_opt_pretrain = int(round(rec_df['Stage1_Peak_Sil_Epoch'].mean()))
    mean_opt_dec_offset = int(round(rec_df['Stage2_DEC_Offset_Epoch'].mean()))
    total_opt_epochs = mean_opt_pretrain + mean_opt_dec_offset
    current_epochs = 400
    speedup = current_epochs / total_opt_epochs
    avg_gain = rec_df['ARI_Gain_from_Optimal_Stopping'].mean()

    print("\\n" + "-"*75)
    print(f"🎯 OPTIMAL CONFIGURATION RECOMMENDATION:")
    print(f"   • Recommended PRETRAIN_EPOCHS: {{mean_opt_pretrain}} (currently 250)")
    print(f"   • Recommended FINETUNE_EPOCHS: {{mean_opt_dec_offset}} (currently 150)")
    print(f"   • Total Optimized Epochs:      {{total_opt_epochs}} (vs. current 400 epochs)")
    print(f"   • Training Speedup Factor:     {{speedup:.2f}}x FASTER (saves {{100 * (1 - 1/speedup):.1f}}% compute time!)")
    print(f"   • Average Expected ARI Gain:   +{{avg_gain:.4f}} (avoids late-stage over-clustering)")
    print("-"*75)
"""

    # Check if Cell 12 already exists, or append it
    cell12_ast = ast.parse(cell12_code)
    new_cell_12 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + '\n' for l in cell12_code.splitlines()]
    }

    if len(nb['cells']) >= 13:
        nb['cells'][12] = new_cell_12
    else:
        nb['cells'].append(new_cell_12)
    print("Cell 12 added and verified.")

    # Validate entire notebook
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            src = ''.join(c['source'])
            clean_lines = [l for l in src.splitlines() if not l.strip().startswith('!') and not l.strip().startswith('%')]
            ast.parse('\n'.join(clean_lines))

    # Save destination file
    with open(dst_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

    print(f"SUCCESS: {dst_path} created with {len(nb['cells'])} validated cells.")


if __name__ == '__main__':
    # 1. Base pipeline with Epoch Profiling
    build_epoch_profiling_notebook(
        src_path='ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb',
        dst_path='ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_EpochProfiling.ipynb',
        prefix='ASTRA_v1_DEC_Gated',
        title_suffix='(Base Pipeline)'
    )

    # 2. Robust pipeline with Epoch Profiling
    build_epoch_profiling_notebook(
        src_path='ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Robust.ipynb',
        dst_path='ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Robust_EpochProfiling.ipynb',
        prefix='ASTRA_v1_DEC_Gated_Robust',
        title_suffix='(Robust 5-Guards)'
    )
