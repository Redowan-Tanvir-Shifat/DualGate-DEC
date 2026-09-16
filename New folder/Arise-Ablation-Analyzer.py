#!/usr/bin/env python3
"""
ARISE Ablation Analyzer & Module Importance Ranking
Aggregates all ablation CSV outputs from results_ablation/ directory,
computes Delta ARI / NMI / Silhouette degradation relative to full ARISE,
and outputs a ranked module contribution summary table.

Supports all 17 Ablation Variants:
  - Loss Ablations: no_recon_loss, no_spatial_loss, no_reg_loss, no_joint_decoder
  - Modality Ablations: rna_only, other_modality_only
  - Encoder Backbones: mlp_only, gat_conv, graphsage_conv
  - Graph Topologies: sim_graph_only, dist_graph_only, no_common_graph
  - Fusion Architecture: no_learned_fusion
  - Graph Density & Dynamics: k_sparse, k_dense, fixed_last_epoch
"""

import os
import glob
import argparse
import pandas as pd
import numpy as np

def parse_logs(log_file):
    import re
    if not os.path.exists(log_file):
        return None
    with open(log_file, 'r') as f:
        text = f.read()

    pattern = r'=+\s+RUNNING ABLATION VARIANT:\s+([A-Z0-9_]+)\s+=+'
    splits = list(re.finditer(pattern, text))

    records = []
    for i, match in enumerate(splits):
        var_name = match.group(1).lower().strip()
        start_pos = match.end()
        end_pos = splits[i+1].start() if i+1 < len(splits) else len(text)
        content = text[start_pos:end_pos]

        ds_splits = list(re.finditer(r'---> Dataset \[\d+/6\]:\s+([^\n]+)', content))
        for j, ds_match in enumerate(ds_splits):
            ds_name = ds_match.group(1).strip()
            ds_start = ds_match.end()
            ds_end = ds_splits[j+1].start() if j+1 < len(ds_splits) else len(content)
            ds_content = content[ds_start:ds_end]

            runs = re.findall(
                r'\[Seed\s+(\d+)\]\s+ARI:\s+([0-9\.]+)\s+\|\s+NMI:\s+([0-9\.]+)\s+\|\s+Sil:\s+([0-9\.]+)\s+\|\s+Best Epoch:\s+(\d+)',
                ds_content
            )
            for seed_str, ari_str, nmi_str, sil_str, epoch_str in runs:
                records.append({
                    'variant': var_name,
                    'dataset': ds_name,
                    'seed': int(seed_str),
                    'ARI': float(ari_str),
                    'NMI': float(nmi_str),
                    'Silhouette': float(sil_str),
                    'best_epoch': int(epoch_str)
                })

    if records:
        return pd.DataFrame(records)
    return None

CATEGORY_MAP = {
    'no_recon_loss': 'Loss Objective',
    'no_spatial_loss': 'Loss Objective',
    'no_reg_loss': 'Loss Objective',
    'no_joint_decoder': 'Loss Objective',
    'rna_only': 'Modality',
    'other_modality_only': 'Modality',
    'mlp_only': 'Encoder Backbone',
    'gat_conv': 'Encoder Backbone',
    'graphsage_conv': 'Encoder Backbone',
    'sim_graph_only': 'Graph Topology',
    'dist_graph_only': 'Graph Topology',
    'no_common_graph': 'Graph Topology',
    'no_learned_fusion': 'Fusion Mechanism',
    'k_sparse': 'Graph Density',
    'k_dense': 'Graph Density',
    'fixed_last_epoch': 'Training Dynamics',
    'full': 'Baseline'
}

def analyze_ablation_results(results_dir='results'):
    df_all = None

    # Option 1: Look for individual metrics_*.csv files
    csv_files = glob.glob(os.path.join(results_dir, "metrics_*.csv"))
    if csv_files:
        dfs = [pd.read_csv(f) for f in csv_files]
        df_all = pd.concat(dfs, ignore_index=True)

    # Option 2: Look for combined all_extracted_ablation_metrics.csv or metrics.csv
    if df_all is None or df_all.empty:
        for fname in ["all_extracted_ablation_metrics.csv", "metrics.csv", "ablation_metrics.csv"]:
            comb_path = os.path.join(results_dir, fname)
            if os.path.exists(comb_path):
                df_all = pd.read_csv(comb_path)
                print(f"Loaded metrics from combined CSV: {comb_path}")
                break

    # Option 3: Parse from logs.txt
    if df_all is None or df_all.empty:
        log_path = os.path.join(results_dir, "logs.txt")
        if os.path.exists(log_path):
            df_all = parse_logs(log_path)
            if df_all is not None:
                print(f"Parsed {len(df_all)} runs directly from: {log_path}")

    if df_all is None or df_all.empty or 'variant' not in df_all.columns:
        print(f"No valid metrics files or logs found in '{results_dir}'. Please run Arise-Ablation-Runner.py first.")
        return

    # Deduplicate runs if any
    df_all = df_all.drop_duplicates(subset=['variant', 'dataset', 'seed'], keep='last')

    print("\n" + "="*95)
    print(" ARISE LEAVE-ONE-OUT (LOO) ABLATION STUDY: COMPREHENSIVE SUMMARY ".center(95, "="))
    print("="*95)

    summary = df_all.groupby('variant').agg(
        Count=('ARI', 'count'),
        Mean_ARI=('ARI', 'mean'),
        Std_ARI=('ARI', 'std'),
        Mean_NMI=('NMI', 'mean'),
        Std_NMI=('NMI', 'std'),
        Mean_Silhouette=('Silhouette', 'mean'),
        Std_Silhouette=('Silhouette', 'std')
    ).reset_index()

    summary['Category'] = summary['variant'].map(lambda v: CATEGORY_MAP.get(v, 'Other'))

    if 'full' in summary['variant'].values:
        full_row = summary[summary['variant'] == 'full'].iloc[0]
        base_ari = full_row['Mean_ARI']
        base_nmi = full_row['Mean_NMI']
        base_sil = full_row['Mean_Silhouette']

        summary['Delta_ARI'] = summary['Mean_ARI'] - base_ari
        summary['Delta_NMI'] = summary['Mean_NMI'] - base_nmi
        summary['Delta_Sil'] = summary['Mean_Silhouette'] - base_sil

        # Sort by largest performance drop (most negative Delta_ARI first)
        summary = summary.sort_values('Delta_ARI', ascending=True).reset_index(drop=True)
        summary['Rank'] = range(1, len(summary) + 1)
        cols = ['Rank', 'Category', 'variant', 'Count', 'Mean_ARI', 'Delta_ARI', 'Mean_NMI', 'Delta_NMI', 'Mean_Silhouette', 'Delta_Sil', 'Std_ARI', 'Std_NMI', 'Std_Silhouette']
        summary = summary[[c for c in cols if c in summary.columns]]

    print(summary.to_string(index=False))
    print("="*95)

    out_summary_path = os.path.join(results_dir, "ablation_summary_ranked.csv")
    summary.to_csv(out_summary_path, index=False)
    print(f"\nSaved ranked module importance summary to: {out_summary_path}")

    # Generate Markdown Summary
    md_lines = [
        "# ARISE Module Importance Ranking (Comprehensive Ablation Analysis)",
        "",
        "The table below shows the performance drop when removing each module from ARISE across all 6 benchmark datasets.",
        "A **more negative $\\Delta\\text{ARI}$** indicates a **more critical module**.",
        "",
        "| Rank | Category | Variant / Component Ablated | Runs | Mean ARI | $\\Delta\\text{ARI}$ (Drop) | Mean NMI | $\\Delta\\text{NMI}$ | Mean Silhouette |",
        "|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|"
    ]

    for row in summary.itertuples():
        delta_str = f"**{row.Delta_ARI:+.4f}**" if hasattr(row, 'Delta_ARI') else "-"
        delta_nmi = f"{row.Delta_NMI:+.4f}" if hasattr(row, 'Delta_NMI') else "-"
        rank_val = getattr(row, 'Rank', '-')
        cat_val = getattr(row, 'Category', '-')
        md_lines.append(
            f"| {rank_val} | {cat_val} | `{row.variant}` | {row.Count} | {row.Mean_ARI:.4f} ± {row.Std_ARI:.4f} | {delta_str} | {row.Mean_NMI:.4f} | {delta_nmi} | {row.Mean_Silhouette:.4f} |"
        )

    md_path = os.path.join(results_dir, "ablation_report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"Saved Markdown report to: {md_path}")

    # Generate Plot if matplotlib is available
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        df_plot = summary[summary['variant'] != 'full'].copy()
        if not df_plot.empty and 'Delta_ARI' in df_plot.columns:
            plt.figure(figsize=(11, 7))
            colors = ['#d9534f' if d < 0 else '#5cb85c' for d in df_plot['Delta_ARI']]
            bars = plt.barh(df_plot['variant'], df_plot['Delta_ARI'], color=colors, edgecolor='black', height=0.6)
            plt.axvline(0, color='black', linestyle='--', linewidth=1)
            plt.xlabel(r'$\Delta$ ARI relative to Full ARISE (Mean Drop)', fontsize=12, fontweight='bold')
            plt.title('ARISE Module Importance Ranking (Leave-One-Out Ablation)', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.grid(axis='x', linestyle=':', alpha=0.6)

            for bar in bars:
                w = bar.get_width()
                offset = -0.005 if w < 0 else 0.002
                ha = 'right' if w < 0 else 'left'
                plt.text(w + offset, bar.get_y() + bar.get_height()/2, f"{w:+.4f}",
                         va='center', ha=ha, fontsize=10, fontweight='bold')

            plt.tight_layout()
            plot_path = os.path.join(results_dir, "arise_module_importance_ranking.png")
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"Saved module importance ranking figure to: {plot_path}")
    except Exception as e:
        print(f"Plot generation skipped: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Analyze ARISE Ablation Results")
    parser.add_argument('--results_dir', type=str, default='results', help="Directory with ablation CSVs or logs.txt")
    args = parser.parse_args()
    analyze_ablation_results(args.results_dir)
