import json
import ast

def update_c9_notebook(nb_path):
    print(f"Updating {nb_path} with execution time tracking...")
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    c9 = nb['cells'][9]
    source = "".join(c9['source'])

    # 1. Add start_time before train_DualGate_DEC and duration calculation
    old_train_call = "best_emb, best_labels, best_imputed_rna, best_gates, best_ep, best_stg, hist = train_DualGate_DEC("
    new_train_call = "start_time = time.time()\n        best_emb, best_labels, best_imputed_rna, best_gates, best_ep, best_stg, hist = train_DualGate_DEC("

    if old_train_call in source and "start_time = time.time()" not in source:
        source = source.replace(old_train_call, new_train_call)

    # 2. Add duration after train_DualGate_DEC call
    old_post_train = "p_update_interval=P_UPDATE_INTERVAL\n        )"
    new_post_train = "p_update_interval=P_UPDATE_INTERVAL\n        )\n        duration = time.time() - start_time"

    if old_post_train in source and "duration = time.time() - start_time" not in source:
        source = source.replace(old_post_train, new_post_train)

    # 3. Add Duration_s to all_results.append
    old_append = "'best_stage': best_stg\n        })"
    new_append = "'best_stage': best_stg,\n            'Duration_s': round(duration, 2)\n        })"

    if old_append in source and "'Duration_s'" not in source:
        source = source.replace(old_append, new_append)

    # 4. Add Duration_s to per-dataset benchmark printout
    old_dataset_summary = "print(f\"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}\")\n    print(f\"{'='*80}\\n\")"
    new_dataset_summary = """print(f\"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}\")
    if 'Duration_s' in df_d.columns:
        dur_mean = df_d['Duration_s'].mean()
        dur_std = df_d['Duration_s'].std()
        dur_mins = int(dur_mean // 60)
        dur_secs = int(dur_mean % 60)
        print(f\"  • {'Duration (s)':<14}: {dur_mean:8.2f} ± {dur_std:7.2f} (~{dur_mins}m {dur_secs:02d}s per seed)\")
    print(f\"{'='*80}\\n\")"""

    if old_dataset_summary in source:
        source = source.replace(old_dataset_summary, new_dataset_summary)

    # 5. Add Duration_s to summary_records
    old_summary_rec = """    for m in ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    summary_records.append(rec)"""

    new_summary_rec = """    for m in ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    if 'Duration_s' in group.columns:
        rec['Training Time (s)'] = f"{group['Duration_s'].mean():.2f} ± {group['Duration_s'].std():.2f}"
    summary_records.append(rec)"""

    if old_summary_rec in source:
        source = source.replace(old_summary_rec, new_summary_rec)

    # 6. Add final execution time banner
    old_final_print = "print(summary_df.to_string(index=False))\n"
    new_final_print = """print(summary_df.to_string(index=False))

# =========================================================================
# FINAL EXECUTION TIME REPORT (FOR BENCHMARK & EFFICIENCY COMPARISON)
# =========================================================================
print("\\n" + "=" * 88)
print(" ⏱️ MODEL TRAINING EXECUTION TIME REPORT (FOR BENCHMARK COMPARISON) ".center(88, "="))
print("=" * 88)
total_train_seconds = float(df_results['Duration_s'].sum()) if 'Duration_s' in df_results.columns else 0.0
total_mins, total_secs = divmod(total_train_seconds, 60)
total_hrs, total_mins = divmod(total_mins, 60)

if 'Duration_s' in df_results.columns:
    for d_name, group in df_results.groupby('dataset', sort=False):
        mean_dur = float(group['Duration_s'].mean())
        std_dur = float(group['Duration_s'].std())
        m_mins, m_secs = divmod(mean_dur, 60)
        ds_total = float(group['Duration_s'].sum())
        d_mins, d_secs = divmod(ds_total, 60)
        print(f" • {d_name:<30} : {mean_dur:6.2f}s ± {std_dur:5.2f}s per seed (~{int(m_mins)}m {int(m_secs):02d}s) | Total: {int(d_mins)}m {int(d_secs):02d}s ({len(group)} seeds)")

    print("-" * 88)
    mean_all_dur = float(df_results['Duration_s'].mean())
    std_all_dur = float(df_results['Duration_s'].std())
    m_all_mins, m_all_secs = divmod(mean_all_dur, 60)
    print(f" • OVERALL AVERAGE PER SEED RUN : {mean_all_dur:6.2f}s ± {std_all_dur:5.2f}s (~{int(m_all_mins)}m {int(m_all_secs):02d}s per run)")
    if total_hrs > 0:
        print(f" • TOTAL WALL-CLOCK TRAINING TIME: {int(total_hrs)}h {int(total_mins):02d}m {int(total_secs):02d}s ({total_train_seconds:.2f} seconds total)")
    else:
        print(f" • TOTAL WALL-CLOCK TRAINING TIME: {int(total_mins)}m {int(total_secs):02d}s ({total_train_seconds:.2f} seconds total)")
print("=" * 88 + "\\n")
"""
    if old_final_print in source and "MODEL TRAINING EXECUTION TIME REPORT" not in source:
        source = source.replace(old_final_print, new_final_print)

    # Check import time in Cell 3
    c3 = nb['cells'][3]
    c3_source = "".join(c3['source'])
    if "import time" not in c3_source:
        nb['cells'][3]['source'] = [line + "\n" for line in ("import time\n" + c3_source).split("\n")]

    # Validate AST
    clean_lines = [l for l in source.split("\n") if not l.strip().startswith("!")]
    ast.parse("\n".join(clean_lines))

    nb['cells'][9]['source'] = [line + "\n" for line in source.split("\n")]

    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully updated {nb_path}!")

for p in ['DualGate_DEC/DualGate_DEC.ipynb', 'DualGate_DEC/DualGate_DEC_Test_Version.ipynb']:
    update_c9_notebook(p)
