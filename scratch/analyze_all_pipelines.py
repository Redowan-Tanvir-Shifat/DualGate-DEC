import pandas as pd
import numpy as np

# Load baseline (has individual seeds)
df_base = pd.read_csv('ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_benchmark_results.csv')
base_agg = df_base.groupby(['dataset', 'tool'])[['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']].agg(['mean', 'std'])

pipelines = {
    'Base (Gated)': 'ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_benchmark_results.csv',
    'Pipeline A (Surgical)': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineA_Surgical_Benchmark.csv',
    'Pipeline B (MultiOmics)': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineB_MultiOmics_Benchmark.csv',
    'Pipeline C (GrandSlam)': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineC_GrandSlam_Benchmark.csv',
    'Pipeline D (BioProfile)': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineD_BioProfile_Benchmark.csv'
}

datasets = ['10x_human_lymph_node_A1', '10x_human_lymph_node_D1', 'Mouse_Brain_E11_S1', 'Mouse_Brain_E13_S1', 'Mouse_Brain_E15_S1', 'Mouse_Brain_E18_S1']

def parse_mean_std(val_str):
    if isinstance(val_str, (float, int)):
        return float(val_str)
    parts = val_str.split('±')
    return float(parts[0].strip())

data_records = []

# Process baseline
for d in datasets:
    for tool in ['kmeans']:
        if (d, tool) in base_agg.index:
            ari_m = base_agg.loc[(d, tool), ('ARI', 'mean')]
            ari_s = base_agg.loc[(d, tool), ('ARI', 'std')]
            nmi_m = base_agg.loc[(d, tool), ('NMI', 'mean')]
            sil_m = base_agg.loc[(d, tool), ('Silhouette', 'mean')]
            chi_m = base_agg.loc[(d, tool), ('CHI', 'mean')]
            dbi_m = base_agg.loc[(d, tool), ('DBI', 'mean')]
            data_records.append({
                'Pipeline': 'Base (Gated)',
                'Dataset': d,
                'Tool': tool,
                'ARI_mean': ari_m,
                'ARI_std': ari_s,
                'NMI_mean': nmi_m,
                'Silhouette_mean': sil_m,
                'CHI_mean': chi_m,
                'DBI_mean': dbi_m
            })

for p_name in ['Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']:
    path = pipelines[p_name]
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        d = row['Dataset']
        tool = row['Tool']
        ari_parts = [float(x.strip()) for x in row['ARI'].split('±')]
        nmi_m = parse_mean_std(row['NMI'])
        sil_m = parse_mean_std(row['Silhouette'])
        chi_m = parse_mean_std(row['CHI'])
        dbi_m = parse_mean_std(row['DBI'])
        data_records.append({
            'Pipeline': p_name,
            'Dataset': d,
            'Tool': tool,
            'ARI_mean': ari_parts[0],
            'ARI_std': ari_parts[1],
            'NMI_mean': nmi_m,
            'Silhouette_mean': sil_m,
            'CHI_mean': chi_m,
            'DBI_mean': dbi_m
        })

df_all = pd.DataFrame(data_records)

print("="*100)
print("ARI COMPARISON TABLE (KMeans)")
print("="*100)
piv_ari_kmeans = df_all[df_all['Tool'] == 'kmeans'].pivot(index='Dataset', columns='Pipeline', values='ARI_mean')
print(piv_ari_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())

print("\n" + "="*100)
print("OVERALL AVERAGE ARI (KMeans)")
print("="*100)
print(piv_ari_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].mean().to_string())

print("\n" + "="*100)
print("ARI COMPARISON TABLE (Mclust for Pipelines A, B, C, D)")
print("="*100)
piv_ari_mclust = df_all[df_all['Tool'] == 'mclust'].pivot(index='Dataset', columns='Pipeline', values='ARI_mean')
print(piv_ari_mclust[['Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())

print("\n" + "="*100)
print("OVERALL AVERAGE ARI (Mclust)")
print("="*100)
print(piv_ari_mclust[['Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].mean().to_string())

print("\n" + "="*100)
print("NMI COMPARISON TABLE (KMeans)")
print("="*100)
piv_nmi_kmeans = df_all[df_all['Tool'] == 'kmeans'].pivot(index='Dataset', columns='Pipeline', values='NMI_mean')
print(piv_nmi_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())

print("\n" + "="*100)
print("SILHOUETTE COMPARISON TABLE (KMeans)")
print("="*100)
piv_sil_kmeans = df_all[df_all['Tool'] == 'kmeans'].pivot(index='Dataset', columns='Pipeline', values='Silhouette_mean')
print(piv_sil_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())

print("\n" + "="*100)
print("CHI (Calinski-Harabasz) COMPARISON TABLE (KMeans)")
print("="*100)
piv_chi_kmeans = df_all[df_all['Tool'] == 'kmeans'].pivot(index='Dataset', columns='Pipeline', values='CHI_mean')
print(piv_chi_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())

print("\n" + "="*100)
print("DBI (Davies-Bouldin) COMPARISON TABLE (KMeans - Lower is better)")
print("="*100)
piv_dbi_kmeans = df_all[df_all['Tool'] == 'kmeans'].pivot(index='Dataset', columns='Pipeline', values='DBI_mean')
print(piv_dbi_kmeans[['Base (Gated)', 'Pipeline A (Surgical)', 'Pipeline B (MultiOmics)', 'Pipeline C (GrandSlam)', 'Pipeline D (BioProfile)']].to_string())
