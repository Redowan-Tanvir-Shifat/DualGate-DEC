import json
import difflib

nb_old = json.load(open('ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb', encoding='utf-8'))
nb_new = json.load(open('Final_Model/DualGate_DEC.ipynb', encoding='utf-8'))

s_old = ''.join(nb_old['cells'][8]['source']).splitlines()
s_new = ''.join(nb_new['cells'][9]['source']).splitlines()

print(f"Old execution cell lines: {len(s_old)}")
print(f"New execution cell lines: {len(s_new)}")

diff = difflib.unified_diff(s_old, s_new, fromfile='Old_Exec_Cell_8', tofile='New_Exec_Cell_9')
diff_lines = list(diff)
print(f"Total diff lines: {len(diff_lines)}")
# Write diff to file for inspection
with open('scratch/diff_execution_loop.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(diff_lines))
print("Diff written to scratch/diff_execution_loop.txt")
