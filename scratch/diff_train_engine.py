import json
import difflib

nb_old = json.load(open('ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb', encoding='utf-8'))
nb_new = json.load(open('Final_Model/DualGate_DEC.ipynb', encoding='utf-8'))

s_old = ''.join(nb_old['cells'][6]['source']).splitlines()
s_new = ''.join(nb_new['cells'][7]['source']).splitlines()

diff = difflib.unified_diff(s_old, s_new, fromfile='Old_Train_Engine', tofile='New_Train_Engine')
for line in diff:
    if line.startswith('+') or line.startswith('-'):
        print(line)
