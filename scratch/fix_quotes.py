with open('ASTRA/ASTRA_v1_DEC_AutoStop_Viz.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    new_lines.append(line.replace(r'\"\"\"', '"""'))

with open('ASTRA/ASTRA_v1_DEC_AutoStop_Viz.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

import py_compile
py_compile.compile('ASTRA/ASTRA_v1_DEC_AutoStop_Viz.py', doraise=True)
print("Successfully fixed and compiled ASTRA/ASTRA_v1_DEC_AutoStop_Viz.py!")
