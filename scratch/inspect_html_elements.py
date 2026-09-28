import json
import re

with open(r'c:\Tanvir Shifat\Research\Research_Study\Results\ASTRA\index.html', 'r', encoding='utf-8', errors='ignore') as f:
    html = f.read()

# Check titles and pills
print("Title matches:")
for m in re.finditer(r'<title>(.*?)</title>', html):
    print(" ", m.group(0))

print("\nHeader matches:")
for m in re.finditer(r'<h1>(.*?)</h1>', html):
    print(" ", m.group(0))

print("\nPills:")
for m in re.finditer(r'<span class="stat-pill">(.*?)</span>', html):
    print(" ", m.group(0))

print("\nSubtitle:")
for m in re.finditer(r'<div class="header-subtitle">(.*?)</div>', html, re.DOTALL):
    print(" ", m.group(0)[:200])

# Check how version filters or cards are rendered
for m in re.finditer(r'id=["\'](.*?)["\']', html[:2000]):
    print(" ID:", m.group(1))
