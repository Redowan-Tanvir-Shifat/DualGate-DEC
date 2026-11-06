import pypdf, sys
if sys.stdout.encoding.lower() != 'utf-8': sys.stdout.reconfigure(encoding='utf-8')

reader_arise = pypdf.PdfReader('Research_Papers/ARISE.pdf')
arise_text = "\n".join([reader_arise.pages[p].extract_text() for p in range(2, 5)])

print("--- ARISE SECTION 2.3 to 2.5 ---")
idx = arise_text.find("2.3 RNA-anchored multi-modal")
print(arise_text[idx:idx+3500])

