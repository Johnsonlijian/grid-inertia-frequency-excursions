"""Probe the FDR zip structure: list a sample of names, show a few raw lines from one file."""
import zipfile, sys, io

path = sys.argv[1]
z = zipfile.ZipFile(path)
names = z.namelist()
print(f"{path}: {len(names)} entries")
print("--- first 30 names ---")
for n in names[:30]:
    print("  ", n)
print("--- name depth histogram (by '/' count) ---")
from collections import Counter
c = Counter(n.count("/") for n in names)
print(dict(sorted(c.items())))
# find first .txt-ish data file
data = [n for n in names if not n.endswith("/") and (n.lower().endswith(".txt") or "fdr" in n.lower())]
print(f"--- {len(data)} candidate data files; sample names ---")
for n in data[:8]:
    print("  ", n)
if data:
    tgt = data[len(data)//2]
    print(f"--- raw head of: {tgt} ---")
    with z.open(tgt) as fh:
        raw = fh.read(4000)
    txt = raw.decode("latin-1", "replace")
    for ln in txt.splitlines()[:20]:
        print(repr(ln))
