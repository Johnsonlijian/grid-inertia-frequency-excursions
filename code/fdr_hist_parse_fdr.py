"""Parse Ireland FDR 10 Hz recorder data (2015/2016) into:
  (a) 30-min period table: |dev|>thr upcrossing counts + valid-sample count (n_samp)
  (b) 3-min decimated dev series (for shape stats: exKurt, Hill, N-sigma)
  (c) global moment accumulators (5 Hz? no -- 10 Hz marginal sd)
SAMPLING: to stay tractable, parse days {1,8,15,22} of each month (48 target days/year).
FORMAT: whitespace cols: unitid MMDDYY HHMMSS decisec(1-10) freq filt volt angle.
FILTER: drop rows with freq outside [49.0, 51.0] (corrupt / GPS-injected).
TIME: build timestamp from MMDDYY+HHMMSS+decisec. FDR clock assumed UTC (tested downstream
against EirGrid diurnal pattern). Decimate to 3-min by taking first sample of each 3-min bin.
Upcrossings counted at 10 Hz on the FULL (filtered) series (consecutive-sample crossings).
"""
import zipfile, os, sys, re
import numpy as np, pandas as pd

YEAR = sys.argv[1]                    # "2015" or "2016"
ZIP = rf"E:\NatureTriad_data\grid_kramers_ie\fdr\fdr{YEAR}.zip"
OUT = r"E:\NatureTriad_data\grid_kramers_ie"
YY = YEAR[2:]
SAMPLE_DAYS = {1, 8, 15, 22}
THR = [0.05, 0.10, 0.15, 0.20]

z = zipfile.ZipFile(ZIP)
names = [n for n in z.namelist() if n.lower().endswith(".txt")]
# fdr-MMDDYY.txt  (also fdr-MMDDYY_HHMMSS.txt restart fragments)
pat = re.compile(r"fdr-(\d{2})(\d{2})" + YY + r"(?:_\d+)?\.txt$", re.I)
sel = []
for n in names:
    m = pat.search(os.path.basename(n))
    if not m: continue
    mm, dd = int(m.group(1)), int(m.group(2))
    if 1 <= mm <= 12 and dd in SAMPLE_DAYS:
        sel.append((mm, dd, n))
sel.sort()
print(f"[{YEAR}] {len(names)} txt files; selected {len(sel)} sample-day files")
print("  months covered:", sorted(set(mm for mm, _, _ in sel)))

periods, dec3 = [], []
n_tot = 0; s_tot = 0.0; ss_tot = 0.0
n_dropped = 0

def parse_file(raw, mm, dd):
    """Return DataFrame t, dev from raw bytes. Robust to ragged whitespace."""
    global n_dropped
    txt = raw.decode("latin-1", "replace")
    rows = []
    for ln in txt.splitlines():
        p = ln.split()
        if len(p) < 5:
            continue
        # p[1]=MMDDYY p[2]=HHMMSS p[3]=decisec p[4]=freq
        try:
            hhmmss = p[2]; dec = int(p[3]); f = float(p[4])
        except ValueError:
            continue
        if not (49.0 <= f <= 51.0):
            n_dropped += 1
            continue
        if len(hhmmss) != 6 or not hhmmss.isdigit():
            continue
        hh = int(hhmmss[0:2]); mi = int(hhmmss[2:4]); se = int(hhmmss[4:6])
        if hh > 23 or mi > 59 or se > 59 or not (1 <= dec <= 10):
            continue
        # seconds-of-day + decisecond fraction
        sod = hh*3600 + mi*60 + se + (dec-1)/10.0
        rows.append((sod, f-50.0))
    if not rows:
        return None
    arr = np.array(rows)
    return arr  # cols: sod, dev

for mm, dd, n in sel:
    with z.open(n) as fh:
        raw = fh.read()
    arr = parse_file(raw, mm, dd)
    if arr is None or len(arr) < 1000:
        continue
    # dedupe by sod (restart fragments can overlap): keep first
    order = np.argsort(arr[:, 0], kind="mergesort")
    arr = arr[order]
    _, uidx = np.unique(arr[:, 0], return_index=True)
    arr = arr[np.sort(uidx)]
    sod = arr[:, 0]; dev = arr[:, 1]
    # absolute timestamp (UTC-assumed) for this day
    day0 = pd.Timestamp(f"{YEAR}-{mm:02d}-{dd:02d}")
    t = day0 + pd.to_timedelta(sod, unit="s")
    # global moments (10 Hz)
    n_tot += len(dev); s_tot += dev.sum(); ss_tot += (dev**2).sum()
    # 30-min bins + upcrossings
    binid = (sod // 1800).astype(int)
    a = np.abs(dev)
    dfp = pd.DataFrame({"bin30": binid})
    counts = dfp.groupby("bin30").size().rename("n_samp")
    base = pd.DataFrame({"n_samp": counts})
    for thr in THR:
        up = (a[1:] >= thr) & (a[:-1] < thr)
        # only count crossings where both samples are within the same day & consecutive in time
        # (approx: require sod gap < 0.25s so we don't cross gaps)
        gap = (sod[1:] - sod[:-1]) < 0.25
        upv = up & gap
        b = binid[1:][upv]
        c = pd.Series(b).groupby(b).size() if upv.any() else pd.Series(dtype=int)
        base[f"up_{thr}"] = c
    base = base.fillna(0).reset_index().rename(columns={"index": "bin30"})
    base["bin"] = day0 + pd.to_timedelta(base["bin30"]*1800, unit="s")
    periods.append(base.drop(columns="bin30"))
    # 3-min decimation: first sample within each 180-s bin
    bin3 = (sod // 180).astype(int)
    d3 = pd.DataFrame({"bin3": bin3, "dev": dev, "sod": sod})
    first = d3.groupby("bin3").first().reset_index()
    first["t"] = day0 + pd.to_timedelta(first["sod"], unit="s")
    dec3.append(first[["t", "dev"]])

P = pd.concat(periods, ignore_index=True).groupby("bin").sum().reset_index()
D3 = pd.concat(dec3, ignore_index=True).sort_values("t").reset_index(drop=True)
P.to_parquet(os.path.join(OUT, f"fdr_periods_{YEAR}.parquet"))
D3.to_parquet(os.path.join(OUT, f"fdr_dev3min_{YEAR}.parquet"))

mu = s_tot/n_tot; sd = np.sqrt(ss_tot/n_tot - mu**2)
print(f"[{YEAR}] parsed days: {len(sel)}  30-min periods: {len(P)}  3-min rows: {len(D3)}")
print(f"[{YEAR}] 10Hz marginal: mean={mu:+.5f} sd={sd:.5f} Hz  n_samples={n_tot:,}  dropped(freq oob)={n_dropped:,}")
print(f"[{YEAR}] 3-min dev sd={D3['dev'].std():.5f}")
print(f"[{YEAR}] upcross totals: " + "  ".join(f"{c}={int(P[c].sum())}" for c in P.columns if c.startswith('up_')))
print(f"[{YEAR}] period span: {P['bin'].min()} -> {P['bin'].max()}")
