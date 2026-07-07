"""Parse 1091 days of 5-s Ireland frequency into (a) 30-min period table with upcrossing
counts at fixed thresholds, (b) a 3-min decimated series parquet (for sigma_f, shape stats,
flexible sigma-normalised thresholds), (c) global 5-s moment accumulators.
Times are LOCAL Irish (SGD convention; same convention as the SNSP/demand/wind sources,
so joins are internally consistent; DST duplicates merge within bins - noted in analysis)."""
import pandas as pd, numpy as np, os, gzip, json

RAW = r"E:\NatureTriad_data\grid_kramers_ie\freq_raw"
OUT = r"E:\NatureTriad_data\grid_kramers_ie"
THR = [0.05, 0.10, 0.15, 0.20]

files = sorted(f for f in os.listdir(RAW) if f.endswith(".json.gz"))
print(f"{len(files)} day files")
periods, dec3 = [], []
n5 = 0; s5 = 0.0; ss5 = 0.0; s3sq_inc = 0.0; n3inc = 0
prev3 = None; prev3_t = None

for i, f in enumerate(files):
    with gzip.open(os.path.join(RAW, f), "rt", encoding="utf-8") as fh:
        rows = json.load(fh)
    d = pd.DataFrame(rows)
    d = d[d["Value"].notna()]
    if len(d) < 1000: continue
    d["t"] = pd.to_datetime(d["EffectiveTime"], format="%d-%b-%Y %H:%M:%S")
    d = d.sort_values("t")
    v = d["Value"].to_numpy(float)
    dev = v - 50.0
    dev = np.where(np.abs(dev) < 2.0, dev, np.nan)   # glitch guard
    ok = ~np.isnan(dev)
    n5 += ok.sum(); s5 += np.nansum(dev); ss5 += np.nansum(dev**2)
    # upcrossings per 30-min bin at fixed thresholds (consecutive-sample crossings)
    tb = d["t"].dt.floor("30min").to_numpy()
    a = np.abs(dev)
    for thr in THR:
        up = (a[1:] >= thr) & (a[:-1] < thr) & ok[1:] & ok[:-1]
        dd = pd.DataFrame({"bin": tb[1:][up]})
        c = dd.groupby("bin").size() if len(dd) else pd.Series(dtype=int)
        pf = pd.DataFrame({"bin": pd.unique(tb)}).set_index("bin")
        pf[f"up_{thr}"] = c
        if thr == THR[0]:
            nn = pd.Series(ok, index=tb).groupby(level=0).sum()
            pf["n5s"] = nn
            base = pf
        else:
            base[f"up_{thr}"] = pf[f"up_{thr}"]
    base = base.fillna(0).reset_index()
    periods.append(base)
    # 3-min decimation (phase 0): every 36th 5-s sample
    d3 = d.iloc[::36][["t", "Value"]].copy()
    d3["dev"] = d3["Value"] - 50.0
    d3 = d3[np.abs(d3["dev"]) < 2.0]
    dec3.append(d3[["t", "dev"]])
    if (i+1) % 200 == 0: print(f"  {i+1}/{len(files)}")

P = pd.concat(periods, ignore_index=True).groupby("bin").sum().reset_index()
P.to_parquet(os.path.join(OUT, "ie_periods_freq.parquet"))
D3 = pd.concat(dec3, ignore_index=True).sort_values("t")
D3.to_parquet(os.path.join(OUT, "ie_freq_3min.parquet"))
mu = s5/n5; sd5 = np.sqrt(ss5/n5 - mu**2)
inc = D3["dev"].diff()[D3["t"].diff() == pd.Timedelta("180s")]
print(f"\nperiods: {len(P)}  3min rows: {len(D3)}")
print(f"5-s marginal: mean={mu:+.4f} sd={sd5:.4f} Hz")
print(f"3-min marginal sd={D3['dev'].std():.4f}  increment sigma_f={inc.std()/np.sqrt(2):.4f} Hz  (n_pairs={inc.notna().sum()})")
print(f"upcross totals: " + "  ".join(f"{c}={int(P[c].sum())}" for c in P.columns if c.startswith('up_')))
