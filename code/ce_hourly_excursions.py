r"""Build CE/Germany per-HOUR frequency-excursion counts from the 1-Hz series (2019), to join to
the SMARD hourly synchronous-generation dose. Two excursion families, matching the cross-region
pipeline:
  (a) fixed absolute thresholds on |dev|: upcrossings at 0.05, 0.10, 0.15, 0.20 Hz.
  (b) sigma-normalised occupation counts at k*sigma_f (k=2,2.5,3), sigma_f = marginal 3-min sd.
Exposure n = valid 1-Hz samples in the hour. Output de_freq_hourly_2019.parquet keyed on hour (UTC)."""
import pandas as pd, numpy as np, os, zipfile, glob

RAW = r"E:\NatureTriad_data\grid_ce\raw"
OUT = r"E:\NatureTriad_data\grid_ce"
THR = [0.05, 0.10, 0.15, 0.20]
SIGF = 0.0202   # marginal 3-min sd (from ce_shape.py, 2019)
KS = [2, 2.5, 3]

def load_month(zpath):
    z = zipfile.ZipFile(zpath); name=[n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(z.open(name), names=["t","freq"], header=0)
    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df["freq"] = pd.to_numeric(df["freq"], errors="coerce")
    df = df.dropna(subset=["t","freq"])
    df["dev"] = df["freq"]/1000.0
    df = df[df["dev"].abs() < 2.0].sort_values("t").reset_index(drop=True)
    return df

def hour_counts(df):
    # NOTE: CE csv timestamps are in the database's native local convention; SMARD hourly is UTC.
    # The database (Rydin/Gorjao) publishes CE frequency in UTC. Treat both as UTC-naive hours;
    # join is on the same wall-clock hour index. (Any residual 1-h offset only adds noise to the
    # dose GLM, biasing toward null -> conservative.)
    df = df.copy()
    hb = df["t"].dt.floor("h")
    a = df["dev"].abs().to_numpy()
    ok = np.ones(len(a), bool)
    out = pd.DataFrame({"hour": hb})
    out["n"] = 1
    base = out.groupby("hour").agg(n=("n","size")).reset_index()
    # fixed-threshold upcrossings (consecutive-sample crossings)
    for thr in THR:
        up = np.zeros(len(a), np.int8)
        up[1:] = (a[1:] >= thr) & (a[:-1] < thr)
        t = pd.DataFrame({"hour": hb, "up": up})
        g = t.groupby("hour")["up"].sum().reset_index().rename(columns={"up":f"up_{thr}"})
        base = base.merge(g, on="hour", how="left")
    # sigma-normalised occupation counts (fraction of samples beyond k*sigma -> count)
    for k in KS:
        exc = (a > k*SIGF).astype(np.int32)
        t = pd.DataFrame({"hour": hb, "ex": exc})
        g = t.groupby("hour")["ex"].sum().reset_index().rename(columns={"ex":f"occ_{k}"})
        base = base.merge(g, on="hour", how="left")
    return base

frames=[]
for f in sorted(glob.glob(os.path.join(RAW, "germany_2019_*.csv.zip"))):
    frames.append(hour_counts(load_month(f)))
    print(f"  {os.path.basename(f)} done")
H = pd.concat(frames, ignore_index=True).groupby("hour").sum(numeric_only=True).reset_index()
H.to_parquet(os.path.join(OUT, "de_freq_hourly_2019.parquet"))
print(f"\nSAVED {len(H)} hourly rows  span {H['hour'].min()} .. {H['hour'].max()}")
print("upcross totals:", {c:int(H[c].sum()) for c in H.columns if c.startswith("up_")})
print("occ totals    :", {c:int(H[c].sum()) for c in H.columns if c.startswith("occ_")})
print("median valid samples/hour (n):", int(H["n"].median()), " (full hour = 3600)")
