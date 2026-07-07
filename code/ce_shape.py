r"""CE/Germany frequency SHAPE placement in the regime taxonomy.
Protocol identical to GB/Ireland/Nordic: decimate the native series to 3-min resolution,
compute on the deviation dev=f-50 (Hz):
  excess kurtosis, Hill index (top 1% of |x-mean|), N-sigma exceedance ratio vs Gaussian
    (fraction |x|>k*sigma using the MARGINAL sigma), for k=3 and k=4.
CE has strong deterministic hour-boundary steps -> also report a variant excluding +/-60 s
around each full hour, to check if the hour step inflates the tail.
Input: E:\NatureTriad_data\grid_ce\raw\germany_YYYY_MM.csv.zip  (1-Hz, col Frequency in mHz).
Output: E:\NatureTriad_data\grid_ce\ce_freq_3min.parquet + printed stats.
"""
import pandas as pd, numpy as np, os, zipfile, glob
from scipy import stats as sstats

RAW = r"E:\NatureTriad_data\grid_ce\raw"
OUT = r"E:\NatureTriad_data\grid_ce"

def gauss_exceed(k):
    # P(|Z|>k) for standard normal
    return 2*sstats.norm.sf(k)

def load_month(zpath):
    z = zipfile.ZipFile(zpath)
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(z.open(name), names=["t","freq"], header=0)
    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df["freq"] = pd.to_numeric(df["freq"], errors="coerce")
    df = df.dropna(subset=["t","freq"])
    # mHz deviation -> Hz deviation
    df["dev"] = df["freq"]/1000.0
    # glitch guard identical spirit to IE (|dev|<2 Hz); CE never near this, but safe
    df = df[df["dev"].abs() < 2.0]
    return df[["t","dev"]]

def decimate_3min(df):
    # native is 1 Hz -> 3 min = every 180th sample (phase 0), matching IE's ::36 on 5-s
    d3 = df.iloc[::180].copy()
    return d3

def tail_stats(x, sigma_mode="marginal"):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    mu = x.mean(); sd = x.std()
    xc = x - mu
    exk = float((xc**4).mean()/sd**4 - 3.0)  # excess kurtosis (Fisher)
    a = np.sort(np.abs(xc)); n = len(a); k = max(int(n*0.01), 5)
    hill = float(1.0/np.mean(np.log(a[-k:]/a[-k-1])))
    out = dict(n=n, sd=sd, exkurt=exk, hill=hill)
    for kk in (3,4):
        emp = float(np.mean(np.abs(xc) > kk*sd))
        g = gauss_exceed(kk)
        out[f"exc{kk}_emp"] = emp
        out[f"exc{kk}_gauss"] = g
        out[f"exc{kk}_ratio"] = (emp/g) if g>0 else np.nan
    return out

def pretty(tag, s):
    print(f"[{tag}] n={s['n']:,}  sd={s['sd']:.4f} Hz  exKurt={s['exkurt']:+.3f}  Hill(top1%)={s['hill']:.2f}")
    print(f"        3-sig: emp={s['exc3_emp']*100:.4f}%  gauss={s['exc3_gauss']*100:.4f}%  ratio={s['exc3_ratio']:.2f}x")
    print(f"        4-sig: emp={s['exc4_emp']*100:.5f}%  gauss={s['exc4_gauss']*100:.5f}%  ratio={s['exc4_ratio']:.2f}x")

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(RAW, "germany_2019_*.csv.zip")))
    files20 = sorted(glob.glob(os.path.join(RAW, "germany_2020_*.csv.zip")))
    print(f"2019 months: {len(files)}   2020 months: {len(files20)}")
    d3all = []
    for f in files:
        df = load_month(f)
        d3 = decimate_3min(df)
        d3all.append(d3)
        print(f"  loaded {os.path.basename(f)}: 1Hz rows={len(df):,} -> 3min rows={len(d3):,}")
    D3 = pd.concat(d3all, ignore_index=True).sort_values("t").reset_index(drop=True)
    D3.to_parquet(os.path.join(OUT, "ce_freq_3min.parquet"))
    print(f"\nTOTAL 3-min series (2019): {len(D3):,} rows  span {D3['t'].min()} .. {D3['t'].max()}")

    x = D3["dev"].to_numpy()
    s_all = tail_stats(x)
    print("\n=== CE 2019 shape @3-min (ALL samples) ===")
    pretty("CE all", s_all)

    # hour-boundary exclusion: drop +/-60 s around each full hour.
    # (on the 3-min grid phase-0, samples land exactly on :00,:03,:06,... so the hour sample
    #  itself is at minute 0. Exclude any 3-min sample whose minute-of-hour is 0 -> that removes
    #  the on-the-hour step. Report separately.)
    mo = D3["t"].dt.minute
    mask_nohour = mo != 0
    s_nh = tail_stats(D3.loc[mask_nohour, "dev"].to_numpy())
    print("\n=== CE 2019 shape @3-min (EXCLUDING on-the-hour 3-min samples, minute==0) ===")
    pretty("CE no-hour", s_nh)

    # robustness on native 1-Hz too, for reference (not the matched protocol, but informative
    # about whether the deterministic step dominates the raw tail)
    print("\n=== reference: native 1-Hz full-resolution 2019 (not the matched 3-min protocol) ===")
    df_native = pd.concat([load_month(f)[["dev"]] for f in files], ignore_index=True)
    s_nat = tail_stats(df_native["dev"].to_numpy())
    pretty("CE 1Hz", s_nat)

    # 2020 Q1 robustness (matched 3-min)
    if files20:
        d3_20 = pd.concat([decimate_3min(load_month(f)) for f in files20], ignore_index=True)
        s20 = tail_stats(d3_20["dev"].to_numpy())
        print("\n=== CE 2020 Q1 shape @3-min (robustness) ===")
        pretty("CE 2020Q1", s20)

    print("\n=== ANCHORS ===")
    print("  Ireland: exKurt -0.35, Hill 13.0, 3-sig 0.28x  (bounded/sub-Gaussian)")
    print("  GB     : exKurt -0.75, Hill 10.5, 3-sig 0.10x  (bounded/sub-Gaussian)")
    print("  Nordic : exKurt +1.5,  Hill 6.1,  3-sig 3.6x   (diffusive/leptokurtic)")
