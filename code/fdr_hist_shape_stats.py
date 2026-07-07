"""Compute SHAPE stats on the 3-min decimated dev series for a given year (or pooled).
exKurt (excess kurtosis), Hill index (top 1% |dev|), 3-sigma & 4-sigma exceedance RATIOS
vs Gaussian expectation. Same protocol as modern-Ireland reference.
Reference anchors: modern IE exKurt=-0.35 Hill=13.0 3sig=0.28x | GB -0.75/10.5/0.10x | Nordic +1.5/6.1/3.6x."""
import pandas as pd, numpy as np, sys, os
from scipy import stats

B = r"E:\NatureTriad_data\grid_kramers_ie"
years = sys.argv[1:] if len(sys.argv) > 1 else ["2015", "2016"]

frames = []
for y in years:
    p = os.path.join(B, f"fdr_dev3min_{y}.parquet")
    if os.path.exists(p):
        df = pd.read_parquet(p); df["year"] = y; frames.append(df)
D = pd.concat(frames, ignore_index=True)
x = D["dev"].to_numpy(float); x = x[np.isfinite(x)]
mu, sd = x.mean(), x.std(); xc = x - mu

exk = (xc**4).mean()/sd**4 - 3.0
a = np.sort(np.abs(xc)); k = int(len(a)*0.01)
hill = 1.0/np.mean(np.log(a[-k:]/a[-k-1]))

# N-sigma exceedance RATIO vs Gaussian
def ratio(nsig):
    emp = np.mean(np.abs(xc) > nsig*sd)
    gauss = 2*(1 - stats.norm.cdf(nsig))
    return emp, gauss, (emp/gauss if gauss > 0 else np.nan)

label = "+".join(years)
print(f"=== SHAPE STATS [{label}]  (3-min decimated, n={len(x):,}) ===")
print(f"  mean={mu:+.5f} sd={sd:.5f} Hz")
print(f"  excess kurtosis = {exk:+.3f}")
print(f"  Hill index (top 1%) = {hill:.2f}")
for ns in [3, 4]:
    emp, g, r = ratio(ns)
    print(f"  {ns}-sigma: empirical={emp:.3e}  gaussian={g:.3e}  RATIO={r:.3f}x")
print(f"  skewness={stats.skew(xc):+.3f}")
print("  --- reference: modern IE exKurt=-0.35 Hill=13.0 3sig=0.28x (bounded/sub-Gaussian)")
print("  ---            GB -0.75/10.5/0.10x | Nordic +1.5/6.1/3.6x (diffusive)")

# per-year breakdown if pooled
if len(years) > 1:
    print("\n  per-year:")
    for y in years:
        xy = D[D["year"] == y]["dev"].to_numpy(float); xy = xy[np.isfinite(xy)]
        m2, s2 = xy.mean(), xy.std(); c2 = xy-m2
        ek = (c2**4).mean()/s2**4 - 3
        aa = np.sort(np.abs(c2)); kk = int(len(aa)*0.01)
        hh = 1.0/np.mean(np.log(aa[-kk:]/aa[-kk-1]))
        emp3 = np.mean(np.abs(c2) > 3*s2); r3 = emp3/(2*(1-stats.norm.cdf(3)))
        print(f"    {y}: n={len(xy):>6,} sd={s2:.4f} exKurt={ek:+.2f} Hill={hh:.2f} 3sig={r3:.2f}x")
