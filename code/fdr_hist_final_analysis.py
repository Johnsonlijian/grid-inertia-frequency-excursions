"""FINAL historical-Ireland replication analysis + robustness.
(1) Robust shape stats: pooled + per-year + with the single dominant 2015 event day removed
    (to show whether leptokurtosis is a genuine-but-rare-event effect vs bulk regime).
(2) Dose-response robustness: drop the largest-event day; report SNSP & proxy signs.
(3) Threshold hierarchy K*/Kmed ordering.
"""
import pandas as pd, numpy as np, os
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf

B = r"E:\NatureTriad_data\grid_kramers_ie"

# ---------- SHAPE ----------
D3 = pd.concat([pd.read_parquet(os.path.join(B, f"fdr_dev3min_{y}.parquet")).assign(year=y)
                for y in ["2015", "2016"]], ignore_index=True)
D3["day"] = D3["t"].dt.floor("D")

def shape(x, tag):
    x = x[np.isfinite(x)]; mu, sd = x.mean(), x.std(); xc = x-mu
    exk = (xc**4).mean()/sd**4-3
    a = np.sort(np.abs(xc)); k = int(len(a)*0.01); hill = 1/np.mean(np.log(a[-k:]/a[-k-1]))
    def rat(ns):
        emp = np.mean(np.abs(xc) > ns*sd); g = 2*(1-stats.norm.cdf(ns)); return emp/g if g>0 else np.nan
    print(f"  {tag:32s} n={len(x):>6,} sd={sd:.4f} exKurt={exk:+.2f} Hill={hill:.2f} 3sig={rat(3):.2f}x 4sig={rat(4):.2f}x")
    return exk, hill, rat(3)

print("=== SHAPE (3-min decimated) ===")
shape(D3["dev"].to_numpy(float), "pooled 2015+2016")
shape(D3[D3.year=="2015"]["dev"].to_numpy(float), "2015")
shape(D3[D3.year=="2016"]["dev"].to_numpy(float), "2016")
# identify the day with the single largest |dev| and drop it
worst_day = D3.iloc[D3["dev"].abs().idxmax()]["day"]
print(f"  [largest single event on {worst_day.date()} : dev={D3['dev'].abs().max():.3f} Hz]")
shape(D3[D3.day != worst_day]["dev"].to_numpy(float), "pooled minus that 1 event-day")
# median-based robust kurtosis proxy: trimmed (drop top/bottom 0.1%)
x = D3["dev"].to_numpy(float); x=x[np.isfinite(x)]
lo,hi = np.quantile(x,[0.001,0.999]); xt = x[(x>=lo)&(x<=hi)]
shape(xt, "pooled 0.1%-winsor-trimmed")

# ---------- DOSE ROBUSTNESS ----------
print("\n=== DOSE-RESPONSE robustness (drop giant-event day) ===")
Pf = pd.concat([pd.read_parquet(os.path.join(B, f"fdr_periods_{y}.parquet")) for y in ["2015","2016"]], ignore_index=True)
Pf["expo"] = Pf["n_samp"]/36000.0
Pf = Pf[Pf["n_samp"] >= 6000].copy()
Du = pd.read_parquet(os.path.join(B, "ie_hist_dose_30min_utc.parquet"))
d = Pf.merge(Du, on="bin", how="inner").dropna(subset=["snsp","demand","sync_MW","wind"])
d["month"] = d["bin"].dt.month.astype("category"); d["day"] = d["bin"].dt.floor("D")
for c in ["snsp","demand","wind","sync_MW"]:
    d[c+"_z"]=(d[c]-d[c].mean())/d[c].std()

def fit(data, formula, dosecol, label):
    data = data.copy(); data["month"]=data["month"].cat.remove_unused_categories()
    grp = data["day"].astype("category").cat.codes.values
    g = smf.glm(formula, data=data, family=sm.families.Poisson(), offset=np.log(data["expo"])
                ).fit(cov_type="cluster", cov_kwds={"groups":grp})
    zn=dosecol+"_z"; b=g.params[zn]/data[dosecol].std(); z=g.params[zn]/g.bse[zn]
    print(f"  {label:52s} b={b:+.3e} z={z:+.2f}")
    return b,z

for tag, dd in [("FULL", d), ("drop 2015-06-22", d[d.day != pd.Timestamp('2015-06-22')])]:
    print(f" [{tag}, n={len(dd)}]")
    for thr in ["up_0.05","up_0.1"]:
        dd=dd.copy(); dd["y"]=dd[thr].round().astype(int)
        fit(dd, "y ~ snsp_z + demand_z + C(month)", "snsp", f"   {thr} SNSP+dem+month")
    for thr in ["up_0.05","up_0.1"]:
        dd=dd.copy(); dd["y"]=dd[thr].round().astype(int)
        fit(dd, "y ~ sync_MW_z + demand_z + wind_z + C(month)", "sync_MW", f"   {thr} proxy+dem+wind+month")

# ---------- K*/Kmed hierarchy (occupation-style, sigma-normalised, matched to modern P-C) ----------
print("\n=== attenuation a (sync_MW proxy, sigma-normalised occupation, 3-min) ===")
SIGF = D3["dev"].std()  # marginal 3-min sigma for historical
print(f"  sigma_f(3-min,hist)={SIGF:.4f} Hz")
D3["bin"]=D3["t"].dt.floor("30min")
occ = D3.groupby("bin").agg(nsamp=("dev","size"),
        **{f"ex{k}":("dev", lambda s,kk=k:int((s.abs()>kk*SIGF).sum())) for k in [2,2.5,3]}).reset_index()
m = occ.merge(Du,on="bin",how="inner").dropna(subset=["snsp","demand","sync_MW"])
m=m[m["nsamp"]>=7].copy(); m["month"]=m["bin"].dt.month.astype("category"); m["day"]=m["bin"].dt.floor("D")
m["expo"]=m["nsamp"].astype(float)
for c in ["sync_MW","demand"]: m[c+"_z"]=(m[c]-m[c].mean())/m[c].std()
KmedM=m["sync_MW"].median()
for k in [2,2.5,3]:
    m["y"]=m[f"ex{k}"]; grp=m["day"].astype("category").cat.codes.values
    g=smf.glm("y ~ sync_MW_z + demand_z + C(month)",data=m,family=sm.families.Poisson(),
              offset=np.log(m["expo"])).fit(cov_type="cluster",cov_kwds={"groups":grp})
    b=g.params["sync_MW_z"]/m["sync_MW"].std(); z=g.params["sync_MW_z"]/g.bse["sync_MW_z"]; th=2/k**2
    if b<0:
        KsKm=(-1/b)/KmedM; print(f"  k={k}: events={int(m['y'].sum()):>6d} b={b:+.3e} z={z:+.2f} K*/Kmed={KsKm:.2f} theory={th:.2f} a={KsKm/th:.2f}")
    else:
        print(f"  k={k}: events={int(m['y'].sum()):>6d} b={b:+.3e} z={z:+.2f} b>=0 (infinite attenuation)")
print("  anchors: a_IE-modern~14-15 (occ) | a_GB~10-11 | a_Nordic 1.4-2.1")
