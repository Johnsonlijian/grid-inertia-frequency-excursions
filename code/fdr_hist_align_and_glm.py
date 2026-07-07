"""Historical Ireland dose-response GLM (2015+2016 FDR upcrossings vs EirGrid dose).
Step 1: timezone diagnosis - test FDR-UTC bins against BOTH utc-binned and local-binned dose,
        pick the alignment maximizing dose coverage & the expected diurnal correlation.
Step 2: registered Poisson GLM: y=upcrossings, offset=log(exposure hours),
        covariates z-scored, C(month), cluster-robust by day.
        SNSP dose: expect b>0, z>0. sync_MW proxy: expect b<0.
"""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

B = r"E:\NatureTriad_data\grid_kramers_ie"
# pool FDR periods
Pf = pd.concat([pd.read_parquet(os.path.join(B, f"fdr_periods_{y}.parquet")) for y in ["2015", "2016"]],
               ignore_index=True)
# exposure: full 30-min = 18000 samples at 10Hz; require >=1/3 coverage
Pf["expo"] = Pf["n_samp"]/36000.0*0.5*2   # hours: n_samp/(10*3600) ... 30min=18000 samp -> 0.5h
Pf["expo"] = Pf["n_samp"]/36000.0          # n_samp/(10*3600)=hours (10Hz*3600s=36000/hr)
Pf = Pf[Pf["n_samp"] >= 6000].copy()       # >=1/3 of a 30-min (6000 of 18000 samples)
print(f"FDR periods with >=1/3 coverage: {len(Pf)}")

Du = pd.read_parquet(os.path.join(B, "ie_hist_dose_30min_utc.parquet"))
Dl = pd.read_parquet(os.path.join(B, "ie_hist_dose_30min_local.parquet"))

def diag(dose, tag):
    m = Pf.merge(dose, on="bin", how="inner").dropna(subset=["snsp", "demand", "sync_MW"])
    # diurnal correlation: demand vs up_0.05 rate should be... test corr of hour-of-day means
    m2 = m.copy(); m2["hr"] = m2["bin"].dt.hour
    hd = m2.groupby("hr").agg(dem=("demand", "mean"), up=("up_0.05", "sum"), n=("n_samp", "sum"))
    c = hd["dem"].corr(hd["up"]/hd["n"])
    print(f"  align={tag}: joined={len(m)}  hour(demand,up-rate) corr={c:+.3f}")
    return len(m)

print("Timezone alignment diagnosis:")
nu = diag(Du, "FDR-UTC vs dose-UTC")
nl = diag(Dl, "FDR-UTC vs dose-LOCAL")

# Use UTC-UTC (both should be UTC; FDR assumed UTC, dose converted to UTC). Report both coverages.
D = Du
d = Pf.merge(D, on="bin", how="inner").dropna(subset=["snsp", "demand", "sync_MW", "wind"])
d["month"] = d["bin"].dt.month.astype("category")
d["day"] = d["bin"].dt.floor("D")
for c in ["snsp", "demand", "wind", "sync_MW"]:
    d[c+"_z"] = (d[c]-d[c].mean())/d[c].std()
print(f"\nGLM sample: {len(d)} periods, {d['day'].nunique()} distinct days, span {d['bin'].min()} -> {d['bin'].max()}")

def fit(formula, dosecol, label):
    grp = d["day"].astype("category").cat.codes.values
    g = smf.glm(formula, data=d, family=sm.families.Poisson(),
                offset=np.log(d["expo"])).fit(cov_type="cluster", cov_kwds={"groups": grp})
    zn = dosecol+"_z"
    b = g.params[zn]/d[dosecol].std(); z = g.params[zn]/g.bse[zn]
    disp = (g.resid_pearson**2).sum()/g.df_resid
    print(f"  {label:48s} b={b:+.3e} z={z:+.2f} disp={disp:.1f}")
    return b, z

print("\n=== P-A: SNSP dose (registered; predict b>0, z>0) ===")
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    fit(f"y ~ snsp_z + demand_z + wind_z + C(month)", "snsp", f"{thr}: snsp+demand+wind+month")
    fit(f"y ~ snsp_z + demand_z + C(month)", "snsp", f"{thr}: snsp+demand+month (no wind)")
print("  [raw snsp only]")
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    fit("y ~ snsp_z", "snsp", f"{thr}: raw snsp only")

print("\n=== P-A': sync-MW inertia proxy (predict b<0) ===")
Kmed = d["sync_MW"].median()
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    b, z = fit(f"y ~ sync_MW_z + demand_z + wind_z + C(month)", "sync_MW", f"{thr}: syncMW+dem+wind+month")
    if b < 0:
        print(f"        K*(proxy)={-1/b:.0f}  K*/Kmed={(-1/b)/Kmed:.3f}  (Kmed={Kmed:.0f})")

print("\n=== P-B: threshold hierarchy (event counts) ===")
for thr in ["up_0.05", "up_0.1", "up_0.15", "up_0.2"]:
    print(f"  {thr}: total events={int(d[thr].sum())}")
