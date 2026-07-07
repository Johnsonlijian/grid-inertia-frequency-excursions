"""PREREGISTERED third-grid tests (PREREGISTRATION_third_grid_2026-07-04.md).
P-A: controlled dose-response (SNSP dose: b>0 expected, z>3; sync-MW proxy: b<0).
P-B: threshold hierarchy. P-C: shape ordering must predict attenuation ordering.
Pipeline identical to GB/Nordic: Poisson GLM, offset log(exposure), cluster-by-day, month FE."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

B = r"E:\NatureTriad_data\grid_kramers_ie"
P = pd.read_parquet(os.path.join(B, "ie_periods_freq.parquet"))
D = pd.read_parquet(os.path.join(B, "ie_dose_30min.parquet"))
d = P.merge(D, on="bin", how="inner").dropna(subset=["snsp", "demand", "wind", "sync_MW"])
d = d[d["n5s"] > 240].copy()           # >=2/3 of a full 30-min of valid 5-s samples (360)
d["expo"] = d["n5s"]/720.0             # hours
d["month"] = d["bin"].dt.month.astype("category")
d["day"] = d["bin"].dt.floor("D")
for c in ["snsp", "demand", "wind", "sync_MW"]:
    d[c+"_z"] = (d[c]-d[c].mean())/d[c].std()
print(f"joined periods: {len(d)}  span {d['bin'].min()} -> {d['bin'].max()}")

def fit(formula, data, dosecol, label):
    data = data.copy(); data["month"] = data["month"].cat.remove_unused_categories()
    grp = data["day"].astype("category").cat.codes.values
    g = smf.glm(formula, data=data, family=sm.families.Poisson(), offset=np.log(data["expo"])
                ).fit(cov_type="cluster", cov_kwds={"groups": grp})
    zn = dosecol+"_z"
    b = g.params[zn]/data[dosecol].std(); z = g.params[zn]/g.bse[zn]
    disp = (g.resid_pearson**2).sum()/g.df_resid
    print(f"  {label:52s} b={b:+.3e} z={z:+.2f} disp={disp:.1f}")
    return b, z

print("\n=== P-A: registered spec (SNSP dose; prediction b_snsp>0, z>3) ===")
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    fit("y ~ snsp_z + demand_z + wind_z + C(month)", d, "snsp", f"{thr}: snsp + demand + wind + month")
    fit("y ~ snsp_z + demand_z + C(month)", d, "snsp", f"{thr}: snsp + demand + month (no wind)")
print("  [raw for confound comparison]")
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    fit("y ~ snsp_z", d, "snsp", f"{thr}: raw snsp only")

print("\n=== P-A': sync-MW inertia proxy (prediction b<0); K*/Kmed dimensionless ===")
Kmed = d["sync_MW"].median()
for thr in ["up_0.05", "up_0.1"]:
    d["y"] = d[thr].round().astype(int)
    b, z = fit("y ~ sync_MW_z + demand_z + wind_z + C(month)", d, "sync_MW", f"{thr}: syncMW + dem + wind + month")
    if b < 0: print(f"      K*(proxy)={-1/b:.0f} MW-units  K*/Kmed={(-1/b)/Kmed:.3f}  (Kmed={Kmed:.0f})")

print("\n=== P-B: threshold hierarchy (fixed thresholds; 0.15/0.2 underpowered, report only) ===")
for thr in ["up_0.05", "up_0.1", "up_0.15", "up_0.2"]:
    d["y"] = d[thr].round().astype(int)
    print(f"  {thr}: events={d['y'].sum()}")

print("\n=== P-C leg 1: frequency-shape diagnostics (3-min series) ===")
D3 = pd.read_parquet(os.path.join(B, "ie_freq_3min.parquet"))
x = D3["dev"].to_numpy(); x = x[np.isfinite(x)]
mu, sd = x.mean(), x.std(); xc = x-mu
exk = (xc**4).mean()/sd**4 - 3
a_ = np.sort(np.abs(xc)); k_ = int(len(a_)*0.01)
hill = 1.0/np.mean(np.log(a_[-k_:]/a_[-k_-1]))
j5 = float(np.mean(np.abs(xc) > 5*sd))
print(f"  IE 3-min: sd={sd:.4f} exKurt={exk:+.2f} Hill={hill:.2f} jump>5s={j5*100:.4f}%")
print(f"  anchors: GB exKurt=-0.75 (bounded), Nordic +1.49 (leptokurtic)")

print("\n=== P-C leg 2: sigma_f-normalised occupation sensitivity (matched 3-min protocol) ===")
SIGF = 0.0184
D3["bin"] = D3["t"].dt.floor("30min")
occ = D3.groupby("bin").agg(nsamp=("dev", "size"),
                            **{f"ex{k}": ("dev", lambda s, kk=k: int((s.abs() > kk*SIGF).sum())) for k in [2, 2.5, 3]}).reset_index()
m = occ.merge(D, on="bin", how="inner").dropna(subset=["snsp", "demand", "sync_MW"])
m = m[m["nsamp"] >= 7].copy()
m["month"] = m["bin"].dt.month.astype("category"); m["day"] = m["bin"].dt.floor("D")
m["expo"] = m["nsamp"].astype(float)
for c in ["sync_MW", "demand"]:
    m[c+"_z"] = (m[c]-m[c].mean())/m[c].std()
KmedM = m["sync_MW"].median()
for k in [2, 2.5, 3]:
    m["y"] = m[f"ex{k}"]
    grp = m["day"].astype("category").cat.codes.values
    g = smf.glm("y ~ sync_MW_z + demand_z + C(month)", data=m, family=sm.families.Poisson(),
                offset=np.log(m["expo"])).fit(cov_type="cluster", cov_kwds={"groups": grp})
    b = g.params["sync_MW_z"]/m["sync_MW"].std(); z = g.params["sync_MW_z"]/g.bse["sync_MW_z"]
    th = 2/k**2
    if b < 0:
        KsKm = (-1/b)/KmedM
        print(f"  k={k}: events={m['y'].sum():>7d} b={b:+.3e} z={z:+.2f}  K*/Kmed={KsKm:.2f}  theory={th:.2f}  a_IE={KsKm/th:.2f}")
    else:
        print(f"  k={k}: events={m['y'].sum():>7d} b={b:+.3e} z={z:+.2f}  b>=0 -> K* undefined (infinite attenuation)")
print("\n  anchors: a_GB=9.8-11.5 (increment norm), a_Nordic=1.38-2.10")
print("  P-C consistency: shape ordering (bounded->large a) must match attenuation ordering.")
