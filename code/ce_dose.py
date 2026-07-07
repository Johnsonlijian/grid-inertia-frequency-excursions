r"""CE dose-response: does higher DE synchronous (dispatchable, inertia-providing) generation
predict FEWER frequency excursions? Poisson GLM identical to GB/IE/Nordic:
  y ~ sync_z + load_z + C(month), offset=log(exposure), cluster-robust by day.
sync proxy = nuclear+lignite+hardcoal+gas+hydro+biomass+pumped (MW).
Prediction if the inertia mechanism holds: b_sync < 0 (z negative).
CAVEAT (reported): German synchronous generation is only ~20-30% of CE-wide inertia, so this is
a WEAK proxy for the true synchronous-area inertia; shape placement is the primary result."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

CE = r"E:\NatureTriad_data\grid_ce"
F = pd.read_parquet(os.path.join(CE, "de_freq_hourly_2019.parquet"))   # hour(naive UTC), n, up_*, occ_*
G = pd.read_parquet(os.path.join(CE, "smard", "de_gen_hourly_2019.parquet"))  # t(UTC), sources MW

G["hour"] = pd.to_datetime(G["t"]).dt.tz_localize(None)
SYNC = ["nuclear","lignite","hardcoal","gas","hydro","biomass","pumped"]
G["sync"] = G[SYNC].sum(axis=1)
G["renew"] = G[["wind_on","wind_off","solar"]].sum(axis=1)
G = G[["hour","sync","renew","load"] + SYNC]

d = F.merge(G, on="hour", how="inner")
d = d[d["n"] > 2400].copy()                 # >=2/3 of a full hour of valid 1-Hz samples
d["expo"] = d["n"]/3600.0                    # hours
d["month"] = d["hour"].dt.month.astype("category")
d["day"] = d["hour"].dt.floor("D")
for c in ["sync","renew","load"]:
    d[c+"_z"] = (d[c]-d[c].mean())/d[c].std()
print(f"joined hours: {len(d)}  span {d['hour'].min()} .. {d['hour'].max()}")
print(f"sync proxy: median={d['sync'].median():.0f} MW  IQR=[{d['sync'].quantile(.25):.0f},{d['sync'].quantile(.75):.0f}]")
print(f"sync as share of (sync+renew) gen: median={100*(d['sync']/(d['sync']+d['renew'])).median():.1f}%")
Kmed = d["sync"].median()

def fit(ycol, formula, dosecol="sync", label=""):
    dd = d.copy()
    dd["y"] = dd[ycol].round().astype(int)
    dd["month"] = dd["month"].cat.remove_unused_categories()
    grp = dd["day"].astype("category").cat.codes.values
    g = smf.glm(formula, data=dd, family=sm.families.Poisson(),
                offset=np.log(dd["expo"])).fit(cov_type="cluster", cov_kwds={"groups": grp})
    zn = dosecol+"_z"
    b = g.params[zn]/dd[dosecol].std(); z = g.params[zn]/g.bse[zn]
    disp = (g.resid_pearson**2).sum()/g.df_resid
    ev = int(dd["y"].sum())
    Kstar = (-1/b) if b < 0 else np.nan
    ks = (Kstar/Kmed) if b < 0 else np.nan
    print(f"  {label:40s} events={ev:>8d} b_sync={b:+.3e} z={z:+.2f} disp={disp:.1f}"
          + (f"  K*/Kmed={ks:.2f}" if b<0 else "  (b>=0, K* undefined)"))
    return b, z

print("\n=== fixed-threshold upcrossings (sync dose; predict b<0) ===")
for thr in ["up_0.05","up_0.1"]:
    fit(thr, f"y ~ sync_z + load_z + C(month)", label=f"{thr}: sync + load + month")
print("  [raw sync-only, no controls]")
for thr in ["up_0.05","up_0.1"]:
    fit(thr, f"y ~ sync_z", label=f"{thr}: raw sync only")

print("\n=== sigma-normalised occupation counts (sync dose; predict b<0) ===")
for k in ["occ_2","occ_2.5","occ_3"]:
    fit(k, f"y ~ sync_z + load_z + C(month)", label=f"{k}: sync + load + month")

print("\n=== renewable-share cross-check (predict b_renew > 0: more inverter gen -> more excursions) ===")
for thr in ["up_0.05"]:
    for ycol in [thr, "occ_2"]:
        dd = d.copy(); dd["y"]=dd[ycol].round().astype(int)
        dd["month"]=dd["month"].cat.remove_unused_categories()
        grp=dd["day"].astype("category").cat.codes.values
        g=smf.glm("y ~ renew_z + load_z + C(month)", data=dd, family=sm.families.Poisson(),
                  offset=np.log(dd["expo"])).fit(cov_type="cluster",cov_kwds={"groups":grp})
        b=g.params["renew_z"]/dd["renew"].std(); z=g.params["renew_z"]/g.bse["renew_z"]
        print(f"  {ycol}: b_renew={b:+.3e} z={z:+.2f}  (expect z>0)")

print(f"\n  Kmed(sync)={Kmed:.0f} MW.  ANCHOR dose z: IE sync-proxy z=-5.3 @0.1Hz; GB z~-9; Nordic z(inertia)<0.")
print("  CAVEAT: DE sync gen ~= 20-30% of CE-wide inertia -> weak proxy; shape is primary.")
