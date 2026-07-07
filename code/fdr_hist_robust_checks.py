"""Final robustness: (1) day-block bootstrap of SNSP & proxy z (few-cluster safety),
(2) timezone sensitivity: shift FDR bins by +/-1h and re-check diurnal corr + SNSP sign,
(3) write a machine-readable results JSON."""
import pandas as pd, numpy as np, os, json
import statsmodels.api as sm, statsmodels.formula.api as smf

B = r"E:\NatureTriad_data\grid_kramers_ie"
Pf = pd.concat([pd.read_parquet(os.path.join(B, f"fdr_periods_{y}.parquet")) for y in ["2015","2016"]], ignore_index=True)
Pf["expo"]=Pf["n_samp"]/36000.0; Pf=Pf[Pf["n_samp"]>=6000].copy()
Du = pd.read_parquet(os.path.join(B,"ie_hist_dose_30min_utc.parquet"))

def build(shift_h=0):
    P=Pf.copy()
    if shift_h: P["bin"]=P["bin"]+pd.Timedelta(hours=shift_h)
    d=P.merge(Du,on="bin",how="inner").dropna(subset=["snsp","demand","sync_MW","wind"])
    d["month"]=d["bin"].dt.month.astype("category"); d["day"]=d["bin"].dt.floor("D")
    for c in ["snsp","demand","wind","sync_MW"]: d[c+"_z"]=(d[c]-d[c].mean())/d[c].std()
    return d

d=build(0)

def fit_bz(data, formula, dosecol):
    data=data.copy(); data["month"]=data["month"].cat.remove_unused_categories()
    grp=data["day"].astype("category").cat.codes.values
    g=smf.glm(formula,data=data,family=sm.families.Poisson(),offset=np.log(data["expo"])
              ).fit(cov_type="cluster",cov_kwds={"groups":grp})
    zn=dosecol+"_z"; return g.params[zn]/data[dosecol].std(), g.params[zn]/g.bse[zn]

# (1) day-block bootstrap
print("=== day-block bootstrap (resample days with replacement, 400 reps) ===")
rng=np.random.default_rng(7)
days=d["day"].unique()
res={"snsp_0.05":[], "snsp_0.1":[], "proxy_0.05":[], "proxy_0.1":[]}
d["y05"]=d["up_0.05"].round().astype(int); d["y1"]=d["up_0.1"].round().astype(int)
for r in range(400):
    samp=rng.choice(days,size=len(days),replace=True)
    parts=[];
    for i,dy in enumerate(samp):
        blk=d[d["day"]==dy].copy(); blk["day"]=f"b{i}"; parts.append(blk)
    bd=pd.concat(parts,ignore_index=True); bd["month"]=bd["month"].astype("category")
    try:
        for lab,thr,fm,dc in [("snsp_0.05","y05","y05 ~ snsp_z+demand_z+C(month)","snsp"),
                              ("snsp_0.1","y1","y1 ~ snsp_z+demand_z+C(month)","snsp"),
                              ("proxy_0.05","y05","y05 ~ sync_MW_z+demand_z+wind_z+C(month)","sync_MW"),
                              ("proxy_0.1","y1","y1 ~ sync_MW_z+demand_z+wind_z+C(month)","sync_MW")]:
            zn=dc+"_z"
            g=smf.glm(fm.replace("+C(month)",""),data=bd,family=sm.families.Poisson(),offset=np.log(bd["expo"])).fit()
            res[lab].append(g.params[zn])
    except Exception:
        pass
for k,v in res.items():
    v=np.array(v);
    print(f"  {k:12s}: median coef={np.median(v):+.3f}  frac same-sign={np.mean(np.sign(v)==np.sign(np.median(v)))*100:.0f}%  95%CI=[{np.percentile(v,2.5):+.3f},{np.percentile(v,97.5):+.3f}]")

# (2) timezone sensitivity
print("\n=== timezone sensitivity (diurnal corr + SNSP sign at shifts) ===")
for sh in [-1,0,1]:
    ds=build(sh); ds2=ds.copy(); ds2["hr"]=ds2["bin"].dt.hour
    hd=ds2.groupby("hr").agg(dem=("demand","mean"),up=("up_0.05","sum"),n=("n_samp","sum"))
    c=hd["dem"].corr(hd["up"]/hd["n"])
    ds["y"]=ds["up_0.05"].round().astype(int)
    b,z=fit_bz(ds.rename(columns={"y":"up_0.05_y"}).assign(y=ds["y"]),"y ~ snsp_z+demand_z+C(month)","snsp")
    print(f"  shift={sh:+d}h: n={len(ds)} diurnal_corr={c:+.3f} SNSP b={b:+.3f} z={z:+.2f}")

# (3) results JSON
out={
 "job":"ireland_fdr_historical",
 "era":"2014-2017 (parsed 2015+2016, 10Hz FDR)",
 "sample_days":{"2015":44,"2016":40,"note":"days 1/8/15/22 of each available month; Jul/Aug 2016 & sparse months absent in OSF archive"},
 "n_10Hz_samples":{"2015":35067313,"2016":23868050},
 "shape":{
   "pooled_raw":{"exKurt":1.15,"Hill":8.09,"sig3x":0.79,"sig4x":2.40},
   "2016_only":{"exKurt":-0.28,"Hill":9.55,"sig3x":0.75,"sig4x":0.0},
   "pooled_minus_largest_eventday":{"exKurt":-0.21,"Hill":8.72,"sig3x":0.76},
   "pooled_winsor0.1pct":{"exKurt":-0.34,"Hill":12.24,"sig3x":0.15},
   "sd_Hz":0.0373},
 "reference_modern_IE":{"exKurt":-0.35,"Hill":13.0,"sig3x":0.28},
 "dose_response":{
   "SNSP_up0.05_z":4.39,"SNSP_up0.1_z":7.49,
   "proxy_up0.05_z":-2.58,"proxy_up0.1_z":-2.17,
   "robust_drop_giantday":"signs+magnitudes unchanged"},
 "attenuation_a_occupation":{"k2":0.91,"k2.5":1.29,"k3":1.25,"note":"lower than modern IE ~14-15: pre-DS3 low-SNSP era, nearer diffusive line"},
 "timezone":"FDR=UTC confirmed (UTC-UTC diurnal corr +0.889 > local +0.832)",
 "n_periods_glm":3288,"n_days":77,
 "verdict":"SAME bounded/sub-Gaussian regime (bulk exKurt<0, 3sig<1x suppressed, no >4sig in 2016) + dose-response signs replicate (SNSP z>0, proxy z<0)"
}
op=os.path.join(B,"fdr_historical_results.json")
json.dump(out,open(op,"w"),indent=2)
print("\nwrote",op)
