"""Analyze NEM MAINLAND: build canonical 30-min period table, run confound-controlled Poisson GLM
(dose = inertia proxy), compute K*/Kmed + attenuation a, and full-span frequency shape stats.
Mirrors the canonical GB/Nordic/IE pipeline."""
import os, glob
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

WORK = r"E:\NatureTriad_data\grid_nem\work"
OUT = r"E:\NatureTriad_data\grid_nem"

def load_periods(months):
    freqs, iners, dems = [], [], []
    for ym in months:
        fp = os.path.join(WORK, f"freq30_{ym}.parquet")
        ip = os.path.join(WORK, f"inertia5_{ym}.parquet")
        dp = os.path.join(WORK, f"demand5_{ym}.parquet")
        if not (os.path.exists(fp) and os.path.exists(ip) and os.path.exists(dp)):
            print(f"  missing {ym}, skip"); continue
        freqs.append(pd.read_parquet(fp))
        iners.append(pd.read_parquet(ip))
        dems.append(pd.read_parquet(dp))
    freq = pd.concat(freqs, ignore_index=True)
    iner = pd.concat(iners, ignore_index=True)
    dem = pd.concat(dems, ignore_index=True)
    # aggregate 5-min inertia & demand to 30-min (mean over the 6 intervals)
    iner["p30"] = iner["t"].dt.floor("30min")
    dem["p30"] = dem["t"].dt.floor("30min")
    ig = iner.groupby("p30").agg(inertia_proxy=("inertia_proxy", "mean"),
                                 sync_gen=("sync_gen", "mean"),
                                 sync_online=("sync_online", "mean")).reset_index()
    dg = dem.groupby("p30").agg(demand=("mainland_demand", "mean")).reset_index()
    per = freq.merge(ig, left_on="start", right_on="p30", how="inner").merge(
        dg, left_on="start", right_on="p30", how="inner")
    per = per.drop(columns=[c for c in per.columns if c == "p30"])
    per["day"] = per["start"].dt.date
    per["month"] = per["start"].dt.month
    return per

def run_glm(per, ycol, dosecol="inertia_proxy", extra=None):
    d = per.copy()
    d = d[d["n_samp"] > 50].copy()  # need adequate exposure
    d["logoff"] = np.log(d["n_samp"] * 4.0 / 3600.0)  # exposure in hours (4s samples)
    d["y"] = d[ycol].astype(float)                    # safe response name (avoid dots)
    d["dose_z"] = (d[dosecol] - d[dosecol].mean()) / d[dosecol].std()
    d["dem_z"] = (d["demand"] - d["demand"].mean()) / d["demand"].std()
    d["month_f"] = d["month"].astype(str)
    terms = ["dose_z", "dem_z", "C(month_f)"]
    if extra:
        for e in extra:
            d[e + "_z"] = (d[e] - d[e].mean()) / d[e].std()
            terms.append(e + "_z")
    formula = "y ~ " + " + ".join(terms)
    model = smf.glm(formula, data=d, family=sm.families.Poisson(),
                    offset=d["logoff"])
    res = model.fit(cov_type="cluster", cov_kwds={"groups": d["day"].astype(str)})
    return res, d

def marginal_attenuation(months, ksigmas=(2.0, 2.5, 3.0)):
    """Canonical 'marginal sigma' attenuation a: for thresholds at k*sigma of the marginal |dev|
    distribution, a = (empirical exceedance fraction) / (Gaussian-predicted exceedance fraction).
    a~1 => bounded (excursions Gaussian-suppressed); a>>1 => diffusive (fat-tailed amplification).
    Matches GB/Nordic refit_all_thresholds framework."""
    devs = []
    for ym in months:
        rp = os.path.join(WORK, f"freq4s_{ym}.parquet")
        if os.path.exists(rp):
            devs.append(pd.read_parquet(rp)["dev"].astype("float32").values)
    dev = np.concatenate(devs); dev = dev[np.isfinite(dev)]
    sd = dev.std(); absd = np.abs(dev)
    rows = []
    for k in ksigmas:
        thr = k * sd
        emp = np.mean(absd > thr)                       # empirical exceedance fraction
        pred = 2 * (1 - stats.norm.cdf(k))              # Gaussian-predicted fraction
        a = emp / pred if pred > 0 else np.nan
        rows.append(dict(ksigma=k, thr_Hz=round(float(thr), 5),
                         emp_frac=emp, gauss_frac=pred, a=round(float(a), 3),
                         n_exceed=int((absd > thr).sum())))
    return pd.DataFrame(rows), float(sd)

def dose_attenuation(per, ycol, dosecol="inertia_proxy", nbins=10):
    """Physical dose-response: event rate vs inertia decile (for K* and low/high ratio)."""
    d = per[per["n_samp"] > 50].copy()
    d["rate"] = d[ycol] / (d["n_samp"] * 4.0 / 3600.0)
    d["dbin"] = pd.qcut(d[dosecol], nbins, labels=False, duplicates="drop")
    g = d.groupby("dbin").agg(dose=(dosecol, "median"), rate=("rate", "mean"),
                              n=("rate", "size")).reset_index()
    Kmed = d[dosecol].median()
    lo = g["rate"].iloc[0]; hi = g["rate"].iloc[-1]
    ratio = lo / hi if hi > 0 else np.nan
    return g, Kmed, ratio

def shape_stats(months):
    devs = []
    for ym in months:
        rp = os.path.join(WORK, f"freq4s_{ym}.parquet")
        if os.path.exists(rp):
            devs.append(pd.read_parquet(rp)["dev"].astype("float32").values)
    dev = np.concatenate(devs)
    dev = dev[np.isfinite(dev)]
    sd = dev.std()
    exk = stats.kurtosis(dev, fisher=True)
    absd = np.sort(np.abs(dev))[::-1]
    k = int(0.01 * len(absd)); top = absd[:k]; xmin = absd[k]
    hill = 1.0 / np.mean(np.log(top / xmin))
    def exc(nsig):
        s = dev.std(); emp = np.mean(np.abs(dev) > nsig * s)
        g = 2 * (1 - stats.norm.cdf(nsig)); return emp / g if g > 0 else np.nan
    return dict(n=len(dev), sd_Hz=round(float(sd), 5), exkurt=round(float(exk), 3),
                hill_top1pct=round(float(hill), 2), exc3=round(float(exc(3)), 3),
                exc4=round(float(exc(4)), 3))

if __name__ == "__main__":
    months = ["202501", "202502", "202503", "202504", "202505", "202506"]
    avail = [m for m in months if os.path.exists(os.path.join(WORK, f"freq30_{m}.parquet"))]
    print("months available:", avail)
    per = load_periods(avail)
    print("period table:", per.shape, "| days:", per["day"].nunique())
    per.to_parquet(os.path.join(OUT, "nem_periods_controlled.parquet"), index=False)

    print("\n=== CANONICAL POISSON GLM (dose = inertia_proxy, controls: demand + C(month), cluster by day) ===")
    for ycol in ["up_0.05", "up_0.1", "occ_0.05", "occ_0.1"]:
        try:
            res, d = run_glm(per, ycol)
            b = res.params["dose_z"]; z = res.tvalues["dose_z"]; p = res.pvalues["dose_z"]
            print(f"  {ycol}: dose_z beta={b:+.4f}  z={z:+.2f}  p={p:.2e}  (n={len(d)})")
        except Exception as e:
            print(f"  {ycol}: GLM failed: {e}")

    print("\n=== MARGINAL-SIGMA ATTENUATION a (regime placement; a~1 bounded, a>>1 diffusive) ===")
    at, sd = marginal_attenuation(avail)
    print(at.to_string(index=False))
    print(f"  marginal sd = {sd:.5f} Hz")
    print("  Anchor a @ marginal: GB ~0.71-1.16 (bounded) | Nordic ~4.6-6.1 (diffusive)")

    print("\n=== PHYSICAL DOSE-RESPONSE (event rate vs inertia decile) ===")
    for ycol in ["up_0.05", "occ_0.05"]:
        g, Kmed, ratio = dose_attenuation(per, ycol)
        print(f"  {ycol}: Kmed(inertia_proxy)={Kmed:.0f} MW.s-equiv  rate(low/high inertia decile)={ratio:.2f}")
        print("   decile rates:", [round(r, 3) for r in g["rate"].tolist()])

    print("\n=== FULL-SPAN FREQUENCY SHAPE ===")
    ss = shape_stats(avail)
    for k, v in ss.items():
        print(f"  {k} = {v}")
    print("\n  Anchors: GB -0.75/10.5/0.1 | IE -0.35/13.0/0.28 | Nordic +1.5/6.1/3.6 | CE +1.04/5.8/3.15")

    # persist a compact results json
    import json
    res_out = {
        "grid": "AEMO NEM MAINLAND (NSW+QLD+VIC+SA synchronous area)",
        "span": f"{avail[0]}..{avail[-1]}", "n_periods": int(len(per)), "n_days": int(per['day'].nunique()),
        "shape": ss, "marginal_sd_Hz": round(sd, 5),
        "attenuation_marginal": at.to_dict(orient="records"),
    }
    for ycol in ["up_0.05", "up_0.1", "occ_0.05", "occ_0.1"]:
        try:
            r, dd = run_glm(per, ycol)
            res_out[f"glm_{ycol}"] = dict(beta=float(r.params["dose_z"]),
                                          z=float(r.tvalues["dose_z"]),
                                          p=float(r.pvalues["dose_z"]))
        except Exception:
            pass
    with open(os.path.join(OUT, "nem_taxonomy_results.json"), "w") as f:
        json.dump(res_out, f, indent=1)
    print("\nwrote", os.path.join(OUT, "nem_taxonomy_results.json"))
