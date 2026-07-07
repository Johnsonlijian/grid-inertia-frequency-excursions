"""Build the Ireland 30-min dose/covariate table from EirGrid official xlsx (15-min):
SNSP (fraction), AI demand, AI wind gen, AI total gen (+solar if present). Local Irish time
(same convention as SGD frequency). Also a scale-free inertia proxy: sync_MW = AIgen - wind - solar
(dimensionless K*/Kmed ratios cancel the unknown mean H)."""
import pandas as pd, numpy as np, os

X = r"E:\NatureTriad_data\grid_kramers_ie\xlsx"
OUT = r"E:\NatureTriad_data\grid_kramers_ie"
frames = []
for f in ["System-Data-Qtr-Hourly-2022-2023.xlsx", "System-Data-Qtr-Hourly-2024.xlsx", "System-Data-Qtr-Hourly-2025-V5.xlsx"]:
    d = pd.read_excel(os.path.join(X, f), sheet_name="System Data")
    d.columns = [str(c).strip() for c in d.columns]
    print(f, len(d), "rows; cols:", [c for c in d.columns][:18])
    frames.append(d)
d = pd.concat(frames, ignore_index=True)

def pick(*cands):
    for c in cands:
        if c in d.columns: return c
    m = [c for c in d.columns if all(w.lower() in c.lower() for w in cands[0].split())]
    return m[0] if m else None

c_dt   = pick("DateTime", "Date Time", "Time Stamp", "TimeStamp")
c_snsp = pick("SNSP")
c_dem  = [c for c in d.columns if "Demand" in c]
c_wind = [c for c in d.columns if "Wind Generation" in c]
c_gen  = [c for c in d.columns if c.endswith("Generation") and "Wind" not in c and "Solar" not in c]
c_sol  = [c for c in d.columns if "Solar" in c]
print("using:", c_dt, c_snsp, c_dem, c_wind, c_gen, c_sol)

d["t"] = pd.to_datetime(d[c_dt])
o = pd.DataFrame({"t": d["t"]})
o["snsp"]   = pd.to_numeric(d[c_snsp], errors="coerce")
o["demand"] = d[[c for c in c_dem  if c.startswith(("NI","IE"))]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
o["wind"]   = d[[c for c in c_wind if c.startswith(("NI","IE"))]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
o["gen"]    = d[[c for c in c_gen  if c.startswith(("NI","IE"))]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
c_solg = [c for c in d.columns if "Solar Generation" in c and c.startswith(("NI", "IE"))]
o["solar"]  = d[c_solg].apply(pd.to_numeric, errors="coerce").sum(axis=1) if c_solg else 0.0
o["sync_MW"] = o["gen"] - o["wind"] - o["solar"]
o = o[(o["t"] >= "2023-01-01") & (o["t"] < "2026-01-01")].dropna(subset=["snsp", "demand"])
o["bin"] = o["t"].dt.floor("30min")
g = o.groupby("bin")[["snsp", "demand", "wind", "gen", "solar", "sync_MW"]].mean().reset_index()
g.to_parquet(os.path.join(OUT, "ie_dose_30min.parquet"))
print(f"\n30-min dose table: {len(g)} periods {g['bin'].min()} -> {g['bin'].max()}")
print(g[["snsp","demand","wind","sync_MW"]].describe().loc[["mean","std","min","50%","max"]].to_string())
print("SNSP units check (fraction 0-1 expected): median =", g["snsp"].median())
