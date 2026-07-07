"""Build historical Ireland 30-min dose table (2014-2017) from EirGrid xlsx (15-min).
Columns: SNSP (fraction), demand=NI+IE Demand, wind=NI+IE Wind Gen,
gen=NI+IE Generation, sync_MW = gen - wind (no solar reported 2014-17).
DateTime in xlsx is LOCAL Irish time; GMT Offset gives hours ahead of UTC (0 winter / 1 summer).
Produce TWO bin keys: bin_local (floor 30min of DateTime) and bin_utc (DateTime - offset, floor 30min),
so we can align to FDR (UTC) after diagnosing the offset."""
import pandas as pd, numpy as np, os

XH = r"E:\NatureTriad_data\grid_kramers_ie\xlsx_hist"
OUT = r"E:\NatureTriad_data\grid_kramers_ie"
frames = []
for f in ["System-Data-Qtr-Hourly-2014-2015.xlsx", "System-Data-Qtr-Hourly-2016-2017.xlsx"]:
    d = pd.read_excel(os.path.join(XH, f), sheet_name="System Data")
    d.columns = [str(c).strip() for c in d.columns]
    frames.append(d)
d = pd.concat(frames, ignore_index=True)

d["t_local"] = pd.to_datetime(d["DateTime"])
off = pd.to_numeric(d["GMT Offset"], errors="coerce").fillna(0)
d["t_utc"] = d["t_local"] - pd.to_timedelta(off, unit="h")

def num(col): return pd.to_numeric(d[col], errors="coerce")
o = pd.DataFrame({"t_local": d["t_local"], "t_utc": d["t_utc"]})
o["snsp"]   = num("SNSP")
o["demand"] = num("NI Demand") + num("IE Demand")
o["wind"]   = num("NI Wind Generation") + num("IE Wind Generation")
o["gen"]    = num("NI Generation") + num("IE Generation")
o["sync_MW"] = o["gen"] - o["wind"]
o = o.dropna(subset=["snsp", "demand", "sync_MW"])

for key, tcol in [("bin", "t_utc"), ("bin_local", "t_local")]:
    o[key] = o[tcol].dt.floor("30min")

g = o.groupby("bin")[["snsp", "demand", "wind", "gen", "sync_MW"]].mean().reset_index()
g_local = o.groupby("bin_local")[["snsp", "demand", "wind", "gen", "sync_MW"]].mean().reset_index().rename(columns={"bin_local":"bin"})
g.to_parquet(os.path.join(OUT, "ie_hist_dose_30min_utc.parquet"))
g_local.to_parquet(os.path.join(OUT, "ie_hist_dose_30min_local.parquet"))
print(f"UTC-binned dose: {len(g)} periods {g['bin'].min()} -> {g['bin'].max()}")
print(f"Local-binned dose: {len(g_local)} periods")
print(g[["snsp","demand","wind","sync_MW"]].describe().loc[["mean","std","min","50%","max"]].round(3).to_string())
print("SNSP fraction median:", round(g["snsp"].median(),3))
