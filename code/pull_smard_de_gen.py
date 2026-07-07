r"""Pull SMARD.de hourly generation-by-source for DE, 2019 (keyless). Weekly buckets.
Synchronous/dispatchable (inertia proxy): 1224 nuclear, 1223 lignite, 4069 hardcoal,
  4071 gas, 1226 hydro, 4066 biomass, 4070 pumped-storage.
Non-synchronous (for renewable-share covariate): 4067 wind onshore, 1225 wind offshore, 4068 solar.
Total load: 410.
Output E:\NatureTriad_data\grid_ce\smard\de_gen_hourly_2019.parquet (wide, one col per source, MW)."""
import requests, json, os, time
import pandas as pd, numpy as np

OUT = r"E:\NatureTriad_data\grid_ce\smard"; os.makedirs(OUT, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (research; academic)"

SRC = {
    "nuclear":1224, "lignite":1223, "hardcoal":4069, "gas":4071, "hydro":1226,
    "biomass":4066, "pumped":4070,                      # synchronous/dispatchable
    "wind_on":4067, "wind_off":1225, "solar":4068,      # non-synchronous
    "load":410,
}
Y0, Y1 = 1546300800000, 1577836800000  # 2019-01-01 .. 2020-01-01 (ms, UTC)

def fetch_series(fid):
    idx = S.get(f"https://www.smard.de/app/chart_data/{fid}/DE/index_hour.json", timeout=60).json()
    weeks = [t for t in idx["timestamps"] if Y0-8*86400000 <= t < Y1]  # include the week straddling Jan 1
    frames = []
    for w in weeks:
        url = f"https://www.smard.de/app/chart_data/{fid}/DE/{fid}_DE_hour_{w}.json"
        for att in range(4):
            try:
                r = S.get(url, timeout=60)
                if r.status_code == 200:
                    ser = r.json().get("series", [])
                    frames.append(pd.DataFrame(ser, columns=["ts","val"]))
                    break
            except Exception:
                pass
            time.sleep(2)
        time.sleep(0.15)
    if not frames: return None
    df = pd.concat(frames, ignore_index=True).dropna(subset=["ts"]).drop_duplicates("ts")
    return df

wide = None
for name, fid in SRC.items():
    df = fetch_series(fid)
    if df is None:
        print(f"  {name} ({fid}): FAILED"); continue
    df = df.rename(columns={"val":name})
    print(f"  {name} ({fid}): {len(df)} hourly points, "
          f"non-null={df[name].notna().sum()}, median={np.nanmedian(df[name].values):.0f} MW")
    wide = df if wide is None else wide.merge(df, on="ts", how="outer")

wide = wide.sort_values("ts").reset_index(drop=True)
wide["t"] = pd.to_datetime(wide["ts"], unit="ms", utc=True)
# keep only 2019 (UTC)
wide = wide[(wide["ts"]>=Y0) & (wide["ts"]<Y1)].reset_index(drop=True)
wide.to_parquet(os.path.join(OUT, "de_gen_hourly_2019.parquet"))
print(f"\nSAVED {len(wide)} hourly rows, span {wide['t'].min()} .. {wide['t'].max()}")
print("cols:", [c for c in wide.columns if c not in ('ts','t')])
