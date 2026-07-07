"""Pull the SMALL Ireland datasets (dose + covariates) + SMARD DE bonus:
1) EirGrid System-Data-Qtr-Hourly xlsx (15-min SNSP fraction + demand + wind, official) 2022-2026
2) SGD API monthly: SNSP 30-min, demand 15-min, wind 15-min, 2023-01..2025-12
3) SMARD DE hourly load 2023-2025 (4th-grid future option, ~0.7 MB)
All keyless. Total ~60 MB. Endpoints probe-verified 2026-07-04."""
import requests, os, json, time, gzip, calendar
import pandas as pd

BASE = r"E:\NatureTriad_data\grid_kramers_ie"
os.makedirs(os.path.join(BASE, "xlsx"), exist_ok=True)
os.makedirs(os.path.join(BASE, "api_small"), exist_ok=True)
os.makedirs(os.path.join(BASE, "smard_de"), exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (research; academic use)"

# ---- 1) EirGrid xlsx ----
XLSX = ["System-Data-Qtr-Hourly-2022-2023.xlsx", "System-Data-Qtr-Hourly-2024.xlsx",
        "System-Data-Qtr-Hourly-2025-V5.xlsx", "System-Data-Qtr-Hourly-2026-V5.xlsx"]
for f in XLSX:
    p = os.path.join(BASE, "xlsx", f)
    if os.path.exists(p) and os.path.getsize(p) > 1e6:
        print("skip (have)", f); continue
    r = S.get("https://cms.eirgrid.ie/sites/default/files/publications/" + f, timeout=300)
    r.raise_for_status(); open(p, "wb").write(r.content)
    print(f, len(r.content), "bytes"); time.sleep(2)

# ---- 2) SGD API monthly (SNSP/demand/wind) ----
def sgd(chartType, areas, d0, d1, dr="month"):
    url = ("https://www.smartgriddashboard.com/api/chart/?region=ALL"
           f"&chartType={chartType}&dateRange={dr}&dateFrom={d0}&dateTo={d1}&areas={areas}")
    for att in range(5):
        try:
            r = S.get(url, timeout=120)
            if r.status_code == 200:
                j = r.json()
                if j.get("Rows"):
                    return j["Rows"]
        except Exception as e:
            print("  err", e)
        time.sleep(60 if att else 5)   # cold-cache retry (probe-verified behaviour)
    return []

MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
for ct, area, tag in [("snsp","SnspAll","snsp"), ("demand","demandactual","demand"), ("wind","windactual","wind")]:
    allrows = []
    for y in (2023, 2024, 2025):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            d0 = f"01-{MON[m-1]}-{y}+00%3A00"; d1 = f"{last:02d}-{MON[m-1]}-{y}+23%3A59"
            rows = sgd(ct, area, d0, d1)
            allrows += rows
            print(f"{tag} {y}-{m:02d}: {len(rows)} rows (cum {len(allrows)})")
            time.sleep(1.5)
    p = os.path.join(BASE, "api_small", f"ie_{tag}_2023_2025.json.gz")
    with gzip.open(p, "wt", encoding="utf-8") as fh: json.dump(allrows, fh)
    print("->", p)

# ---- 3) SMARD DE hourly load ----
idx = S.get("https://www.smard.de/app/chart_data/410/DE/index_hour.json", timeout=60).json()["timestamps"]
t0 = pd.Timestamp("2022-12-26").value // 10**6; t1 = pd.Timestamp("2026-01-05").value // 10**6
want = [t for t in idx if t0 <= t <= t1]
series = []
for t in want:
    r = S.get(f"https://www.smard.de/app/chart_data/410/DE/410_DE_hour_{t}.json", timeout=60)
    if r.status_code == 200:
        series += [x for x in r.json().get("series", []) if x[1] is not None]
    time.sleep(0.3)
de = pd.DataFrame(series, columns=["epoch_ms", "load_MW"]).drop_duplicates("epoch_ms")
de["utc"] = pd.to_datetime(de["epoch_ms"], unit="ms")
de.to_parquet(os.path.join(BASE, "smard_de", "de_load_hourly_2023_2025.parquet"))
print(f"SMARD DE: {len(de)} hourly rows -> smard_de/de_load_hourly_2023_2025.parquet")
print("ALL SMALL PULLS DONE")
