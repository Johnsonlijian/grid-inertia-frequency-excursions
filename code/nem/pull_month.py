"""Pull one MMSDM month for NEM: FPP region frequency (MAINLAND regions), DISPATCH_UNIT_SCADA (inertia proxy),
DISPATCHREGIONSUM (demand). Writes per-month parquet artifacts. Streams big CSVs to avoid RAM blowup."""
import sys, os, io, zipfile, csv
import numpy as np, pandas as pd
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
ROOT = r"E:\NatureTriad_data\grid_nem"
WORK = os.path.join(ROOT, "work")
DUID_CLASS = os.path.join(ROOT, "duid_classification.csv")

MAINLAND_REGIONS = {"NSW1", "QLD1", "VIC1", "SA1"}  # electrically connected mainland synchronous area

def url_for(year, month, table):
    mm = f"{month:02d}"
    base = (f"https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{year}/"
            f"MMSDM_{year}_{mm}/MMSDM_Historical_Data_SQLLoader/DATA/")
    fname = f"PUBLIC_ARCHIVE%23{table}%23FILE01%23{year}{mm}010000.zip"
    return base + fname

import subprocess, time
def download(url, dest, timeout=1200):
    # Use curl (proven reliable for nemweb %23-encoded paths); retry on failure.
    last = None
    for attempt in range(4):
        try:
            r = subprocess.run(
                ["curl", "-s", "-A", UA, "--max-time", str(timeout),
                 "-o", dest, "-w", "%{http_code}", url],
                capture_output=True, text=True, timeout=timeout + 60)
            code = (r.stdout or "").strip()
            if code == "200" and os.path.exists(dest) and os.path.getsize(dest) > 1000:
                return dest
            last = f"http={code} size={os.path.getsize(dest) if os.path.exists(dest) else 0}"
        except Exception as e:
            last = str(e)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed after retries: {url} ({last})")

def open_inner_csv(zippath):
    z = zipfile.ZipFile(zippath)
    name = [n for n in z.namelist() if n.upper().endswith(".CSV")][0]
    return z.open(name), z

# ---------- FREQUENCY ----------
def process_freq(year, month):
    mm = f"{month:02d}"
    out = os.path.join(WORK, f"freq30_{year}{mm}.parquet")
    if os.path.exists(out):
        print(f"  freq {year}{mm} exists", flush=True); return out
    zpath = os.path.join(WORK, f"fpp_{year}{mm}.zip")
    if not os.path.exists(zpath):
        download(url_for(year, month, "FPP_REGION_FREQ_MEASURE"), zpath)
    fh, z = open_inner_csv(zpath)
    # We want, per MAINLAND region, 4s dev. Then aggregate mainland = mean of regions per timestamp.
    # Streaming: accumulate per (region, timestamp) dev. To bound memory, aggregate to 30-min on the fly
    # via a dict keyed by (period, region) storing running stats + threshold-crossing counts.
    # Simpler & robust: use NSW1 as mainland reference (all mainland regions ~identical freq).
    # Collect NSW1 4s series into arrays month-wide (approx 650k rows) -> fine in RAM.
    ts = []; dev = []
    reader = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
    for line in reader:
        if not line.startswith("D,FPP,REGION_FREQ_MEASURE"):
            continue
        p = line.rstrip("\n").split(",")
        # 0 D,1 FPP,2 REGION_FREQ_MEASURE,3 1,4 INTERVAL,5 MEASURE_DT,6 REGIONID,7 VER,8 DEV,9 QF,10 FM,11 FLAG
        if p[6] != "NSW1":
            continue
        try:
            ts.append(p[5].strip().strip('"'))
            dev.append(float(p[8]))
        except Exception:
            continue
    z.close()
    df = pd.DataFrame({"t": ts, "dev": dev})
    df["t"] = pd.to_datetime(df["t"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["t"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    # keep only rows within this calendar month (drop boundary overlap)
    df = df[(df["t"].dt.year == year) & (df["t"].dt.month == month)].copy()
    # save raw 4s for shape stats (compact float32)
    raw_out = os.path.join(WORK, f"freq4s_{year}{mm}.parquet")
    df.assign(dev=df["dev"].astype("float32")).to_parquet(raw_out, index=False)
    # 30-min period aggregation: |dev| upcrossing counts + occupation counts + exposure n
    df["absdev"] = df["dev"].abs()
    df["p30"] = df["t"].dt.floor("30min")
    thresholds = [0.05, 0.1, 0.15, 0.2]  # Hz (mainland op band ~ +/-0.15 normal)
    recs = []
    for p30, g in df.groupby("p30"):
        a = g["absdev"].values
        n = len(a)
        rec = {"start": p30, "n_samp": n}
        # occupation counts (# samples above threshold)
        for thr in thresholds:
            rec[f"occ_{thr}"] = int((a > thr).sum())
        # upcrossing counts (# times |dev| crosses threshold upward)
        for thr in thresholds:
            above = a > thr
            up = int(np.sum((~above[:-1]) & (above[1:]))) if n > 1 else 0
            rec[f"up_{thr}"] = up
        recs.append(rec)
    per = pd.DataFrame(recs)
    per.to_parquet(out, index=False)
    print(f"  freq {year}{mm}: 4s={len(df)}, periods={len(per)}", flush=True)
    return out

# ---------- INERTIA PROXY (DISPATCH_UNIT_SCADA) ----------
def process_inertia(year, month):
    mm = f"{month:02d}"
    out = os.path.join(WORK, f"inertia5_{year}{mm}.parquet")
    if os.path.exists(out):
        print(f"  inertia {year}{mm} exists", flush=True); return out
    cls = pd.read_csv(DUID_CLASS)
    cls["DUID"] = cls["DUID"].astype(str).str.upper()
    Hmap = dict(zip(cls["DUID"], cls["H_weight"]))
    syncset = set(cls.loc[cls["sync_class"] == "sync", "DUID"])
    zpath = os.path.join(WORK, f"unitscada_{year}{mm}.zip")
    if not os.path.exists(zpath):
        download(url_for(year, month, "DISPATCH_UNIT_SCADA"), zpath)
    fh, z = open_inner_csv(zpath)
    reader = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
    # accumulate per interval: sync_gen_MW, inertia_proxy (sum H*MW), sync_online_count
    from collections import defaultdict
    sg = defaultdict(float); ip = defaultdict(float); cnt = defaultdict(int)
    for line in reader:
        if not line.startswith("D,DISPATCH,UNIT_SCADA"):
            continue
        p = line.rstrip("\n").split(",")
        # header: SETTLEMENTDATE,DUID,SCADAVALUE,LASTCHANGED (positions may include I meta) -> 4..
        # D,DISPATCH,UNIT_SCADA,1,"SETTLEMENTDATE",DUID,SCADAVALUE,"LASTCHANGED"
        try:
            t = p[4].strip().strip('"')
            duid = p[5].strip().strip('"').upper()
            val = float(p[6])
        except Exception:
            continue
        if duid in syncset and val > 1.0:  # generating (>1MW) synchronous unit online
            sg[t] += val
            ip[t] += Hmap.get(duid, 3.0) * val
            cnt[t] += 1
    z.close()
    rows = [{"t": t, "sync_gen": sg[t], "inertia_proxy": ip[t], "sync_online": cnt[t]} for t in sg]
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    df = df[(df["t"].dt.year == year) & (df["t"].dt.month == month)].copy()
    df.to_parquet(out, index=False)
    print(f"  inertia {year}{mm}: intervals={len(df)}", flush=True)
    return out

# ---------- DEMAND (DISPATCHREGIONSUM) ----------
def process_demand(year, month):
    mm = f"{month:02d}"
    out = os.path.join(WORK, f"demand5_{year}{mm}.parquet")
    if os.path.exists(out):
        print(f"  demand {year}{mm} exists", flush=True); return out
    zpath = os.path.join(WORK, f"regionsum_{year}{mm}.zip")
    if not os.path.exists(zpath):
        download(url_for(year, month, "DISPATCHREGIONSUM"), zpath)
    fh, z = open_inner_csv(zpath)
    reader = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
    # find header to locate TOTALDEMAND column index (varies). Parse I line.
    hdr = None
    from collections import defaultdict
    tot = defaultdict(float)
    idx_date = idx_region = idx_td = None
    for line in reader:
        if line.startswith("I,DISPATCH,REGIONSUM"):
            cols = line.rstrip("\n").split(",")
            hdr = cols
            idx_date = cols.index("SETTLEMENTDATE")
            idx_region = cols.index("REGIONID")
            idx_td = cols.index("TOTALDEMAND")
            idx_interv = cols.index("INTERVENTION")
            continue
        if not line.startswith("D,DISPATCH,REGIONSUM"):
            continue
        if idx_td is None:
            continue
        p = line.rstrip("\n").split(",")
        try:
            region = p[idx_region].strip().strip('"')
            if region not in MAINLAND_REGIONS:
                continue
            interv = p[idx_interv].strip().strip('"')
            if interv != "0":  # non-intervention run only, avoid double-count
                continue
            t = p[idx_date].strip().strip('"')
            td = float(p[idx_td])
        except Exception:
            continue
        tot[(t, region)] = td  # keep last per (interval,region); dedup
    z.close()
    # sum mainland regions per interval
    from collections import defaultdict as dd2
    agg = dd2(float)
    for (t, region), td in tot.items():
        agg[t] += td
    rows = [{"t": t, "mainland_demand": v} for t, v in agg.items()]
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    df = df[(df["t"].dt.year == year) & (df["t"].dt.month == month)].copy()
    df.to_parquet(out, index=False)
    print(f"  demand {year}{mm}: intervals={len(df)}", flush=True)
    return out

def cleanup_zip(*names):
    for n in names:
        try: os.remove(n)
        except Exception: pass

if __name__ == "__main__":
    # args: year month [month2 ...]
    year = int(sys.argv[1])
    months = [int(x) for x in sys.argv[2:]]
    for m in months:
        print(f"=== {year}-{m:02d} ===", flush=True)
        try:
            process_freq(year, m)
            process_inertia(year, m)
            process_demand(year, m)
            # delete big zips to save disk
            mm = f"{m:02d}"
            cleanup_zip(os.path.join(WORK, f"fpp_{year}{mm}.zip"),
                        os.path.join(WORK, f"unitscada_{year}{mm}.zip"),
                        os.path.join(WORK, f"regionsum_{year}{mm}.zip"))
        except Exception as e:
            print(f"  ERROR {year}-{m:02d}: {e}", flush=True)
    print("DONE", flush=True)
