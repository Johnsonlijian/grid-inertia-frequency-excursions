"""Pull AEMO causer-pays SCADA weekly zips, extract MAINLAND 4-second frequency deviation,
aggregate to 30-min periods with |df| upcrossing + occupation counts, and dump raw 4s for shape stats."""
import sys, os, io, zipfile, glob
import numpy as np, pandas as pd
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
BASE = "https://nemweb.com.au/Reports/Archive/Causer_Pays_Scada/"
RAW = r"E:\NatureTriad_data\grid_nem\raw_freq"
WORK = r"E:\NatureTriad_data\grid_nem\work"
os.makedirs(RAW, exist_ok=True)

def fetch(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout).read()

def parse_inner_csv(data_bytes):
    """Parse one causer-pays inner CSV (bytes), return DataFrame of MAINLAND rows: time, dev."""
    txt = data_bytes.decode("utf-8", errors="replace")
    rows = []
    for line in txt.splitlines():
        if not line.startswith("D,CAUSER_PAYS_SCADA,NETWORK"):
            continue
        parts = line.split(",")
        # D,CAUSER_PAYS_SCADA,NETWORK,1,"time",NETWORKID,FREQDEV,FI
        # note the quoted time contains a comma? No - "2025/08/31 23:30:03" has space not comma
        # fields: 0=D,1=CAUSER_PAYS_SCADA,2=NETWORK,3=1,4="time",5=NETWORKID,6=freqdev,7=fi
        try:
            t = parts[4].strip().strip('"')
            netid = parts[5].strip().strip('"')
            if netid != "MAINLAND":
                continue
            dev = float(parts[6])
            rows.append((t, dev))
        except Exception:
            continue
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["t", "dev"])
    return df

def process_week(week_url, week_tag):
    """Download weekly zip, iterate inner zips, extract MAINLAND freq, return concatenated df."""
    try:
        wb = fetch(week_url)
    except Exception as e:
        print(f"  FAIL download {week_tag}: {e}", flush=True)
        return None
    dfs = []
    with zipfile.ZipFile(io.BytesIO(wb)) as wz:
        for inner_name in wz.namelist():
            if not inner_name.lower().endswith(".zip"):
                continue
            try:
                ib = wz.read(inner_name)
                with zipfile.ZipFile(io.BytesIO(ib)) as iz:
                    for csvname in iz.namelist():
                        if csvname.upper().endswith(".CSV"):
                            d = parse_inner_csv(iz.read(csvname))
                            if d is not None:
                                dfs.append(d)
            except Exception as e:
                continue
    if not dfs:
        return None
    out = pd.concat(dfs, ignore_index=True)
    out["t"] = pd.to_datetime(out["t"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    out = out.dropna(subset=["t"]).drop_duplicates(subset="t").sort_values("t").reset_index(drop=True)
    return out

if __name__ == "__main__":
    weeks = sys.argv[1:]  # list of YYYYMMDD week tags
    for wtag in weeks:
        url = f"{BASE}PUBLIC_CAUSER_PAYS_SCADA_{wtag}.zip"
        outpath = os.path.join(RAW, f"mainland_freq_{wtag}.parquet")
        if os.path.exists(outpath):
            print(f"skip {wtag} (exists)", flush=True)
            continue
        df = process_week(url, wtag)
        if df is None or len(df) == 0:
            print(f"EMPTY {wtag}", flush=True)
            continue
        df.to_parquet(outpath, index=False)
        print(f"ok {wtag}: {len(df)} rows, {df['t'].min()} .. {df['t'].max()}", flush=True)
