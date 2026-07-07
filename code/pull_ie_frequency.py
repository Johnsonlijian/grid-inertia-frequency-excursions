"""Pull Ireland 5-second system frequency 2023-01-01..2025-12-31 from the EirGrid Smart Grid
Dashboard API (keyless, probe-verified 2026-07-04). One request per day (multi-day spans return
empty). CRITICAL: backend cold-cache returns transient {"Rows":[]} - empties are RETRYABLE and
must be re-polled in later rounds (probe: day empty on attempts 1-3 over ~10 min, full on 4).
Checkpointed: safe to re-run, only fetches missing days. Polite: ~1 req/1.2 s single-threaded.
Output: E:\\NatureTriad_data\\grid_kramers_ie\\freq_raw\\YYYY-MM-DD.json.gz (~1.7 MB/day raw)."""
import requests, os, json, time, gzip, sys
import pandas as pd

BASE = r"E:\NatureTriad_data\grid_kramers_ie"
RAW = os.path.join(BASE, "freq_raw"); os.makedirs(RAW, exist_ok=True)
LOG = os.path.join(BASE, "freq_pull_log.txt")
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (research; academic use)"
MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

def log(msg):
    line = f"{pd.Timestamp.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh: fh.write(line + "\n")

def fetch_day(d):
    """Return list Rows or [] (retryable)."""
    ds = f"{d.day:02d}-{MON[d.month-1]}-{d.year}"
    url = ("https://www.smartgriddashboard.com/api/chart/?region=ALL&chartType=frequency"
           f"&dateRange=day&dateFrom={ds}+00%3A00&dateTo={ds}+23%3A59&areas=frequency")
    try:
        r = S.get(url, timeout=90)
        if r.status_code == 200:
            return r.json().get("Rows") or []
    except Exception as e:
        log(f"  ERR {d.date()} {type(e).__name__}")
    return []

def path(d): return os.path.join(RAW, f"{d:%Y-%m-%d}.json.gz")

days = list(pd.date_range("2023-01-01", "2025-12-31", freq="D"))
pending = [d for d in days if not (os.path.exists(path(d)) and os.path.getsize(path(d)) > 50_000)]
log(f"START total={len(days)} pending={len(pending)}")

for rnd in range(1, 7):                     # up to 6 rounds over the pending set
    if not pending: break
    log(f"ROUND {rnd}: {len(pending)} days to fetch")
    still = []
    for i, d in enumerate(pending):
        rows = fetch_day(d)
        if len(rows) >= 10_000:             # plausible full day (17,280 expected)
            with gzip.open(path(d), "wt", encoding="utf-8") as fh: json.dump(rows, fh)
            if i % 25 == 0: log(f"  ok {d.date()} rows={len(rows)} [{i+1}/{len(pending)}]")
        else:
            still.append(d)
        time.sleep(1.2)
    log(f"ROUND {rnd} done: got {len(pending)-len(still)}, still-empty {len(still)}")
    pending = still
    if pending: time.sleep(120)             # let the backend cache warm before re-poll

# summary manifest
got = sorted(f for f in os.listdir(RAW) if f.endswith(".json.gz"))
missing = [str(d.date()) for d in days if not (os.path.exists(path(d)) and os.path.getsize(path(d)) > 50_000)]
summary = {"total_days": len(days), "downloaded": len(got), "missing": missing}
json.dump(summary, open(os.path.join(BASE, "freq_pull_summary.json"), "w"), indent=1)
log(f"DONE downloaded={len(got)}/{len(days)} missing={len(missing)}")
if missing: log("MISSING: " + ",".join(missing[:40]) + ("..." if len(missing) > 40 else ""))
