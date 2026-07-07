r"""Pull Continental-Europe/Germany 1-Hz frequency from OSF node m43tg (Data/Continental Europe
Germany year mm germany_YYYY_MM.csv.zip). Format 1-Hz, index=timestamp, col Frequency = mHz
deviation from 50 Hz (dev_Hz = Frequency/1000). Primary = full 2019; robustness = 2020 Q1."""
import requests, os, time, json
OUT=r"E:\NatureTriad_data\grid_ce\raw"; os.makedirs(OUT, exist_ok=True)
LOG=r"E:\NatureTriad_data\grid_ce\pull_log.txt"
links=json.load(open("dl_links.json"))
# primary: all 2019 ; robustness: 2020 01-03
want=[k for k in links if k.startswith("germany_2019_")] + ["germany_2020_01.csv.zip","germany_2020_02.csv.zip","germany_2020_03.csv.zip"]
S=requests.Session(); S.headers["User-Agent"]="Mozilla/5.0 (research; academic)"
def log(m):
    line=f"{time.strftime('%H:%M:%S')} {m}"
    print(line,flush=True)
    open(LOG,"a").write(line+"\n")
log(f"START want={len(want)}")
for name in want:
    dst=os.path.join(OUT,name)
    if os.path.exists(dst) and os.path.getsize(dst)>1_000_000:
        log(f"skip {name} ({os.path.getsize(dst)//1024} KB)"); continue
    for attempt in range(4):
        try:
            r=S.get(links[name],timeout=180)
            if r.status_code==200 and len(r.content)>1_000_000:
                open(dst,"wb").write(r.content)
                log(f"ok {name} {len(r.content)//1024} KB"); break
            else:
                log(f"  retry {name} status={r.status_code} len={len(r.content)}")
        except Exception as e:
            log(f"  err {name} {type(e).__name__}")
        time.sleep(3)
    time.sleep(1)
got=[f for f in os.listdir(OUT) if f.endswith(".csv.zip")]
log(f"DONE got={len(got)}/{len(want)}")
