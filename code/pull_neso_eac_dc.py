"""Pull NESO EAC auction results (DC/DR/DM cleared volumes) FY2023-FY2026 and rebuild the
half-hourly DCvol series 2023-2025. Fixes the A2 gap: legacy DC series ends 2023-11-02
(migration to EAC platform); EAC starts 2023-11-02T23:00 UTC with zero gap (probe-verified).
No key needed (NESO Open Data Licence). ~7 MB total."""
import requests, os, io, pandas as pd, numpy as np

OUT = r"E:\NatureTriad_data\grid_kramers\eac"
os.makedirs(OUT, exist_ok=True)
DUMPS = {  # resource_id -> label   (probe-verified 2026-07-04)
    "be5c6b0d-a335-4859-93f2-389585b4e9a1": "eac_summary_FY2023",
    "ab130833-3ce4-4361-90fb-69fa3cf30f15": "eac_summary_FY2024",
    "be55ee51-b79e-47da-b71e-a0f8865d9d66": "eac_summary_FY2025",
    "596f29ac-0387-4ba4-a6d3-95c243140707": "eac_summary_FY2026_live",
}
frames = []
for rid, label in DUMPS.items():
    url = f"https://api.neso.energy/datastore/dump/{rid}?format=csv"
    r = requests.get(url, timeout=180); r.raise_for_status()
    p = os.path.join(OUT, label + ".csv")
    open(p, "wb").write(r.content)
    d = pd.read_csv(io.BytesIO(r.content))
    d["src"] = label
    frames.append(d)
    print(f"{label}: {len(d)} rows, {len(r.content)} bytes -> {p}")

allr = pd.concat(frames, ignore_index=True)
# normalise column names (dump may include _id)
allr.columns = [c.strip() for c in allr.columns]
dc = allr[allr["auctionProduct"].isin(["DCH", "DCL"])].copy()
dc["deliveryStart"] = pd.to_datetime(dc["deliveryStart"])
dc["deliveryEnd"] = pd.to_datetime(dc["deliveryEnd"])
dc["clearedVolume"] = pd.to_numeric(dc["clearedVolume"], errors="coerce")
print(f"\nDC rows: {len(dc)}  span {dc['deliveryStart'].min()} -> {dc['deliveryEnd'].max()}")

# expand each 4-h EFA block into 30-min UTC settlement periods
rows = []
for _, r_ in dc.iterrows():
    idx = pd.date_range(r_["deliveryStart"], r_["deliveryEnd"], freq="30min", inclusive="left")
    for t in idx:
        rows.append((t, r_["auctionProduct"], r_["clearedVolume"]))
hh = pd.DataFrame(rows, columns=["bin_utc", "product", "MW"])
piv = hh.pivot_table(index="bin_utc", columns="product", values="MW", aggfunc="sum").fillna(0.0)
piv["DCvol_eac"] = piv.get("DCH", 0.0) + piv.get("DCL", 0.0)
piv = piv.reset_index()
outp = os.path.join(OUT, "dcvol_halfhourly_eac.parquet")
piv.to_parquet(outp)
print(f"half-hourly EAC DCvol: {len(piv)} periods -> {outp}")
print(piv.head(3).to_string(), "\n...\n", piv.tail(3).to_string())

# seam check vs legacy dc_summary.csv
leg = pd.read_csv(r"E:\NatureTriad_data\grid_kramers\dc_summary.csv")
print(f"\nlegacy dc_summary: {len(leg)} rows, EFA Date max = {leg['EFA Date'].max()}")
print("EAC first bin:", piv["bin_utc"].min(), " (expect 2023-11-02 23:00 UTC, zero gap)")
