"""
Nordic dose-response robustness with ENTSO-E confounder controls (Limitation iii closer).

The paper's Nordic GLM controls demand with a Finnish-consumption proxy (~1/5 of Nordic load).
Reviewers can ask: is the inertia effect just (i) total demand seasonality, (ii) wind/solar
volatility, or (iii) price/market-coupling? ENTSO-E (2023-01..2025-05) gives, for the Nordic
SYNCHRONOUS area (FI + SE1-4 + NO1-5 + DK2 ; DK1 is Continental Europe, the Baltics were on
IPS/UPS until Feb-2025 -> both excluded), hourly total load, wind, solar, VRE share, day-ahead
price and cross-border interchange. We re-fit the SAME Poisson escape model adding these controls,
on a common hourly table, day-clustered SE. Decisive: does b_K stay significantly negative?
"""
from pathlib import Path

import pandas as pd, numpy as np
import statsmodels.api as sm, statsmodels.formula.api as smf

NORDIC = ['FI','SE1','SE2','SE3','SE4','NO1','NO2','NO3','NO4','NO5','DK2']  # synchronous area
ROOT = Path(__file__).resolve().parents[1]
ENT = ROOT / "data_derived" / "entsoe" / "entsoe_area_hourly_controls_2023-01-01_2025-05-31.csv"
NORD = ROOT / "data_derived" / "nordic_controlled.parquet"
OUT = ROOT / "data_derived" / "entsoe" / "nordic_entsoe_merged.parquet"
THR = [0.05, 0.10]

# ---- 1. Nordic excursion/inertia table -> guarantee hourly ----
m = pd.read_parquet(NORD)
m['bin'] = pd.to_datetime(m['bin'], utc=True)
m['hour'] = m['bin'].dt.floor('h')
agg = {'n':'sum','K':'mean','demand':'mean'}
for t in THR: agg[f'ex_{t}'] = 'sum'
h = m.groupby('hour').agg(agg).reset_index()
print(f"Nordic hourly table: {len(h)} hours, K {h['K'].min():.0f}-{h['K'].max():.0f} (med {h['K'].median():.0f})")

# ---- 2. ENTSO-E Nordic-synchronous hourly aggregates ----
e = pd.read_csv(ENT, usecols=['area','hour_utc','load_mw','day_ahead_price_eur_mwh',
       'total_generation_mw','wind_mw','solar_mw','vre_mw','interchange_abs_mw'])
e = e[e['area'].isin(NORDIC)].copy()
e['hour'] = pd.to_datetime(e['hour_utc'], utc=True)
def wmean(x, w):  # load-weighted price
    w = w.reindex(x.index); ok = x.notna() & w.notna() & (w>0)
    return np.average(x[ok], weights=w[ok]) if ok.any() else np.nan
g = e.groupby('hour')
ent = pd.DataFrame({
    'nordic_load':  g['load_mw'].sum(min_count=1),
    'nordic_gen':   g['total_generation_mw'].sum(min_count=1),
    'nordic_wind':  g['wind_mw'].sum(min_count=1),
    'nordic_solar': g['solar_mw'].sum(min_count=1),
    'nordic_vre':   g['vre_mw'].sum(min_count=1),
    'nordic_interchange': g['interchange_abs_mw'].sum(min_count=1),
}).reset_index()
ent['nordic_vre_share'] = ent['nordic_vre']/ent['nordic_gen']
# load-weighted mean price per hour
pr = e.groupby('hour').apply(lambda df: wmean(df['day_ahead_price_eur_mwh'], df['load_mw'])).rename('nordic_price')
ent = ent.merge(pr.reset_index(), on='hour')
print(f"ENTSO-E Nordic hourly: {len(ent)} hours; load {ent['nordic_load'].mean():.0f} MW mean, "
      f"VRE share {ent['nordic_vre_share'].mean():.2f} mean")

# ---- 3. merge ----
d = h.merge(ent, on='hour', how='inner').dropna(subset=['K','nordic_load','nordic_wind','nordic_solar','nordic_vre_share','nordic_price'])
d['day'] = d['hour'].dt.floor('D')
d['month'] = d['hour'].dt.month.astype('category')
corr = d[['demand','nordic_load']].corr().iloc[0,1]
print(f"Merged: {len(d)} hours. corr(Finnish-proxy demand, total-Nordic load) = {corr:.3f}  "
      f"(total/proxy ratio ~ {d['nordic_load'].mean()/d['demand'].mean():.1f}x)")
print(f"Interchange non-missing on merged: {d['nordic_interchange'].notna().mean():.2f}")

# ---- 4. GLM: b_K across control ladders, day-clustered ----
def zc(s): return (s - s.mean())/s.std()
for c in ['K','demand','nordic_load','nordic_wind','nordic_solar','nordic_vre_share','nordic_price','nordic_interchange']:
    d[c+'_z'] = zc(d[c])
Ksd = d['K'].std()

def run(dd, formula, lab, thr):
    dd = dd.copy(); dd['ex'] = dd[f'ex_{thr}'].astype(int)
    g = smf.glm(formula, data=dd, family=sm.families.Poisson(), offset=np.log(dd['n'])
                ).fit(cov_type='cluster', cov_kwds={'groups': dd['day']})
    bK = g.params['K_z']/Ksd; z = g.params['K_z']/g.bse['K_z']
    Ks = -1/bK if bK<0 else np.nan
    flag = 'NEG(survives)' if (bK<0 and z<-3) else ('neg-weak' if bK<0 else 'POS/flip')
    print(f"    [{lab:34s}] b_K={bK:+.5f}/GWs  z={z:+6.1f}  K*={Ks:7.0f}  {flag}")
    return bK, z, Ks

LADDER = [
    ("ex ~ K_z",                                                             "K only (raw)"),
    ("ex ~ K_z + demand_z + C(month)",                                       "paper baseline (Finnish demand)"),
    ("ex ~ K_z + nordic_load_z + C(month)",                                  "TOTAL Nordic load"),
    ("ex ~ K_z + nordic_load_z + nordic_wind_z + nordic_solar_z + nordic_vre_share_z + C(month)", "+ wind + solar + VRE share"),
    ("ex ~ K_z + nordic_load_z + nordic_wind_z + nordic_solar_z + nordic_vre_share_z + nordic_price_z + nordic_interchange_z + C(month)", "+ price + interchange (FULL)"),
]
res = {}
for thr in THR:
    print(f"\n|df|>{thr} Hz  (Nordic, {len(d)} hours, day-clustered):")
    res[thr] = {lab: run(d, f, lab, thr) for f, lab in LADDER}

# ---- 5. placebo: shuffle K within day should kill the effect ----
print("\nPlacebo (K shuffled within day, full controls, |df|>0.05):")
dp = d.copy()
rng = np.random.default_rng(0)
dp['K_z'] = dp.groupby('day')['K_z'].transform(lambda s: rng.permutation(s.values))
run(dp, LADDER[-1][0], "K-shuffled placebo", 0.05)

OUT.parent.mkdir(parents=True, exist_ok=True)
d.to_parquet(OUT)
print(f"\nSaved {OUT.relative_to(ROOT)}")
