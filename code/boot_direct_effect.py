"""Block-bootstrap (contiguous day blocks) 95% CI for the DIRECT-effect K* (full DCvol control).
Companion to a2_redux_dc_full.py; mirrors robust_reanalysis.py's CI method."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

DATA = r"E:\NatureTriad_data\grid_kramers"
d = pd.read_parquet(os.path.join(DATA, "periods_with_confounds.parquet"))
eac = pd.read_parquet(os.path.join(DATA, r"eac\dcvol_halfhourly_eac.parquet"))
d['start'] = pd.to_datetime(d['start']); eac['bin_utc'] = pd.to_datetime(eac['bin_utc'])
d = d.merge(eac[['bin_utc', 'DCvol_eac']], left_on='start', right_on='bin_utc', how='left')
d['DCfull'] = d['DCvol'].where(d['DCvol'].notna(), d['DCvol_eac'])
d = d.dropna(subset=['up_0.1', 'K', 'ND', 'wind', 'DCfull']); d = d[d['n'] > 1200].copy()
d['ups'] = d['up_0.1'].round().astype(int); d['expo'] = np.maximum(d['n']/3600., 1e-6)
d['month'] = d['start'].dt.month.astype('category'); d['day'] = d['start'].dt.floor('D')
for c in ['K', 'ND', 'wind', 'DCfull']:
    d[c+'_z'] = (d[c]-d[c].mean())/d[c].std()
days = np.array(sorted(d['day'].unique())); nd = len(days)
BLOCK = 7  # 7-day contiguous blocks
rng = np.random.default_rng(42)
bs = []
for rep in range(200):
    starts = rng.integers(0, nd-BLOCK, size=nd//BLOCK + 1)
    sel = np.concatenate([np.arange(s, s+BLOCK) for s in starts])[:nd]
    pick = pd.Index(days[sel])
    db = pd.concat([d[d['day'] == dy] for dy in pick], ignore_index=True)
    try:
        g = smf.glm("ups ~ K_z + ND_z + wind_z + DCfull_z + C(month)", data=db,
                    family=sm.families.Poisson(), offset=np.log(db['expo'])).fit()
        b = g.params['K_z']/db['K'].std()
        if b < 0: bs.append(-1/b)
    except Exception: pass
    if (rep+1) % 50 == 0: print(f"rep {rep+1}: n_ok={len(bs)}")
bs = np.array(bs)
print(f"\ndirect-effect K* block-bootstrap ({len(bs)}/200 reps with b<0):")
print(f"  median={np.median(bs):.0f}  95% CI=[{np.percentile(bs,2.5):.0f}, {np.percentile(bs,97.5):.0f}]")
print(f"  frac reps b_K>=0 (sign-unstable): {(200-len(bs))/200:.3f}")
