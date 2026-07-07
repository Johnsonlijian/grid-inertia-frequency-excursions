"""Spot-check ONE load-bearing cell of the sigma-audit: Nordic occupation GLM at the
increment-sigma threshold k=2 (thr = 2 x 0.0177 = 0.0354 Hz), demand+month controlled,
day-clustered. Audit reported K*/Kmed = 0.69 -> a = 1.38 (a = (K*/Kmed)/(2/k^2)).
Rebuild occupation counts from raw Fingrid 177 + join K/demand from nordic_controlled."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

FG = r"W:\NatureTriad_incoming\fingrid"
E = r"E:\NatureTriad_data\grid_kramers"
fr = pd.read_csv(os.path.join(FG, "fingrid_177_frequency_2023-01-01_2025-05-31.csv"))
fr['t'] = pd.to_datetime(fr['startTime']).dt.tz_localize(None)
fr['dev'] = fr['value'] - 50.0
fr = fr.dropna(subset=['dev'])
sig_inc = (fr['dev'].diff()[fr['t'].diff() == pd.Timedelta('180s')].std())/np.sqrt(2)
print(f"Nordic increment sigma (exact-180s pairs): {sig_inc:.4f} Hz  (audit: 0.0177)")
THR = 2*0.0177
fr['bin'] = fr['t'].dt.floor('30min')
occ = fr.groupby('bin').agg(nsamp=('dev', 'size'), ex=('dev', lambda s: int((s.abs() > THR).sum()))).reset_index()

nc = pd.read_parquet(os.path.join(E, "nordic_controlled.parquet"))
nc['bin'] = pd.to_datetime(nc['bin']).dt.tz_localize(None)
m = occ.merge(nc[['bin', 'K', 'demand']], on='bin', how='inner').dropna()
m['month'] = m['bin'].dt.month.astype('category'); m['day'] = m['bin'].dt.floor('D')
m['K_z'] = (m['K']-m['K'].mean())/m['K'].std()
m['dem_z'] = (m['demand']-m['demand'].mean())/m['demand'].std()
grp = m['day'].astype('category').cat.codes.values
g = smf.glm("ex ~ K_z + dem_z + C(month)", data=m, family=sm.families.Poisson(),
            offset=np.log(np.maximum(m['nsamp'], 1))).fit(cov_type='cluster', cov_kwds={'groups': grp})
b = g.params['K_z']/m['K'].std(); z = g.params['K_z']/g.bse['K_z']
Kmed = m['K'].median(); KsKm = (-1/b)/Kmed if b < 0 else np.inf
print(f"N={len(m)} periods, events={m['ex'].sum()}, Kmed={Kmed:.1f}")
print(f"b_K={b:+.5f}  cluster-z={z:+.2f}  K*/Kmed={KsKm:.3f}  a=(K*/Kmed)/0.5={KsKm/0.5:.2f}")
print("audit claim: a_Nordic(increment,k=2)=1.38, z=-15.6, events=108,275")
