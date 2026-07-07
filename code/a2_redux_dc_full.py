"""A2-redux: DC identification with FULL-coverage DCvol (legacy 2023 + EAC 2023-11->2025).
The original A2 was REFUTED-by-design (DCvol aliased with era). EAC pull removes the alias.
Construction is seam-consistent: both legacy and EAC DCvol = DCH+DCL cleared MW per 4h EFA block."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf

DATA = r"E:\NatureTriad_data\grid_kramers"
d = pd.read_parquet(os.path.join(DATA, "periods_with_confounds.parquet"))
eac = pd.read_parquet(os.path.join(DATA, r"eac\dcvol_halfhourly_eac.parquet"))

d['start'] = pd.to_datetime(d['start'])
eac['bin_utc'] = pd.to_datetime(eac['bin_utc'])
d = d.merge(eac[['bin_utc', 'DCvol_eac']], left_on='start', right_on='bin_utc', how='left')

# unified series: legacy where present (2023 era), EAC afterwards
d['DCfull'] = d['DCvol'].where(d['DCvol'].notna(), d['DCvol_eac'])
d['year'] = d['start'].dt.year
cov = d.groupby('year')['DCfull'].agg(nonnull=lambda s: s.notna().sum(), total='size',
                                      med='median', std='std', iqr=lambda s: s.quantile(.75)-s.quantile(.25),
                                      nuniq='nunique')
print("=== DCfull coverage & variation by year ===")
print(cov.to_string())
print(f"TOTAL coverage: {d['DCfull'].notna().sum()}/{len(d)}")
print(f"seam scale: legacy(2023) median={d.loc[d['year']==2023,'DCvol'].median():.0f} MW | "
      f"EAC(2024) median={d.loc[d['year']==2024,'DCvol_eac'].median():.0f} MW | "
      f"EAC(2025) median={d.loc[d['year']==2025,'DCvol_eac'].median():.0f} MW")

d = d.dropna(subset=['up_0.1', 'K', 'ND', 'wind', 'DCfull']).copy()
d = d[d['n'] > 1200]
d['ups'] = d['up_0.1'].round().astype(int)
d['expo'] = np.maximum(d['n']/3600., 1e-6)
d['month'] = d['start'].dt.month.astype('category')
d['day'] = d['start'].dt.floor('D')
for c in ['K', 'ND', 'wind', 'DCfull']:
    d[c+'_z'] = (d[c]-d[c].mean())/d[c].std()
Ksd = d['K'].std()

def fit(formula, data, label):
    data = data.copy()
    if 'month' in data.columns and hasattr(data['month'], 'cat'):
        data['month'] = data['month'].cat.remove_unused_categories()
    grp = data['day'].astype('category').cat.codes.values
    g = smf.glm(formula, data=data, family=sm.families.Poisson(), offset=np.log(data['expo'])
                ).fit(cov_type='cluster', cov_kwds={'groups': grp})
    ksd = data['K'].std()
    b = g.params.get('K_z', np.nan)/ksd
    z = g.params.get('K_z', np.nan)/g.bse.get('K_z', np.nan)
    ks = -1/b if b < 0 else np.inf
    print(f"  {label:44s} b_K={b:+.5f} z={z:+.2f} K*={ks:6.0f}  N={len(data)}")
    return g

print("\n=== 1) headline refit: total vs direct effect ===")
fit("ups ~ K_z + ND_z + wind_z + C(month)", d, "NO DC control (total effect)")
fit("ups ~ K_z + ND_z + wind_z + DCfull_z + C(month)", d, "full-coverage DCfull (direct effect)")
# reference: old fillna(0) result b_K=-0.0031 z=-3.6; DC is plausibly a MEDIATOR (procured
# against anticipated risk), so 'with DC' = direct effect, 'without' = total effect.

print("\n=== 2) within-era (2024-25) DC stratification -- the identification test ===")
e = d[d['year'] >= 2024].copy()
print(f"2024-25: N={len(e)}, DCfull std={e['DCfull'].std():.0f} MW, IQR={e['DCfull'].quantile(.75)-e['DCfull'].quantile(.25):.0f}, "
      f"nuniq={e['DCfull'].nunique()}, range=[{e['DCfull'].min():.0f},{e['DCfull'].max():.0f}]")
# secular growth makes raw-DC tertiles ~time blocks (collinear with month FE -> singular).
# identification uses WITHIN year-month DC variation: demean DC by year-month.
d['ym'] = d['start'].dt.to_period('M')
d['DCwm'] = d['DCfull'] - d.groupby('ym')['DCfull'].transform('mean')
d['DCwm_z'] = d['DCwm']/d['DCwm'].std()
e = d[d['year'] >= 2024].copy()
print(f"within-month DC variation (2024-25): std={e['DCwm'].std():.0f} MW, IQR={e['DCwm'].quantile(.75)-e['DCwm'].quantile(.25):.0f}")
e['tert'] = pd.qcut(e['DCwm'], 3, labels=['low', 'mid', 'high'], duplicates='drop')
for t in ['low', 'mid', 'high']:
    sub = e[e['tert'] == t].copy()
    if len(sub) > 500:
        sub['month'] = sub['month'].cat.remove_unused_categories()
        print(f"  [DCwm-{t}] within-month DC med={sub['DCwm'].median():+.0f} MW rel. month mean")
        try:
            fit("ups ~ K_z + ND_z + wind_z + C(month)", sub, f"2024-25 DCwm-{t} tertile")
        except Exception as ex:
            print(f"    (month-FE singular -> refit without month FE)")
            fit("ups ~ K_z + ND_z + wind_z", sub, f"2024-25 DCwm-{t} tertile (no month FE)")

print("\n=== 3) K x DC interaction (within-month DC variation) ===")
e['month'] = e['month'].cat.remove_unused_categories()
grp = e['day'].astype('category').cat.codes.values
g = smf.glm("ups ~ K_z*DCwm_z + ND_z + wind_z + C(month)", data=e,
            family=sm.families.Poisson(), offset=np.log(e['expo'])
            ).fit(cov_type='cluster', cov_kwds={'groups': grp})
print(f"  2024-25 only : K_z:DCwm_z = {g.params['K_z:DCwm_z']:+.4f}  z={g.params['K_z:DCwm_z']/g.bse['K_z:DCwm_z']:+.2f}"
      f"   (DCwm main: {g.params['DCwm_z']:+.4f} z={g.params['DCwm_z']/g.bse['DCwm_z']:+.2f})")
grp = d['day'].astype('category').cat.codes.values
g2 = smf.glm("ups ~ K_z*DCwm_z + ND_z + wind_z + C(month) + C(year)", data=d,
             family=sm.families.Poisson(), offset=np.log(d['expo'])
             ).fit(cov_type='cluster', cov_kwds={'groups': grp})
print(f"  full + C(year): K_z:DCwm_z = {g2.params['K_z:DCwm_z']:+.4f}  z={g2.params['K_z:DCwm_z']/g2.bse['K_z:DCwm_z']:+.2f}"
      f"   (DCwm main: {g2.params['DCwm_z']:+.4f} z={g2.params['DCwm_z']/g2.bse['DCwm_z']:+.2f})")

print("\n=== 4) does DC explain the era reversal? (naive K slope with/without DC, year-controlled) ===")
fit("ups ~ K_z + C(year)", d, "naive + year FE (no DC)")
fit("ups ~ K_z + DCfull_z + C(year)", d, "naive + year FE + DCfull")
fit("ups ~ K_z + DCfull_z", d, "naive + DCfull only (no year)")
# year coefficient magnitude with vs without DC
for lbl, f in [("no DC", "ups ~ K_z + C(year)"), ("with DC", "ups ~ K_z + DCfull_z + C(year)")]:
    m = smf.glm(f, data=d, family=sm.families.Poisson(), offset=np.log(d['expo'])
                ).fit(cov_type='cluster', cov_kwds={'groups': grp})
    ys = {k: f"{v:+.3f}" for k, v in m.params.items() if 'year' in k}
    print(f"  year FEs ({lbl}): {ys}")

print("\n=== 5) per-era naive slopes with DCfull control ===")
for yr, sub in [(2023, d[d['year'] == 2023]), ('2024-25', e)]:
    fit("ups ~ K_z + ND_z + wind_z + DCfull_z + C(month)", sub, f"{yr} controlled w/ DCfull")
print("\ndone")
