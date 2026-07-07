"""
I18 DECISIVE confound-control test. The raw pooled log(escape-rate)~K flipped sign across
2023->2024-25 (Dynamic Containment deployment) and is clean only in spring => confounded.

Test: period-level Poisson/NegBin GLM of upcrossing COUNT on inertia K, controlling for
demand (ND), embedded wind, and the DC countermeasure (cleared DCH+DCL volume), plus month.
  log E[ups] = log(exposure_hours) + b_K*K + b_D*ND + b_W*wind + b_DC*DCvol + month FE
Decisive: does b_K stay significantly NEGATIVE (K* = -1/b_K finite positive) after controls?
  YES -> inertia effect survives confounds -> mechanism real -> GO.
  NO (b_K -> 0 or >0) -> the exponential 'law' was a confound artifact -> mechanism not shown.
"""
import pandas as pd, numpy as np, os, glob
import statsmodels.api as sm
import statsmodels.formula.api as smf
DATA="E:/NatureTriad_data/grid_kramers"

def load_demand():
    fr=[]
    for f in glob.glob(os.path.join(DATA,"demand_*.csv")):
        d=pd.read_csv(f)
        d['start']=pd.to_datetime(d['SETTLEMENT_DATE'],dayfirst=True,format='mixed')+pd.to_timedelta((d['SETTLEMENT_PERIOD']-1)*30,unit='min')
        cols={'ND':'ND'}
        d=d.rename(columns={'EMBEDDED_WIND_GENERATION':'wind','EMBEDDED_SOLAR_GENERATION':'solar'})
        fr.append(d[['start','ND','wind','solar']])
    return pd.concat(fr,ignore_index=True).drop_duplicates('start')

def load_dc():
    dc=pd.read_csv(os.path.join(DATA,"dc_summary.csv"))
    dc=dc[dc['Service'].isin(['DCH','DCL'])].copy()
    dc['ds']=pd.to_datetime(dc['Delivery Start'],utc=True).dt.tz_localize(None)
    # sum cleared volume of DCH+DCL per 4h EFA block (delivery start)
    g=dc.groupby('ds')['Cleared Volume'].sum().reset_index().rename(columns={'Cleared Volume':'DCvol'})
    return g

def expand_dc_to_periods(dc, periods):
    # assign each settlement period the DC volume of the EFA block it falls in (block = 4h from ds)
    dc=dc.sort_values('ds').reset_index(drop=True)
    p=periods.copy().sort_values('start')
    merged=pd.merge_asof(p, dc.rename(columns={'ds':'start'}), on='start', direction='backward',
                         tolerance=pd.Timedelta('4h'))
    return merged

def fit(pool, col='up_0.1'):
    d=pool.dropna(subset=[col,'K','ND']).copy()
    d=d[d['n']>1200]
    d['ups']=d[col].round().astype(int)
    d['expo']=d['n']/3600.0
    d['month']=pd.to_datetime(d['start']).dt.month.astype('category')
    d['DCvol']=d['DCvol'].fillna(0.0)
    # scale for numerical stability
    for c in ['K','ND','wind','DCvol']:
        d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
    Ksd=d['K'].std()
    def run(formula, label):
        m=smf.glm(formula, data=d, family=sm.families.Poisson(),
                  offset=np.log(d['expo'])).fit(cov_type='HC1')
        bKz=m.params.get('K_z',np.nan); se=m.bse.get('K_z',np.nan)
        bK=bKz/Ksd  # back to per-GVAs
        Kstar=-1/bK if bK<0 else np.nan
        z=bKz/se if se>0 else np.nan
        print(f"  [{label:24s}] b_K={bK:+.5f}/GVAs (z={z:+.1f}) K*={Kstar if np.isfinite(Kstar) else float('nan'):7.0f}  "
              f"{'NEG(survives)' if bK<0 and abs(z)>3 else ('POS/flat(confounded)' if bK>=0 or abs(z)<3 else '')}")
        return bK,z,Kstar
    print(f"\n=== {col}: inertia effect before/after confound control (Poisson GLM, HC1 SE) ===")
    r0=run("ups ~ K_z","K only (raw)")
    r1=run("ups ~ K_z + ND_z","+ demand")
    r2=run("ups ~ K_z + ND_z + wind_z","+ demand+wind")
    r3=run("ups ~ K_z + ND_z + wind_z + DCvol_z","+ demand+wind+DC")
    r4=run("ups ~ K_z + ND_z + wind_z + DCvol_z + C(month)","+ demand+wind+DC+month FE")
    return dict(raw=r0,full=r4)

if __name__=="__main__":
    pool=pd.read_parquet(os.path.join(DATA,"periods_pooled.parquet"))
    dem=load_demand(); dc=load_dc()
    print(f"periods={len(pool)}, demand rows={len(dem)}, DC blocks={len(dc)} (vol {dc['DCvol'].min():.0f}-{dc['DCvol'].max():.0f} MW)")
    pool=pool.merge(dem,on='start',how='left')
    pool=expand_dc_to_periods(dc,pool)
    print(f"merged: demand cov={pool['ND'].notna().mean():.2f}, DC cov={pool['DCvol'].notna().mean():.2f}")
    res={}
    for col in ['up_0.1','up_0.15']:
        res[col]=fit(pool,col)
    print("\nDECISIVE: if b_K stays significantly NEGATIVE (z<-3) through +demand+wind+DC+month => mechanism survives confounds => GO.")
    pool.to_parquet(os.path.join(DATA,"periods_with_confounds.parquet"))
