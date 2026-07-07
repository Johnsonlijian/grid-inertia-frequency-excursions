"""
Fair cross-region collapse: match BOTH the measure (occupation counts) AND the measurement
resolution (downsample GB 1s -> 3min like Nordic), and use sigma-NORMALIZED thresholds
(thr = k * sigma_grid) so a 'k-sigma excursion' means the same thing in each grid.
Then confound-control (demand+month) and compare K*/Kmed. If they collapse -> universality.
Theory (swing/OU): K*/Kmed = 2 (sigma/thr)^2 => at matched thr/sigma=1/k, K*/Kmed is universal.
"""
import pandas as pd, numpy as np, glob, os
import statsmodels.api as sm, statsmodels.formula.api as smf
DATA=r"E:\NatureTriad_data\grid_kramers"; FG=r"W:\NatureTriad_incoming\fingrid"

def gb_3min():
    """GB frequency subsampled to 3-min; per-30min |dev| samples + sigma."""
    frames=[]
    for f in sorted(glob.glob(os.path.join(DATA,"fnew-*.csv"))):
        df=pd.read_csv(f,names=['dtm','f'],header=0); df['dtm']=pd.to_datetime(df['dtm']); df=df.dropna()
        df=df.set_index('dtm').resample('180s').first().dropna().reset_index()  # subsample to 3 min
        df['dev']=(df['f']-50).abs(); df['bin']=df['dtm'].dt.floor('30min')
        frames.append(df[['bin','dev']])
    return pd.concat(frames,ignore_index=True)

def periods_at_ksigma(dev_df, sigma, klist):
    agg=dev_df.groupby('bin').agg(n=('dev','size')).reset_index()
    for k in klist:
        thr=k*sigma
        g=(dev_df['dev']>thr).astype(int).groupby(dev_df['bin']).sum().reset_index(name=f'ex_k{k}')
        agg=agg.merge(g,on='bin')
    return agg

def controlled_Kstar(periods, K, demand, k):
    d=periods.merge(K,on='bin').merge(demand,on='bin').dropna(); d=d[d['n']>=8].copy()
    d['ex']=d[f'ex_k{k}'].astype(int); d['expo']=d['n']; d['month']=pd.to_datetime(d['bin']).dt.month.astype('category')
    for c in ['K','demand']: d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
    Ksd=d['K'].std()
    g=smf.glm("ex ~ K_z + demand_z + C(month)",data=d,family=sm.families.Poisson(),offset=np.log(d['expo'])).fit(cov_type='HC1')
    bK=g.params['K_z']/Ksd; z=g.params['K_z']/g.bse['K_z']
    return (-1/bK if bK<0 else np.nan), z, float(d['K'].median())

if __name__=="__main__":
    klist=[2.0,2.5,3.0]
    # GB
    gbdev=gb_3min(); sg_gb=gbdev['dev'].std()
    di=[]
    for p in sorted(glob.glob(os.path.join(DATA,"inertia_*.csv"))):
        d=pd.read_csv(p); d.columns=[c.strip().strip('"') for c in d.columns]
        d['bin']=pd.to_datetime(d['Settlement Date'],dayfirst=True,format='mixed')+pd.to_timedelta((d['Settlement Period']-1)*30,unit='min')
        di.append(d.rename(columns={'Outturn Inertia':'K'})[['bin','K']])
    gbK=pd.concat(di).drop_duplicates('bin')
    gbdem=[]
    for f in sorted(glob.glob(os.path.join(DATA,"demand_*.csv"))):
        dd=pd.read_csv(f); dd['bin']=pd.to_datetime(dd['SETTLEMENT_DATE'],dayfirst=True,format='mixed')+pd.to_timedelta((dd['SETTLEMENT_PERIOD']-1)*30,unit='min')
        gbdem.append(dd[['bin','ND']].rename(columns={'ND':'demand'}))
    gbdem=pd.concat(gbdem).drop_duplicates('bin')
    gbp=periods_at_ksigma(gbdev,sg_gb,klist)
    # Nordic
    fr=pd.read_csv(os.path.join(FG,"fingrid_177_frequency_2023-01-01_2025-05-31.csv"))
    fr['bin']=pd.to_datetime(fr['startTime']).dt.floor('30min'); fr['dev']=(fr['value']-50).abs()
    sg_no=fr['dev'].std()
    nop=periods_at_ksigma(fr[['bin','dev']],sg_no,klist)
    ke=pd.read_csv(os.path.join(FG,"fingrid_260_kinetic_energy_2023-01-01_2025-05-31.csv"))
    ke['bin']=pd.to_datetime(ke['startTime']).dt.floor('30min'); noK=ke.groupby('bin')['value'].mean().reset_index().rename(columns={'value':'K'})
    dem=pd.read_csv(os.path.join(FG,"fingrid_124_demand_2023-2025.csv")); dem['bin']=pd.to_datetime(dem['startTime']).dt.floor('30min')
    nodem=dem.groupby('bin')['demand'].mean().reset_index()
    print(f"sigma_GB(3min)={sg_gb:.4f} Hz, sigma_Nordic(3min)={sg_no:.4f} Hz")
    print(f"\n{'k(sigma)':>9} | {'GB K*/Kmed':>11} {'GB z':>6} {'thr_GB':>7} | {'Nord K*/Kmed':>13} {'Nord z':>7} {'thr_No':>7}")
    for k in klist:
        gks,gz,gkm=controlled_Kstar(gbp,gbK,gbdem,k)
        nks,nz,nkm=controlled_Kstar(nop,noK,nodem,k)
        gr = gks/gkm if gks==gks else np.nan; nr=nks/nkm if nks==nks else np.nan
        print(f"{k:9.1f} | {gr:11.2f} {gz:6.1f} {k*sg_gb:7.3f} | {nr:13.2f} {nz:7.1f} {k*sg_no:7.3f}")
    print("\nDECISIVE: at matched k-sigma, do GB and Nordic K*/Kmed agree? (collapse => universal law)")
