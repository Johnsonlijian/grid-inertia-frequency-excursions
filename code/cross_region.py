"""
P2 Nature-threshold leg: cross-synchronous-area K* collapse.
Each region has measured inertia K (dose) + high-res frequency. We compute the confound-
controlled inertia effect / escape-rate law per region, then rescale K by the area's inertia
scale and test whether GB + Nordic (+ others) collapse to ONE exponential master curve with a
universal (rescaled) K* -- the empirical universality no single-grid fit can give.

Frequency loaders (resample to 1 s to match across sources):
  - NESO GB  : columns 'dtm','f' (absolute Hz, 1 s)          -> dev=|f-50|
  - Nordic   : columns time,Frequency where Frequency is Delta_f in Hz at ~50 Hz -> dev=|Delta_f|
Inertia loaders:
  - NESO GB  : Settlement Date/Period, Outturn Inertia [GVA.s], 30 min
  - Fingrid  : timestamp,value (kinetic energy [GW.s = GVA.s], ~1 min)  [when user provides]
This module is validated on GB (full) + the Nordic frequency sample; it runs end-to-end for
Nordic once the Fingrid kinetic-energy file is in E:/NatureTriad_data/grid_kramers/.
"""
import pandas as pd, numpy as np, os, glob
DATA="E:/NatureTriad_data/grid_kramers"
THR=(0.1,0.15,0.2)

def _periods_from_dev(dtm, dev, drop_s=60):
    """given 1s timestamps + |deviation|, return per-30min upcrossing counts + exposure n."""
    secs=(dtm.astype('int64')//10**9)
    binid=(secs//1800)*1800
    keep=((secs%1800)>=drop_s)&((secs%1800)<=1800-drop_s)
    out=pd.DataFrame({'bin':binid[keep]}); out['n']=1
    base=out.groupby('bin').agg(n=('n','size')).reset_index()
    dv=dev.values
    for thr in THR:
        exc=(dv>thr).astype(np.int8)
        up=np.zeros_like(exc); up[1:]=((exc[1:]==1)&(exc[:-1]==0))
        t=pd.DataFrame({'bin':binid,'up':up})[keep]
        g=t.groupby('bin')['up'].sum().reset_index().rename(columns={'up':f'up_{thr}'})
        base=base.merge(g,on='bin',how='left')
    base['start']=pd.to_datetime(base['bin'],unit='s')
    return base

def load_freq_neso(path):
    df=pd.read_csv(path,names=['dtm','f'],header=0); df['dtm']=pd.to_datetime(df['dtm'])
    df=df.dropna().sort_values('dtm'); dev=(df['f']-50.0).abs()
    return _periods_from_dev(df['dtm'].values, dev)

def load_freq_nordic(path, is_zip=True):
    import zipfile,io
    if path.endswith('.zip'):
        z=zipfile.ZipFile(path); name=[n for n in z.namelist() if n.endswith('.csv')][0]
        df=pd.read_csv(z.open(name),names=['dtm','df'],header=0)
    else:
        df=pd.read_csv(path,names=['dtm','df'],header=0)
    df['dtm']=pd.to_datetime(df['dtm']); df=df.dropna().sort_values('dtm')
    # resample 50Hz -> 1s (max |dev| per second, conservative for excursions)
    df['dev']=df['df'].abs(); df=df.set_index('dtm')
    s=df['dev'].resample('1s').max().dropna()
    return _periods_from_dev(s.index.values, s)

def load_inertia_neso(pathglob):
    fr=[]
    for p in sorted(glob.glob(pathglob)):
        d=pd.read_csv(p); d.columns=[c.strip().strip('"') for c in d.columns]
        d['start']=pd.to_datetime(d['Settlement Date'],dayfirst=True,format='mixed')+pd.to_timedelta((d['Settlement Period']-1)*30,unit='min')
        fr.append(d.rename(columns={'Outturn Inertia':'K'})[['start','K']].dropna())
    return pd.concat(fr,ignore_index=True).drop_duplicates('start')

def load_demand_neso(pathglob):
    fr=[]
    for f in sorted(glob.glob(pathglob)):
        d=pd.read_csv(f)
        d['start']=pd.to_datetime(d['SETTLEMENT_DATE'],dayfirst=True,format='mixed')+pd.to_timedelta((d['SETTLEMENT_PERIOD']-1)*30,unit='min')
        d=d.rename(columns={'EMBEDDED_WIND_GENERATION':'wind'})
        fr.append(d[['start','ND','wind']])
    return pd.concat(fr,ignore_index=True).drop_duplicates('start')

def load_inertia_fingrid(path):
    """Fingrid kinetic energy CSV: try to auto-detect time+value columns (GVA.s)."""
    d=pd.read_csv(path)
    tcol=[c for c in d.columns if 'time' in c.lower() or 'start' in c.lower() or c.lower()=='dtm'][0]
    vcol=[c for c in d.columns if c!=tcol and d[c].dtype.kind in 'if'][0]
    d['start']=pd.to_datetime(d[tcol]).dt.floor('30min')
    return d.groupby('start')[vcol].mean().reset_index().rename(columns={vcol:'K'})

def region_law(periods, inertia, demand=None, nbins=12, col='up_0.1'):
    """Escape-rate law + K*. If demand (per-period DataFrame with 'start','ND'[, 'wind']) is
    given, K* is CONFOUND-CONTROLLED via a Poisson GLM (log E[ups]=off+bK*K+bD*ND[+bW*wind]+month);
    else falls back to the raw binned law (confounded -> K* often nan/positive)."""
    m=periods.merge(inertia,on='start',how='inner').dropna(subset=[col,'K'])
    m=m[m['n']>1200].copy()
    if len(m)<300: return None
    # binned curve (for the collapse plot)
    m['Kb']=pd.qcut(m['K'],nbins,duplicates='drop')
    a=m.groupby('Kb',observed=True).agg(K=('K','mean'),ups=(col,'sum'),h=('n',lambda s:s.sum()/3600)).reset_index()
    a=a[a['ups']>=5]; a['rate']=a['ups']/a['h']
    Kmed=float(m['K'].median())
    if demand is not None:
        import statsmodels.api as sm, statsmodels.formula.api as smf
        d=m.merge(demand,on='start',how='left').dropna(subset=['ND'])
        d['ups']=d[col].round().astype(int); d['expo']=d['n']/3600.0
        d['month']=pd.to_datetime(d['start']).dt.month.astype('category')
        for c in ['K','ND']+(['wind'] if 'wind' in d else []): d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
        Ksd=d['K'].std()
        f="ups ~ K_z + ND_z" + (" + wind_z" if 'wind' in d else "") + " + C(month)"
        gm=smf.glm(f,data=d,family=sm.families.Poisson(),offset=np.log(d['expo'])).fit(cov_type='HC1')
        bK=gm.params['K_z']/Ksd; z=gm.params['K_z']/gm.bse['K_z']
        return dict(K=a['K'].values,rate=a['rate'].values,slope=bK,Kstar=(-1/bK if bK<0 else np.nan),
                    z=z,r2=None,Kmed=Kmed,n=len(d),controlled=True)
    if len(a)<5: return None
    b,c=np.polyfit(a['K'],np.log(a['rate']),1)
    r2=1-np.sum((np.log(a['rate'])-(c+b*a['K']))**2)/np.sum((np.log(a['rate'])-np.log(a['rate']).mean())**2)
    return dict(K=a['K'].values,rate=a['rate'].values,slope=b,Kstar=(-1/b if b<0 else np.nan),z=None,r2=r2,Kmed=Kmed,n=len(m),controlled=False)

def collapse(regions):
    """rescale each region K by its median inertia; test common exponential in K/Kmed."""
    print("\n=== Cross-region K* collapse (rescale K by area median inertia) ===")
    allx=[];ally=[]
    for name,r in regions.items():
        if r is None: print(f"  {name}: no law (data missing)"); continue
        xr=r['K']/r['Kmed']; tag='controlled' if r.get('controlled') else 'RAW(confounded)'
        zt=f", z={r['z']:+.1f}" if r.get('z') is not None else (f", R2={r['r2']:.2f}" if r.get('r2') is not None else "")
        print(f"  {name:8s}: K*={r['Kstar']:.0f} GVA.s ({tag}), K*/Kmed={r['Kstar']/r['Kmed']:.2f}{zt}, n={r['n']}")
        allx.append(xr); ally.append(np.log(r['rate']))
    if len(allx)>=2:
        X=np.concatenate(allx); Y=np.concatenate(ally)
        b,c=np.polyfit(X,Y,1); yh=c+b*X; r2=1-np.sum((Y-yh)**2)/np.sum((Y-Y.mean())**2)
        print(f"  POOLED rescaled fit: slope={b:.2f} (universal K*/Kmed={-1/b:.2f}), R2={r2:.2f}")
        print("  -> if regions share one rescaled K* with good pooled R2 => UNIVERSAL law (Nature-threshold leg).")

if __name__=="__main__":
    print("Validate frequency ingestion + region law:")
    # GB (full, have inertia+freq)
    gb_freq=pd.concat([load_freq_neso(p) for p in sorted(glob.glob(os.path.join(DATA,"fnew-*.csv")))],ignore_index=True)
    gb_inert=load_inertia_neso(os.path.join(DATA,"inertia_*.csv"))
    gb_dem=load_demand_neso(os.path.join(DATA,"demand_*.csv"))
    gb=region_law(gb_freq,gb_inert,demand=gb_dem)   # confound-controlled
    print(f"  GB (confound-controlled): {gb['n']} periods, K*={gb['Kstar']:.0f} GVA.s, z={gb['z']:+.1f}  (should match ~320, z~-9)")
    # Nordic frequency sample ingestion test (inertia not yet available -> law skipped)
    try:
        nf=load_freq_nordic(os.path.join(DATA,"nordic_finland_TTY.csv.zip"))
        print(f"  Nordic freq sample: {len(nf)} half-hour periods parsed, span {nf['start'].min()} .. {nf['start'].max()}")
        print("  (Nordic law runs once Fingrid kinetic-energy inertia file is provided.)")
    except Exception as e:
        print("  Nordic freq test:", str(e)[:100])
    # demo collapse with GB only (second region will be Nordic when data lands)
    collapse({'GB':gb})
    print("\nREADY: drop Fingrid kinetic-energy CSV -> set path, call load_inertia_fingrid + region_law + collapse.")
