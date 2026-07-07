"""
I18 first decisive test (v2): aggregate ESCAPE-RATE law vs measured inertia K.
lambda(K) = lambda0 * exp(-K/K*)   (Kramers escape;  log lambda linear, slope=-1/K*)

Proper test = AGGREGATE rate per K-bin (pool all upcrossings & time in each bin), NOT
per-period regression (which is dominated by within-period nuisance variance). Pool many
months incl. winter (low-inertia, high-wind) to span the steep low-K regime.

NESO GB open data: inertia (half-hourly Outturn Inertia GVA.s), frequency (1 s, Hz).
Escape event = upcrossing of |f-50|>thr (and RoCoF |df/dt|>thr_r). Drop 60 s around each
settlement boundary (schedule steps) so the tail is diffusion-driven.
Confounds NOT yet controlled (flagged): FFR/FCR procurement in low-K hours; demand.
"""
import numpy as np, pandas as pd, sys, os, glob, time
DATA = "E:/NatureTriad_data/grid_kramers"
THR = (0.1, 0.15, 0.2, 0.25, 0.3)
ROC = (0.05, 0.1)

def load_inertia(pathglob):
    frames=[]
    for path in sorted(glob.glob(pathglob)):
        di = pd.read_csv(path); di.columns=[c.strip().strip('"') for c in di.columns]
        di['start']=pd.to_datetime(di['Settlement Date'])+pd.to_timedelta((di['Settlement Period']-1)*30,unit='min')
        frames.append(di.rename(columns={'Outturn Inertia':'K'})[['start','K']].dropna())
    di=pd.concat(frames,ignore_index=True).drop_duplicates('start').sort_values('start')
    return di

def per_period(freqpath, drop_s=60):
    df=pd.read_csv(freqpath,names=['dtm','f'],header=0)
    df['dtm']=pd.to_datetime(df['dtm']); df=df.dropna().sort_values('dtm').reset_index(drop=True)
    f=df['f'].values; dev=np.abs(f-50.0); rocof=np.abs(np.diff(f,prepend=f[0]))
    secs=(df['dtm'].astype('int64')//10**9)
    binid=(secs//1800)*1800
    keep=((secs%1800)>=drop_s)&((secs%1800)<=1800-drop_s)
    rec={'bin':binid[keep]}
    d=pd.DataFrame(rec); d['n']=1
    out=d.groupby('bin').agg(n=('n','size')).reset_index()
    for thr in THR:
        exc=(dev>thr).astype(np.int8)
        up=np.zeros_like(exc); up[1:]=((exc[1:]==1)&(exc[:-1]==0))
        t=pd.DataFrame({'bin':binid,'up':up})[keep]
        g=t.groupby('bin')['up'].sum().reset_index().rename(columns={'up':f'up_{thr}'})
        out=out.merge(g,on='bin',how='left')
    for rr in ROC:
        exc=(rocof>rr).astype(np.int8)
        up=np.zeros_like(exc); up[1:]=((exc[1:]==1)&(exc[:-1]==0))
        t=pd.DataFrame({'bin':binid,'up':up})[keep]
        g=t.groupby('bin')['up'].sum().reset_index().rename(columns={'up':f'roc_{rr}'})
        out=out.merge(g,on='bin',how='left')
    out['start']=pd.to_datetime(out['bin'],unit='s')
    return out

def binned_law(pool, col, nbins=14, label=""):
    d=pool.dropna(subset=[col,'K']).copy()
    d=d[d['n']>1200]                       # need most of the half-hour valid
    d['Kbin']=pd.qcut(d['K'],nbins,duplicates='drop')
    agg=d.groupby('Kbin',observed=True).agg(K=('K','mean'),ups=(col,'sum'),
                                            hours=('n',lambda s:s.sum()/3600.0)).reset_index()
    agg=agg[agg['ups']>=5]
    agg['rate']=agg['ups']/agg['hours']
    if len(agg)<5: return None
    K=agg['K'].values; y=np.log(agg['rate'].values)
    b,a=np.polyfit(K,y,1); yh=a+b*K
    r2=1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
    Kstar=-1/b if b<0 else np.nan
    print(f"  [{label}] {col:9s}: bins={len(agg)} | slope={b:+.5f} (K*={Kstar:6.0f} GVA.s) | R2={r2:.3f} | "
          f"rate {agg['rate'].iloc[0]:7.1f}->{agg['rate'].iloc[-1]:6.1f}/h  K {agg['K'].iloc[0]:.0f}->{agg['K'].iloc[-1]:.0f} | "
          f"fold={agg['rate'].iloc[0]/max(agg['rate'].iloc[-1],1e-9):.1f}x")
    return dict(col=col,slope=b,Kstar=Kstar,r2=r2,K=agg['K'].values,rate=agg['rate'].values)

if __name__=="__main__":
    t0=time.time()
    di=load_inertia(os.path.join(DATA,"inertia_*.csv"))
    months=sorted(glob.glob(os.path.join(DATA,"fnew-*.csv")))
    print(f"inertia K range {di['K'].min():.0f}-{di['K'].max():.0f} (median {di['K'].median():.0f}); months={len(months)}")
    pp=[]
    for mp in months:
        p=per_period(mp); p=p.merge(di,on='start',how='inner'); pp.append(p)
        print(f"  {os.path.basename(mp)}: {len(p)} periods, K {p['K'].min():.0f}-{p['K'].max():.0f}")
    pool=pd.concat(pp,ignore_index=True)
    print(f"\nPOOLED {len(pool)} periods, K {pool['K'].min():.0f}-{pool['K'].max():.0f} (p5={pool['K'].quantile(.05):.0f}, p95={pool['K'].quantile(.95):.0f})")
    print("\n=== AGGREGATE ESCAPE-RATE LAW  log rate vs K (slope<0 & high R2 => exponential Kramers law) ===")
    res=[]
    for thr in THR:  res.append(binned_law(pool,f'up_{thr}',label=f"|df|>{thr}"))
    for rr in ROC:   res.append(binned_law(pool,f'roc_{rr}',label=f"RoCoF>{rr}"))
    res=[r for r in res if r]
    pool.to_parquet(os.path.join(DATA,"periods_pooled.parquet"))
    np.save("R:/AcademicWorkspace/projects/2026-NatureTriad-Expansion/P2_grid_kramers/results/binned_laws.npy",
            np.array([(r['col'],r['slope'],r['Kstar'],r['r2']) for r in res],dtype=object),allow_pickle=True)
    import pickle
    pickle.dump(res,open("R:/AcademicWorkspace/projects/2026-NatureTriad-Expansion/P2_grid_kramers/results/binned_curves.pkl","wb"))
    print(f"\nelapsed {time.time()-t0:.1f}s")
    best=max(res,key=lambda r:r['r2'])
    print(f"BEST law: {best['col']} R2={best['r2']:.3f} K*={best['Kstar']:.0f} GVA.s, fold={best['rate'][0]/max(best['rate'][-1],1e-9):.1f}x")
    print("DECISIVE: >=1 threshold with slope<0, R2>0.8, clear fold across K => exponential escape law present (GO for full build).")
