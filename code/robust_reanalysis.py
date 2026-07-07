"""
Robustness re-analysis addressing the mock reviewers' key stats concerns:
(1) HC1 ignores serial autocorrelation + overdispersion -> refit with CLUSTER-ROBUST SE
    (cluster by DAY): robust to within-day heteroskedasticity, overdispersion AND serial
    correlation. (2) K* = -1/b_K reported with a BLOCK-BOOTSTRAP CI (resample days).
    (3) full threshold ladder incl. the fragile 0.15 Hz. GB + Nordic.
"""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf
DATA=r"E:\NatureTriad_data\grid_kramers"

def cluster_fit(d, col, covars, cluster='day'):
    d=d.copy()
    if 'DCvol' in d: d['DCvol']=d['DCvol'].fillna(0.0)   # keep all periods (as original), DC=0 when not procured
    d=d.dropna(subset=[col,'K']+[c for c in ['ND','wind','DCvol','demand'] if c in covars]).copy()
    d['ups']=d[col].round().astype(int); d['expo']=d['n']/3600.0 if 'n' in d else 1.0
    if 'n' in d: d['expo']=np.maximum(d['n']/3600.0,1e-6)
    d['month']=pd.to_datetime(d['start'] if 'start' in d else d['bin']).dt.month.astype('category')
    d['day']=pd.to_datetime(d['start'] if 'start' in d else d['bin']).dt.floor('D')
    for c in ['K']+covars: d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
    Ksd=d['K'].std()
    f="ups ~ K_z + " + " + ".join([c+'_z' for c in covars]) + " + C(month)"
    g=smf.glm(f,data=d,family=sm.families.Poisson(),offset=np.log(d['expo'])).fit(
        cov_type='cluster', cov_kwds={'groups':d['day'].astype('category').cat.codes.values})
    bKz=g.params['K_z']; se=g.bse['K_z']; bK=bKz/Ksd; z=bKz/se
    # overdispersion (Pearson): var/mean
    disp=float((g.resid_pearson**2).sum()/g.df_resid)
    # block bootstrap K* by resampling days
    days=d['day'].unique(); rng=np.random.default_rng(0); Ks=[]
    dmap={day:d[d['day']==day] for day in days}
    for _ in range(120):
        sel=rng.choice(days,len(days),replace=True)
        bd=pd.concat([dmap[s] for s in sel],ignore_index=True)
        try:
            gg=smf.glm(f,data=bd,family=sm.families.Poisson(),offset=np.log(bd['expo'])).fit()
            b=gg.params['K_z']/Ksd
            if b<0: Ks.append(-1/b)
        except: pass
    Kstar=-1/bK if bK<0 else np.nan
    lo,hi=(np.percentile(Ks,[2.5,97.5]) if len(Ks)>20 else (np.nan,np.nan))
    return dict(bK=bK,z=z,Kstar=Kstar,ci=(lo,hi),disp=disp,n=len(d),ndays=len(days))

if __name__=="__main__":
    print("=== GB (cluster-robust SE by day, full threshold ladder) ===")
    gb=pd.read_parquet(os.path.join(DATA,"periods_with_confounds.parquet"))
    for col,covars in [('up_0.1',['ND','wind','DCvol']),('up_0.15',['ND','wind','DCvol'])]:
        r=cluster_fit(gb,col,covars)
        print(f"  {col}: b_K={r['bK']:+.5f}  z_cluster={r['z']:+.1f}  K*={r['Kstar']:.0f} "
              f"[{r['ci'][0]:.0f},{r['ci'][1]:.0f}]  overdisp={r['disp']:.1f}  ({r['ndays']} days)")
    print("\n=== Nordic (cluster-robust SE by day) ===")
    nd=pd.read_parquet(os.path.join(DATA,"nordic_controlled.parquet"))
    nd=nd.rename(columns={'ex_0.05':'ex_005','ex_0.1':'ex_01'})
    for col in ['ex_005','ex_01']:
        r=cluster_fit(nd,col,['demand'])
        print(f"  {col}: b_K={r['bK']:+.5f}  z_cluster={r['z']:+.1f}  K*={r['Kstar']:.0f} "
              f"[{r['ci'][0]:.0f},{r['ci'][1]:.0f}]  overdisp={r['disp']:.1f}  ({r['ndays']} days)")
    print("\nVERDICT: if z_cluster stays < -3 (esp GB 0.1 Hz & Nordic) the headline survives proper SE;")
    print("compare to the HC1 z (GB 0.1: -9.6; Nordic 0.05: -23.7) to see how much autocorrelation inflated it.")
