"""
Nordic confound-controlled inertia effect (parallel to GB confound_control.py).
Nordic data (Fingrid): kinetic energy 260 (1-min), frequency 177 (~3-min), demand 124 (15-min).
Per 30-min period: K=mean inertia, exceed_count=# of 3-min samples with |f-50|>thr, n=#samples,
demand=mean Finnish consumption (Nordic demand proxy). Poisson GLM:
  log E[exceed] = log(n) + bK*K + bD*demand + month FE.
Decisive: does bK go significantly NEGATIVE after controlling demand (as GB did: raw +ve ->
controlled z=-9.6)? If yes, the Kramers inertia effect holds in a SECOND synchronous area.
"""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf
FG=r"W:\NatureTriad_incoming\fingrid"
THR=[0.05,0.10]

def load():
    ke=pd.read_csv(os.path.join(FG,"fingrid_260_kinetic_energy_2023-01-01_2025-05-31.csv"))
    ke['bin']=pd.to_datetime(ke['startTime']).dt.floor('30min')
    K=ke.groupby('bin')['value'].mean().reset_index().rename(columns={'value':'K'})
    fr=pd.read_csv(os.path.join(FG,"fingrid_177_frequency_2023-01-01_2025-05-31.csv"))
    fr['bin']=pd.to_datetime(fr['startTime']).dt.floor('30min'); fr['dev']=(fr['value']-50).abs()
    agg=fr.groupby('bin').agg(n=('dev','size')).reset_index()
    for thr in THR:
        g=(fr['dev']>thr).astype(int).groupby(fr['bin']).sum().reset_index(name=f'ex_{thr}')
        agg=agg.merge(g,on='bin')
    dem=pd.read_csv(os.path.join(FG,"fingrid_124_demand_2023-2025.csv"))
    dem['bin']=pd.to_datetime(dem['startTime']).dt.floor('30min')
    D=dem.groupby('bin')['demand'].mean().reset_index()
    m=agg.merge(K,on='bin').merge(D,on='bin').dropna()
    m=m[m['n']>=8]
    return m

def fit(m,thr):
    d=m.copy(); d['ex']=d[f'ex_{thr}'].astype(int); d['expo']=d['n']
    d['month']=pd.to_datetime(d['bin']).dt.month.astype('category')
    for c in ['K','demand']: d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
    Ksd=d['K'].std()
    def run(f,lab):
        g=smf.glm(f,data=d,family=sm.families.Poisson(),offset=np.log(d['expo'])).fit(cov_type='HC1')
        bK=g.params['K_z']/Ksd; z=g.params['K_z']/g.bse['K_z']
        Ks=-1/bK if bK<0 else np.nan
        print(f"    [{lab:22s}] b_K={bK:+.5f}/GWs (z={z:+.1f}) K*={Ks if np.isfinite(Ks) else float('nan'):7.0f}  "
              f"{'NEG(Kramers)' if bK<0 and z<-3 else 'pos/flat'}")
        return bK,z,Ks
    print(f"  |df|>{thr} Hz  (Nordic, {len(d)} periods):")
    r0=run("ex ~ K_z","K only (raw)")
    r1=run("ex ~ K_z + demand_z","+ demand")
    r2=run("ex ~ K_z + demand_z + C(month)","+ demand + month FE")
    return dict(raw=r0,ctrl=r2,Kmed=float(d['K'].median()))

if __name__=="__main__":
    m=load()
    print(f"Nordic merged: {len(m)} periods, K {m['K'].min():.0f}-{m['K'].max():.0f} (med {m['K'].median():.0f}), "
          f"demand {m['demand'].min():.0f}-{m['demand'].max():.0f} MW")
    print("\nNordic inertia effect before/after demand control (Poisson GLM, HC1):")
    res={}
    for thr in THR: res[thr]=fit(m,thr)
    print("\n--- CROSS-REGION (both demand-controlled) ---")
    print(f"  GB (from confound_control): K*=320 GVA.s, z=-9.6, Kmed~179 -> K*/Kmed=1.79")
    for thr in THR:
        r=res[thr]['ctrl']; km=res[thr]['Kmed']
        if r[2]==r[2] and r[1]<-2:
            print(f"  Nordic |df|>{thr}: K*={r[2]:.0f} GVA.s, z={r[1]:.1f}, Kmed={km:.0f} -> K*/Kmed={r[2]/km:.2f}")
        else:
            print(f"  Nordic |df|>{thr}: controlled effect not significantly negative (z={r[1]:.1f})")
    m.to_parquet(r"E:\NatureTriad_data\grid_kramers\nordic_controlled.parquet")
    print("\nDECISIVE: if Nordic controlled b_K is sig. negative AND K*/Kmed ~ GB's 1.79 => cross-region universality.")
