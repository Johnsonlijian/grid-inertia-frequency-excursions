from pathlib import Path

import glob, numpy as np, pandas as pd
from scipy.optimize import curve_fit

WF = Path(__file__).resolve().parents[2] / "data_derived" / "spectral_work"
# load per-window features
dfs=[pd.read_parquet(p) for p in glob.glob(str(WF / "gbm_*.pq"))]
d=pd.concat(dfs,ignore_index=True)
d['win']=pd.to_datetime(d['win'])
print("total windows:",len(d))
# OU features
d['tau_hp']=-1/np.log(d['rho_hp'].clip(1e-6,0.999999))
d['rate_hp']=-np.log(d['rho_hp'].clip(1e-6,0.999999))
d['fc_ar']=1.0/(2*np.pi*d['tau_hp'])   # corner from AR1 tau
# drop nonsensical
d=d[(d['tau_hp']>1)&(d['tau_hp']<600)].copy()
print("after clean:",len(d))

# load PSDs, align by window timestamp
psd_map={}; freq=None
for p in glob.glob(str(WF / "gbm_*_psd.npz")):
    z=np.load(p)
    if freq is None: freq=z['freq']
    for i,wv in enumerate(z['win']):
        psd_map[int(wv)]=z['psd'][i]
d['winval']=d['win'].astype('int64')
print("psd freq bins:",len(freq),"df=",freq[1])

# ---- Lorentzian corner fit on OU band ----
# Model: S(f)=2 sigma^2 tau /(1+(2 pi f tau)^2). We fit S0/(1+(f/fc)^2).
# Band-limit: the very-low-f slow-drift knee pins a naive fit. Fit on OU roll-off band.
# Use band [FLO,FHI] chosen so slow-drift (<~0.002Hz) excluded, above corner captured.
FLO, FHI = 0.004, 0.15
band=(freq>=FLO)&(freq<=FHI)
def lorentz(f,S0,fc):
    return S0/(1.0+(f/fc)**2)
def fit_corner(Pbar):
    y=Pbar[band]; x=freq[band]
    # fit in log space (stabilises heavy dynamic range)
    def resid_lorentz(f,logS0,logfc):
        return np.log(lorentz(f,np.exp(logS0),np.exp(logfc)))
    try:
        p0=[np.log(y[0]),np.log(0.02)]
        popt,_=curve_fit(resid_lorentz,x,np.log(y),p0=p0,maxfev=40000)
        return np.exp(popt[0]),np.exp(popt[1])
    except Exception as e:
        return np.nan,np.nan

# ---- Quartile binning by K ----
qs=d['K'].quantile([0,.25,.5,.75,1.0]).values
d['q']=pd.cut(d['K'],bins=qs,labels=['Q1','Q2','Q3','Q4'],include_lowest=True)

def avg_psd(idx):
    arr=[psd_map[w] for w in d.loc[idx,'winval'] if w in psd_map]
    return np.mean(arr,axis=0)

print("\n=== GB per-K-quartile OU corner (AR1) + Lorentzian PSD corner ===")
rows=[]
for q in ['Q1','Q2','Q3','Q4']:
    idx=d.index[d['q']==q]
    Kmed=d.loc[idx,'K'].median()
    tau_med=d.loc[idx,'tau_hp'].median()
    rate_med=d.loc[idx,'rate_hp'].median()
    fc_ar=1/(2*np.pi*tau_med)
    Pbar=avg_psd(idx)
    S0,fc_l=fit_corner(Pbar)
    tau_l=1/(2*np.pi*fc_l) if fc_l==fc_l else np.nan
    rows.append((q,Kmed,len(idx),tau_med,rate_med,fc_ar,fc_l,tau_l))
    print(f"{q}: Kmed={Kmed:.0f} n={len(idx)} | AR1 tau={tau_med:.2f}s rate={rate_med:.4f} fc_ar={fc_ar:.4f}Hz | Lorentz fc={fc_l:.4f}Hz tau={tau_l:.1f}s")

res=pd.DataFrame(rows,columns=['q','Kmed','n','tau_ar','rate_ar','fc_ar','fc_lorentz','tau_lorentz'])

# ---- Slopes with CI (window-level regressions) ----
import numpy as np
def ols_ci(x,y):
    x=np.asarray(x); y=np.asarray(y); n=len(x)
    X=np.column_stack([np.ones(n),x])
    b,_,_,_=np.linalg.lstsq(X,y,rcond=None)
    resid=y-X@b; s2=(resid@resid)/(n-2)
    cov=s2*np.linalg.inv(X.T@X)
    se=np.sqrt(np.diag(cov))
    return b[1],b[1]-1.96*se[1],b[1]+1.96*se[1]

# fc_ar vs K (per window): fc = 1/(2 pi tau)
d['fc_ar_win']=1/(2*np.pi*d['tau_hp'])
b,lo,hi=ols_ci(d['K'],d['fc_ar_win'])
print(f"\nSlope fc_ar vs K (per-window OLS): {b:.3e} Hz per GVA.s  CI[{lo:.3e},{hi:.3e}]")
b2,lo2,hi2=ols_ci(d['K'],d['rate_hp'])
print(f"Slope rate vs K: {b2:.3e} /s per GVA.s CI[{lo2:.3e},{hi2:.3e}]")
# log-log: is rate ~ 1/K ? slope of ln(rate) vs ln(K) should be ~ -1
b3,lo3,hi3=ols_ci(np.log(d['K']),np.log(d['rate_hp']))
print(f"loglog slope ln(rate) vs ln(K): {b3:.3f} CI[{lo3:.3f},{hi3:.3f}]  (-1 => rate∝1/K)")
b4,lo4,hi4=ols_ci(np.log(d['K']),np.log(d['tau_hp']))
print(f"loglog slope ln(tau) vs ln(K): {b4:.3f} CI[{lo4:.3f},{hi4:.3f}]  (+1 => tau∝M)")
# Spearman overall
from scipy.stats import spearmanr
rho,pv=spearmanr(d['K'],d['tau_hp'])
print(f"Spearman(tau,K)={rho:.3f} p={pv:.2e}   Spearman(rate,K)={spearmanr(d['K'],d['rate_hp'])[0]:.3f}")

# rate*K constancy (D proxy): if constant => D const, rate∝1/K exactly
for q in ['Q1','Q2','Q3','Q4']:
    sub=d[d['q']==q]
    print(f"  {q}: median rate*K = {(sub['rate_hp']*sub['K']).median():.3f}  (D/M*M/2pi proxy ∝ D)")

res.to_csv(WF / "gb_corner_by_K.csv", index=False)
d[['win','K','ND','wind','solar','tau_hp','rate_hp','fc_ar_win','var_hp','q']].to_parquet(WF / "gb_window_features.pq")
print("\nsaved gb_corner_by_K.csv + gb_window_features.pq")
