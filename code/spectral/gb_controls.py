from pathlib import Path

import numpy as np, pandas as pd
import statsmodels.formula.api as smf
WF = Path(__file__).resolve().parents[2] / "data_derived" / "spectral_work"
d=pd.read_parquet(WF / "gb_window_features.pq").copy()
d=d[(d['tau_hp']>1)&(d['tau_hp']<600)].dropna(subset=['K','ND','wind','solar'])
d['ln_tau']=np.log(d['tau_hp'])
d['ln_rate']=np.log(d['rate_hp'])
d['ln_K']=np.log(d['K']); d['ln_ND']=np.log(d['ND'].clip(lower=1))
d['fc']=1/(2*np.pi*d['tau_hp'])
d['month']=pd.to_datetime(d['win']).dt.to_period('M').astype(str)

print("N =",len(d))
# 1) univariate ln(tau) ~ ln(K)
m1=smf.ols('ln_tau ~ ln_K',data=d).fit()
print("\n[1] ln_tau ~ ln_K:  beta_lnK = %.3f  CI[%.3f,%.3f]  R2=%.3f"%(
    m1.params['ln_K'],*m1.conf_int().loc['ln_K'],m1.rsquared))
# 2) + confounds (demand, wind, solar)
m2=smf.ols('ln_tau ~ ln_K + ln_ND + wind + solar',data=d).fit()
print("[2] +confounds:      beta_lnK = %.3f  CI[%.3f,%.3f]  R2=%.3f"%(
    m2.params['ln_K'],*m2.conf_int().loc['ln_K'],m2.rsquared))
# 3) + month FE (season/regime)
m3=smf.ols('ln_tau ~ ln_K + ln_ND + wind + solar + C(month)',data=d).fit()
print("[3] +month FE:       beta_lnK = %.3f  CI[%.3f,%.3f]  R2=%.3f"%(
    m3.params['ln_K'],*m3.conf_int().loc['ln_K'],m3.rsquared))
# rate version (should be negative)
mr=smf.ols('ln_rate ~ ln_K + ln_ND + wind + solar + C(month)',data=d).fit()
print("[3r] ln_rate:        beta_lnK = %.3f  CI[%.3f,%.3f]"%(
    mr.params['ln_K'],*mr.conf_int().loc['ln_K']))
# level fc vs K with controls (Hz per GVA.s)
mf=smf.ols('fc ~ K + ln_ND + wind + solar + C(month)',data=d).fit()
print("[fc] fc ~ K + controls: beta_K = %.3e Hz/(GVA.s) CI[%.3e,%.3e]"%(
    mf.params['K'],*mf.conf_int().loc['K']))
print("\nSign check: beta_lnK(tau)>0 and beta_lnK(rate)<0 and beta_K(fc)<0 => corner drops with inertia, survives controls.")
