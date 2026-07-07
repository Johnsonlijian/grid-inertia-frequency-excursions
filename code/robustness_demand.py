"""Robustness of the GB demand-confound reversal to the FUNCTIONAL FORM of demand control
(cold-read P0: is the sign-flip an artifact of entering demand linearly / collider bias?).
Refit the inertia coefficient b_K with demand entered as: linear, cubic polynomial, and
fully-flexible deciles. If b_K stays significantly negative, the reversal is not a
functional-form artifact. Cluster-robust (by day) SE throughout."""
import pandas as pd, numpy as np, os
import statsmodels.api as sm, statsmodels.formula.api as smf
DATA=r"E:\NatureTriad_data\grid_kramers"
d=pd.read_parquet(os.path.join(DATA,"periods_with_confounds.parquet"))
d['DCvol']=d['DCvol'].fillna(0.0)
d=d.dropna(subset=['up_0.1','K','ND','wind']).copy()
d['ups']=d['up_0.1'].round().astype(int); d['expo']=np.maximum(d['n']/3600.0,1e-6)
d['month']=pd.to_datetime(d['start']).dt.month.astype('category')
d['day']=pd.to_datetime(d['start']).dt.floor('D')
for c in ['K','ND','wind','DCvol']: d[c+'_z']=(d[c]-d[c].mean())/d[c].std()
d['NDdec']=pd.qcut(d['ND'],10,labels=False).astype('category')   # demand deciles
Ksd=d['K'].std(); grp=d['day'].astype('category').cat.codes.values

def fit(formula,label):
    g=smf.glm(formula,data=d,family=sm.families.Poisson(),offset=np.log(d['expo'])).fit(
        cov_type='cluster',cov_kwds={'groups':grp})
    b=g.params['K_z']/Ksd; z=g.params['K_z']/g.bse['K_z']
    print(f"  {label:34s}: b_K={b:+.5f}  cluster-z={z:+.2f}  K*={-1/b if b<0 else float('nan'):6.0f}  {'sig-neg' if b<0 and z<-3 else ''}")
    return b,z

print(f"GB flexible-demand robustness (|df|>0.1 Hz, {len(d)} periods, day-clustered SE):")
print(f"  retained fraction after QC (n>1200 s valid): {(d['n']>1200).mean():.3f}  ({(d['n']>1200).sum()}/{len(d)})")
fit("ups ~ K_z + ND_z + wind_z + DCvol_z + C(month)","linear demand (headline)")
fit("ups ~ K_z + ND_z + I(ND_z**2) + I(ND_z**3) + wind_z + DCvol_z + C(month)","cubic-polynomial demand")
fit("ups ~ K_z + C(NDdec) + wind_z + DCvol_z + C(month)","fully-flexible demand deciles")
# also: demand+inertia interaction (collider/heterogeneity probe)
fit("ups ~ K_z*ND_z + wind_z + DCvol_z + C(month)","+ demand x inertia interaction")
print("\n=> if b_K stays significantly negative across all demand specifications, the sign-reversal")
print("   is not an artifact of how demand is entered (defends the identifying assumption).")
