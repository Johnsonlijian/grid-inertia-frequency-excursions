from pathlib import Path

import glob, numpy as np, pandas as pd
WF = Path(__file__).resolve().parents[2] / "data_derived" / "spectral_work"
d=pd.read_parquet(WF / "gb_window_features.pq")
d['winval']=pd.to_datetime(d['win']).astype('int64')
# use the RAW (non-HP) welch PSDs from gbm_*_psd.npz
psd_map={}; freq=None
for p in glob.glob(str(WF / "gbm_*_psd.npz")):
    z=np.load(p)
    if freq is None: freq=z['freq']
    for i,wv in enumerate(z['win']): psd_map[int(wv)]=z['psd'][i]
qs=d['K'].quantile([0,.25,.5,.75,1.0]).values
d['q']=pd.cut(d['K'],bins=qs,labels=['Q1','Q2','Q3','Q4'],include_lowest=True)
def avg(q):
    return np.mean([psd_map[w] for w in d.loc[d['q']==q,'winval'] if w in psd_map],axis=0)
P={q:avg(q) for q in ['Q1','Q2','Q3','Q4']}

# MODEL-FREE spectral signature: normalise each PSD to its total power in OU band,
# then the ratio R(f)=P_highK(f)/P_lowK(f). If corner moves to LOWER f as K rises,
# then at intermediate f (near corner) high-K has MORE relative power (slower rolloff
# starts later? No—) -> we characterise by the CROSSOVER freq where normalised PSDs cross.
band=(freq>=0.004)&(freq<=0.45)
fr=freq[band]
# normalise each to unit area over band
def norm(P):
    pb=P[band]; return pb/np.trapz(pb,fr)
n1=norm(P['Q1']); n4=norm(P['Q4'])
ratio=n4/n1
# crossover: where ratio crosses 1 (log)
lr=np.log(ratio)
sign=np.sign(lr)
cross_idx=np.where(np.diff(sign)!=0)[0]
print("Normalised PSD Q4/Q1 ratio crosses 1 at f =",[round(fr[i],4) for i in cross_idx],"Hz")
# fraction of power below vs above 0.02Hz per quartile (corner-sensitive)
for q in ['Q1','Q2','Q3','Q4']:
    pb=P[q][band]
    lowf=np.trapz(pb[fr<0.02],fr[fr<0.02]); hif=np.trapz(pb[fr>=0.02],fr[fr>=0.02])
    Kmed=d.loc[d['q']==q,'K'].median()
    print(f"{q} K={Kmed:.0f}: power<0.02Hz frac = {lowf/(lowf+hif):.4f}  (higher=corner lower)")
# spectral centroid (mean freq weighted by power) — decreases if corner drops
print("\nSpectral centroid (power-weighted mean f, band 0.004-0.45Hz):")
for q in ['Q1','Q2','Q3','Q4']:
    pb=P[q][band]; cen=np.trapz(fr*pb,fr)/np.trapz(pb,fr)
    Kmed=d.loc[d['q']==q,'K'].median()
    print(f"  {q} K={Kmed:.0f}: centroid={cen:.4f}Hz")
# median frequency (f where cumulative power = 50%)
print("\nSpectral median freq (50% cumulative power):")
res=[]
for q in ['Q1','Q2','Q3','Q4']:
    pb=P[q][band]; c=np.cumsum(pb)/np.sum(pb)
    fmed=fr[np.searchsorted(c,0.5)]
    Kmed=d.loc[d['q']==q,'K'].median()
    res.append((q,Kmed,fmed)); print(f"  {q} K={Kmed:.0f}: f_median={fmed:.4f}Hz")
R=pd.DataFrame(res,columns=['q','K','f_median_hz'])
b=np.polyfit(R['K'],R['f_median_hz'],1)[0]
print(f"\nSpectral-median-freq vs K slope: {b:.3e} Hz per GVA.s (negative=corner drops with inertia)")
print("monotone decreasing f_median:", all(np.diff(R['f_median_hz'])<0))
