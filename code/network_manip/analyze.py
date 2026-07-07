"""Post-process driver_result.json: refit cleanly (drop saturated points),
test threshold & noise scalings of K*, make the figure."""
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=json.load(open('driver_result.json'))

def clean_fit(rows, rate_max=0.2):
    """Fit log rate = a - K/K* using only non-saturated points (rate<rate_max)
    and rate>0."""
    K=np.array([r['K'] for r in rows]); rr=np.array([r['rate'] for r in rows])
    m=(rr>0)&(rr<rate_max)
    if m.sum()<3: m=(rr>0)
    x=K[m]; y=np.log(rr[m]); A=np.vstack([np.ones_like(x),x]).T
    c,*_=np.linalg.lstsq(A,y,rcond=None); yh=A@c
    r2=1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
    return dict(Kstar=float(-1/c[1]) if c[1]<0 else float('nan'),
                lambda0=float(np.exp(c[0])), R2=float(r2), n=int(m.sum()),
                slope=float(c[1]), Kmin=float(x.min()), Kmax=float(x.max()))

base=R['sweeps']['baseline']
bf=clean_fit(base['rows'])
print('BASELINE clean:', bf)

# threshold scaling
print('\\nTHRESHOLD SCALING (K* vs thr):')
ths=[]; kss=[]
for e in R['sweeps']['threshold']:
    cf=clean_fit(e['rows'])
    ths.append(e['thr']); kss.append(cf['Kstar'])
    print(f"  thr={e['thr']:.5f}  K*={cf['Kstar']:.1f}  R2={cf['R2']:.3f}  n={cf['n']}")
ths=np.array(ths); kss=np.array(kss); mk=np.isfinite(kss)&(kss>0)
if mk.sum()>=3:
    p=np.polyfit(np.log(ths[mk]), np.log(kss[mk]), 1)
    print(f"  => K* ~ thr^{p[0]:.2f}  (OU theory predicts thr^-2)")
    thr_exp=float(p[0])
else:
    thr_exp=float('nan')

# noise scaling
print('\\nNOISE SCALING (K* vs sigma):')
sgs=[]; kss2=[]
for e in R['sweeps']['noise']:
    cf=clean_fit(e['rows'])
    sgs.append(e['sigma']); kss2.append(cf['Kstar'])
    print(f"  sigma={e['sigma']:.3f}  K*={cf['Kstar']:.1f}  R2={cf['R2']:.3f}  n={cf['n']}")
sgs=np.array(sgs); kss2=np.array(kss2); ms=np.isfinite(kss2)&(kss2>0)
if ms.sum()>=3:
    p2=np.polyfit(np.log(sgs[ms]), np.log(kss2[ms]), 1)
    print(f"  => K* ~ sigma^{p2[0]:.2f}  (OU theory predicts sigma^2)")
    sig_exp=float(p2[0])
else:
    sig_exp=float('nan')

# converter penetration
print('\\nCONVERTER PENETRATION:')
for e in R['sweeps']['converter']:
    print(f"  conv_frac={e['conv_frac']:.2f}  K={e['K']:.1f}  rate={e['rate']:.3e}  ev={e['events']}")

summary=dict(baseline=bf, thr_exp=thr_exp, sig_exp=sig_exp,
             thr_points=list(zip(ths.tolist(),kss.tolist())),
             sig_points=list(zip(sgs.tolist(),kss2.tolist())),
             converter=R['sweeps']['converter'])
json.dump(summary, open('summary.json','w'), indent=2)
print('\\nWROTE summary.json')

# ---- FIGURE ----
fig,axes=plt.subplots(1,3,figsize=(13,4))
# panel a: lambda(K)
K=np.array([r['K'] for r in base['rows']]); rr=np.array([r['rate'] for r in base['rows']])
m=(rr>0)&(rr<0.2)
axes[0].semilogy(K,rr,'o',color='#888',label='all bins')
axes[0].semilogy(K[m],rr[m],'o',color='C0',label='fit bins')
Kf=np.linspace(K[m].min(),K[m].max(),50)
axes[0].semilogy(Kf, bf['lambda0']*np.exp(-Kf/bf['Kstar']),'C3-',
                 label=f"exp(-K/K*), K*={bf['Kstar']:.0f}\\nR2={bf['R2']:.2f}")
axes[0].set_xlabel('aggregate inertia K (GVA.s)'); axes[0].set_ylabel('escape rate lambda (1/s)')
axes[0].set_title('(a) IEEE 39-bus COI escape law'); axes[0].legend(fontsize=8)
# panel b: K* vs thr
if mk.sum()>=2:
    axes[1].loglog(ths[mk],kss[mk],'s',color='C2')
    tf=np.linspace(ths[mk].min(),ths[mk].max(),20)
    A=np.exp(np.polyfit(np.log(ths[mk]),np.log(kss[mk]),1)[1])
    axes[1].loglog(tf, np.exp(np.polyval(np.polyfit(np.log(ths[mk]),np.log(kss[mk]),1),np.log(tf))),'C2--',
                   label=f'K* ~ thr^{thr_exp:.2f}')
axes[1].set_xlabel('threshold (Hz)'); axes[1].set_ylabel('K* (GVA.s)')
axes[1].set_title('(b) threshold scaling'); axes[1].legend(fontsize=8)
# panel c: K* vs sigma
if ms.sum()>=2:
    axes[2].loglog(sgs[ms],kss2[ms],'^',color='C4')
    axes[2].loglog(sgs[ms], np.exp(np.polyval(np.polyfit(np.log(sgs[ms]),np.log(kss2[ms]),1),np.log(sgs[ms]))),'C4--',
                   label=f'K* ~ sigma^{sig_exp:.2f}')
axes[2].set_xlabel('noise sigma (pu)'); axes[2].set_ylabel('K* (GVA.s)')
axes[2].set_title('(c) noise scaling'); axes[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig('escape_law_ieee39.png',dpi=130)
print('WROTE escape_law_ieee39.png')
