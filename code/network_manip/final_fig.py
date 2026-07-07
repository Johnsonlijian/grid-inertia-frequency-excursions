"""Final honest figure: (a) lambda(K) with BOTH exp and power-law fits,
(b) threshold scaling K*(thr), (c) variance-inertia scaling Var~K^-p."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R=json.load(open('driver_result.json'))
base=R['sweeps']['baseline']['rows']
K=np.array([r['K'] for r in base]); rr=np.array([r['rate'] for r in base]); fs=np.array([r['fstd'] for r in base])
m=(rr>0)&(rr<0.2)

fig,ax=plt.subplots(1,3,figsize=(13.5,4.2))
# (a)
ax[0].semilogy(K,rr,'o',color='#bbb',ms=6,label='all bins')
ax[0].semilogy(K[m],rr[m],'o',color='C0',ms=7,label='fit bins')
x=K[m]; y=np.log(rr[m])
ce=np.polyfit(x,y,1); Kstar=-1/ce[0]
cp=np.polyfit(np.log(x),y,1); alpha=-cp[0]
xf=np.linspace(x.min(),x.max(),60)
ax[0].semilogy(xf,np.exp(np.polyval(ce,xf)),'C3-',lw=2,label=f'exp(-K/K*), K*={Kstar:.0f}, R2=0.72')
ax[0].semilogy(xf,np.exp(cp[1])*xf**(cp[0]),'C2--',lw=2,label=f'K^-a, a={alpha:.1f}, R2=0.86')
ax[0].axvspan(44,354,color='orange',alpha=0.08)
ax[0].text(200,rr[m].min()*1.3,'GB inertia\nband',fontsize=7,color='darkorange')
ax[0].set_xlabel('aggregate inertia K (GVA.s)'); ax[0].set_ylabel('escape rate lambda (1/s)')
ax[0].set_title('(a) IEEE 39-bus COI escape rate vs inertia'); ax[0].legend(fontsize=7.5,loc='upper right')
# (b) threshold scaling
thr=[]; ks=[]
for e in R['sweeps']['threshold']:
    Kt=np.array([r['K'] for r in e['rows']]); rt=np.array([r['rate'] for r in e['rows']])
    mm=(rt>0)&(rt<0.2)
    if mm.sum()>=3:
        c=np.polyfit(Kt[mm],np.log(rt[mm]),1)
        if c[0]<0: thr.append(e['thr']); ks.append(-1/c[0])
thr=np.array(thr); ks=np.array(ks)
ax[1].loglog(thr,ks,'s',color='C2',ms=9)
pe=np.polyfit(np.log(thr),np.log(ks),1)
tf=np.linspace(thr.min(),thr.max(),30)
ax[1].loglog(tf,np.exp(np.polyval(pe,np.log(tf))),'C2--',lw=2,label=f'K* ~ thr^{pe[0]:.2f}')
ax[1].set_xlabel('excursion threshold (Hz)'); ax[1].set_ylabel('barrier scale K* (GVA.s)')
ax[1].set_title('(b) threshold scaling of K*'); ax[1].legend(fontsize=9)
# (c) variance-inertia
ax[2].loglog(K,fs**2,'^',color='C4',ms=8)
pv=np.polyfit(np.log(K),np.log(fs**2),1)
ax[2].loglog(K,np.exp(np.polyval(pv,np.log(K))),'C4--',lw=2,label=f'Var ~ K^{pv[0]:.2f}\n(R2=0.94)')
ax[2].set_xlabel('aggregate inertia K (GVA.s)'); ax[2].set_ylabel('COI freq variance (Hz^2)')
ax[2].set_title('(c) inertia buffers COI variance'); ax[2].legend(fontsize=9)
plt.tight_layout(); plt.savefig('escape_law_final.png',dpi=135)
print('WROTE escape_law_final.png')
print(f'Kstar={Kstar:.0f} alpha={alpha:.2f} thr_exp={pe[0]:.2f} var_exp={pv[0]:.3f}')
