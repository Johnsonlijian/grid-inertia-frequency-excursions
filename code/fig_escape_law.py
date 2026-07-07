"""Quick mechanism figure: frequency-excursion escape rate vs measured GB inertia (Kramers law)."""
import numpy as np, pickle, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res=pickle.load(open("R:/AcademicWorkspace/projects/2026-NatureTriad-Expansion/P2_grid_kramers/results/binned_curves.pkl","rb"))
fig,ax=plt.subplots(1,2,figsize=(11,4.3))
col={'up_0.1':'#1f77b4','up_0.15':'#ff7f0e','up_0.2':'#d62728'}
lab={'up_0.1':'|Δf|>0.1 Hz','up_0.15':'|Δf|>0.15 Hz','up_0.2':'|Δf|>0.2 Hz'}
for r in res:
    if r['col'] not in col: continue
    K,rate=r['K'],r['rate']; c=col[r['col']]
    ax[0].semilogy(K,rate,'o',color=c,label=f"{lab[r['col']]}  (K*={r['Kstar']:.0f}, R²={r['r2']:.2f})")
    kk=np.linspace(K.min(),K.max(),50); ax[0].semilogy(kk,np.exp(np.log(rate[0])+r['slope']*(kk-K[0])),'-',color=c,alpha=.6)
ax[0].set_xlabel("Measured system inertia  K  (GVA·s)"); ax[0].set_ylabel("Frequency-excursion escape rate  λ  (per hour)")
ax[0].set_title("GB grid: escape rate falls exponentially with inertia\nλ(K)=λ₀·exp(−K/K*)  [NESO 2023–24, 5 months, 7250 half-hours]",fontsize=9.5)
ax[0].legend(fontsize=7.5,loc='upper right'); ax[0].grid(alpha=.3,which='both')
# K* vs threshold: rarer events more inertia-sensitive
thr=[0.1,0.15,0.2]; ks=[next(r['Kstar'] for r in res if r['col']==f'up_{t}') for t in thr]
ax[1].plot(thr,ks,'s-',color='#2ca02c',ms=8)
ax[1].set_xlabel("Excursion threshold |Δf| (Hz)"); ax[1].set_ylabel("Stability-half-life inertia  K*  (GVA·s)")
ax[1].set_title("Rarer excursions are MORE inertia-sensitive\n(smaller K* = steeper Kramers escape)",fontsize=9.5)
ax[1].grid(alpha=.3)
plt.tight_layout()
out="R:/AcademicWorkspace/projects/2026-NatureTriad-Expansion/P2_grid_kramers/figures/escape_law_gb.png"
os.makedirs(os.path.dirname(out),exist_ok=True); plt.savefig(out,dpi=140); print("saved",out)
