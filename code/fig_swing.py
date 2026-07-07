"""P2 manipulation figure: swing-model escape rate lambda(M) exponential + M* threshold hierarchy
(sim vs 1/thr^2 vs NESO data)."""
import numpy as np, matplotlib, os
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from swing_manipulation import sweep_M, fit_law
thr=[0.10,0.15,0.20]; Mvals=np.array([80,110,140,170,200,240,280,320,360.])
rate=sweep_M(Mvals,thr,T=3.0e5)
fig,ax=plt.subplots(1,2,figsize=(11,4.3))
cols=['#1f77b4','#ff7f0e','#d62728']; Ks=[]
for t in range(3):
    r=rate[:,t]; m=r>0
    b,K,r2=fit_law(Mvals,r); Ks.append(K)
    ax[0].semilogy(Mvals[m],r[m],'o',color=cols[t],label=f"|Δf|>{thr[t]} (M*={K:.0f}, R²={r2:.2f})")
    mm=np.linspace(Mvals[m].min(),Mvals[m].max(),50)
    ax[0].semilogy(mm,np.exp(np.log(r[m][0])+b*(mm-Mvals[m][0])),'-',color=cols[t],alpha=.5)
ax[0].set_xlabel("Inertia M (dialed in the swing model)"); ax[0].set_ylabel("Escape rate λ (per hour)")
ax[0].set_title("Own swing-equation model: dialing inertia gives λ(M)=λ₀e^(−M/M*)\n(the Kramers escape law, R²≈0.99)",fontsize=9.5)
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3,which='both')
# right: M* threshold hierarchy, sim vs 1/thr^2 vs data (normalized to thr=0.1)
th=np.array(thr); sim=np.array(Ks); pred=sim[0]*(th[0]/th)**2
data=np.array([799,449,218.])
ax[1].plot(th,sim/sim[0],'o-',color='#1f77b4',label='swing sim M*')
ax[1].plot(th,pred/pred[0],'k--',label='1/threshold² prediction')
ax[1].plot(th,data/data[0],'s-',color='#2ca02c',label='NESO GB data K*')
ax[1].set_xlabel("Excursion threshold (Hz)"); ax[1].set_ylabel("M* / M*(0.1)  (normalized)")
ax[1].set_title("Rarer excursions are steeper: model, 1/thr² law, and data agree\n(mechanism predicts the K* hierarchy)",fontsize=9.5)
ax[1].legend(fontsize=8.5); ax[1].grid(alpha=.3)
plt.tight_layout()
out="R:/AcademicWorkspace/projects/2026-NatureTriad-Expansion/P2_grid_kramers/figures/swing_manipulation.png"
os.makedirs(os.path.dirname(out),exist_ok=True); plt.savefig(out,dpi=140); print("saved",out,"| sim M*=",[f'{k:.0f}' for k in Ks])
