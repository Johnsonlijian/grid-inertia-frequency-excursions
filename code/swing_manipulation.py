"""
I18 MANIPULATION + THEORY leg: stochastic swing-equation simulator (own controllable model).
Closes the mechanism loop: dial inertia M (and noise/deadband) and verify the frequency-
excursion escape rate obeys the SAME Kramers law found in NESO data, with the predicted
scalings. This turns the confound-controlled empirical correlation into a causal mechanism.

Model (aggregate area, per-unit-ish): frequency deviation w=Delta_f driven by a stochastic
power imbalance, with primary-control DEADBAND:
    M dw/dt = -D w - g_prim(w) + P_noise(t)
    g_prim(w) = k_p*(|w|-w_db)*sign(w) for |w|>w_db, else 0   (governor deadband)
    P_noise   = Gaussian intensity S (Euler-Maruyama), or non-Gaussian jumps (effective temp)

THEORY (small-signal, within deadband, OU process): Var(w)=S/(2 D M) => threshold-crossing
(escape) rate lambda(thr) ~ exp(-thr^2/(2 Var)) = exp(-M/M*), with
    M* = S / (D * thr^2).
Predictions to verify by dialing knobs:
  (P1) lambda(M) = lambda0 exp(-M/M*)  -- exponential in inertia (dial M).
  (P2) M* proportional to S (noise/effective temperature) -- dial S.
  (P3) M* proportional to 1/thr^2 -- rarer excursions steeper. The NESO data gave K* =
       799/449/218 at thr=0.1/0.15/0.2; 1/thr^2 predicts 799 -> 355 -> 200. Test the shape.
"""
import numpy as np
from numba import njit, prange

@njit(cache=True)
def simulate_upcrossings(M, D, k_p, w_db, S, thr_list, T, dt, jump_rate, jump_size, seed):
    np.random.seed(seed)
    n=int(T/dt); w=0.0
    nth=len(thr_list)
    ups=np.zeros(nth); above=np.zeros(nth)
    sq=np.sqrt(S*dt)
    for _ in range(n):
        # governor with deadband
        aw=abs(w)
        g=0.0
        if aw>w_db:
            g=k_p*(aw-w_db)
            if w<0: g=-g
        noise=sq*np.random.standard_normal()   # Wiener increment dP = sqrt(S*dt)*N
        if jump_rate>0.0 and np.random.random()<jump_rate*dt:   # rare non-Gaussian jumps
            noise+=jump_size*np.random.standard_normal()
        # Euler-Maruyama: M dw = (-D w - g) dt + dP  =>  dw = (-D w - g)*dt/M + dP/M
        w += (-D*w - g)*dt/M + noise/M
        for t in range(nth):
            a = 1.0 if abs(w)>thr_list[t] else 0.0
            if a>above[t]: ups[t]+=1.0
            above[t]=a
    hours=T/3600.0
    return ups/hours   # upcrossing rate per hour

def sweep_M(Mvals, thr, D=2.0, k_p=8.0, w_db=0.015, S=6.0, T=1.5e5, dt=0.02,
            jump_rate=0.0, jump_size=0.0, seed0=1):
    rates=np.zeros((len(Mvals),len(thr)))
    for i,M in enumerate(Mvals):
        rates[i]=simulate_upcrossings(M,D,k_p,w_db,S,np.array(thr),T,dt,jump_rate,jump_size,seed0+i)
    return rates

def fit_law(Mvals, rate):
    m=rate>0
    if m.sum()<4: return np.nan,np.nan,np.nan
    b,a=np.polyfit(Mvals[m],np.log(rate[m]),1)
    yh=a+b*Mvals[m]; r2=1-np.sum((np.log(rate[m])-yh)**2)/np.sum((np.log(rate[m])-np.log(rate[m]).mean())**2)
    return b, (-1/b if b<0 else np.nan), r2

if __name__=="__main__":
    import time,os
    thr=[0.10,0.15,0.20]
    Mvals=np.array([80,110,140,170,200,240,280,320,360.])
    print("Swing-equation manipulation: dial inertia M, measure escape rate lambda(M) per threshold")
    t0=time.time()
    rate=sweep_M(Mvals,thr)
    print(f"(sim {time.time()-t0:.0f}s)\n{'thr':>6} {'slope':>10} {'M*':>8} {'R2':>6}  rate(M=80)->rate(M=360)")
    Kstars=[]
    for t in range(len(thr)):
        b,Ks,r2=fit_law(Mvals,rate[:,t]); Kstars.append(Ks)
        print(f"{thr[t]:6.2f} {b:10.5f} {Ks:8.0f} {r2:6.2f}  {rate[0,t]:7.2f} -> {rate[-1,t]:6.3f}")
    print(f"\n(P3) M* threshold-hierarchy: sim {[f'{k:.0f}' for k in Kstars]}  vs 1/thr^2 prediction "
          f"{[f'{Kstars[0]*(thr[0]/t)**2:.0f}' for t in thr]}  |  NESO data 799/449/218")
    # (P2) dial noise S (effective temperature) -> M* proportional to S
    print("\n(P2) dial noise intensity S (effective temperature) at thr=0.15:")
    for S in [3.0,6.0,12.0]:
        r=sweep_M(Mvals,[0.15],S=S)[:,0]; b,Ks,r2=fit_law(Mvals,r)
        print(f"   S={S:.3f}: M*={Ks:7.0f} (R2={r2:.2f})   [predict M* ~ S: doubling S ~ doubles M*]")
    np.save(os.path.join(os.path.dirname(__file__),"..","results","swing_lambdaM.npy"),
            np.vstack([Mvals,rate.T]))
    print("\nDECISIVE: if lambda(M) is exponential (R2 high, M* finite) AND M* rises with S AND M* shape")
    print("tracks 1/thr^2 like the NESO 799/449/218 hierarchy => causal Kramers mechanism confirmed.")
