"""
Definitive multi-machine escape-law driver (IEEE 39-bus New England).

Produces:
  1. lambda(K) over a wide inertia range -> fit BOTH exp(-K/K*) and exp(-(K/K*)^2),
     report which wins (R2), K*, dynamic range.
  2. Threshold scaling: K*(thr) across several thresholds -> power-law exponent.
  3. Noise scaling: K*(sigma) across several sigma -> power-law exponent.
  4. Inertia-dialling by CONVERTER penetration (machines -> inertia-less GFL),
     independent of the H-scaling knob, to show the mechanism is about physical
     inertia not a scale trick.

Fully parallel over (config, g, realization). Long-correlated forcing regime
(tau ~ several s) where inertia genuinely buffers net-load ramps -> RoCoF law.
"""
import numpy as np, json, time, sys
from concurrent.futures import ProcessPoolExecutor
from swing import build_reduced, internal_voltages
from ieee39 import base_H_vector, base_D_vector
from dynamics import find_equilibrium
from fast_sim import _run

_M={}
def _init():
    Yred, go = build_reduced()
    G=np.ascontiguousarray(Yred.real); B=np.ascontiguousarray(Yred.imag)
    E=internal_voltages(go); H0=base_H_vector(); D0=base_D_vector()
    H0[9]=40.0   # balance the aggregate-slack machine so total inertia governs COI
    Pm=np.array([2.5,5.2,6.5,6.32,5.08,6.5,5.6,5.4,8.3,10.0])
    de,Pb=find_equilibrium(E,G,B,Pm)
    _M.update(dict(G=G,B=B,E=E,H0=H0,D0=D0,Pb=Pb,de=de))
    _run(H0,D0,E,G,B,Pb,de,5.0,0.002,0.1,0.004,1,np.ones(10),8.0,0.1,0.6,0.0,0.0)

def _apply_converters(H, conv_frac):
    H=H.copy()
    if conv_frac>0:
        order=np.argsort(H[:-1])  # exclude slack
        k=int(round(conv_frac*(len(H)-1)))
        for idx in order[:k]:
            H[idx]=H[idx]*0.02
    return H

def _task(a):
    (g,seed,T,dt,sigma,tau,Kp,thr,conv_frac)=a
    H=_apply_converters(_M['H0'], conv_frac)
    H=g*H
    c,fstd,fmax=_run(H,_M['D0'],_M['E'],_M['G'],_M['B'],_M['Pb'],_M['de'],
                     T,dt,sigma,tau,seed,np.ones(len(H)),Kp,thr,0.6,0.0,0.0)
    return (float(H.sum()),int(c),float(fstd),float(T))

def sweep(gvals, nreal, T, dt, sigma, tau, Kp, thr, conv_frac, ex):
    tasks=[]
    for g in gvals:
        for r in range(nreal):
            tasks.append((g,int(10000*g)+r*7919+conv_int(conv_frac)+int(1000*thr),
                          T,dt,sigma,tau,Kp,thr,conv_frac))
    res=list(ex.map(_task,tasks))
    from collections import defaultdict
    agg=defaultdict(lambda:[0,0.0,[]])
    for (K,c,fstd,T_) in res:
        agg[round(K,2)][0]+=c; agg[round(K,2)][1]+=T_; agg[round(K,2)][2].append(fstd)
    rows=[dict(K=K,events=agg[K][0],rate=agg[K][0]/agg[K][1],fstd=float(np.mean(agg[K][2])))
          for K in sorted(agg)]
    return rows

def conv_int(cf): return int(round(cf*1000))

def fit_forms(rows):
    Ks=np.array([r['K'] for r in rows]); rr=np.array([r['rate'] for r in rows])
    m=rr>0
    out={}
    if m.sum()>=3:
        x=Ks[m]; y=np.log(rr[m])
        # form 1: log rate = a - K/K*
        A1=np.vstack([np.ones_like(x),x]).T
        c1,*_=np.linalg.lstsq(A1,y,rcond=None); yh1=A1@c1
        r2_1=1-np.sum((y-yh1)**2)/np.sum((y-y.mean())**2)
        # form 2: log rate = a - (K/K*)^2  (linear in K^2)
        A2=np.vstack([np.ones_like(x),x**2]).T
        c2,*_=np.linalg.lstsq(A2,y,rcond=None); yh2=A2@c2
        r2_2=1-np.sum((y-yh2)**2)/np.sum((y-y.mean())**2)
        Kstar1=-1/c1[1] if c1[1]<0 else float('nan')
        Kstar2=(-1/c2[1])**0.5 if c2[1]<0 else float('nan')
        out=dict(exp_lin=dict(Kstar=float(Kstar1),R2=float(r2_1),slope=float(c1[1]),
                              lambda0=float(np.exp(c1[0]))),
                 exp_quad=dict(Kstar=float(Kstar2),R2=float(r2_2),coef=float(c2[1]),
                               lambda0=float(np.exp(c2[0]))),
                 npts=int(m.sum()),
                 decades=float(np.log10(rr[m].max()/rr[m].min())))
    return out

def main():
    t0=time.time()
    W=int(sys.argv[1]) if len(sys.argv)>1 else 48
    NR=int(sys.argv[2]) if len(sys.argv)>2 else 16
    T=float(sys.argv[3]) if len(sys.argv)>3 else 6000.0
    # REGIME: white power forcing + strong PFR restoring. Inertia buffers the
    # fast noise so COI variance ~ 1/K^p and the escape barrier grows with K.
    tau=0.004; Kp=8.0; dt=0.002
    # start above the saturated low-K corner; span ~1 order in K
    gvals=[0.5,0.65,0.8,1.0,1.25,1.55,1.9,2.3,2.8,3.4]
    result={'regime':dict(tau=tau,Kp=Kp,dt=dt,T=T,nreal=NR),'sweeps':{}}
    with ProcessPoolExecutor(max_workers=W, initializer=_init) as ex:
        # calibrate a base sigma and pick threshold ~3.2*fstd(g=1)
        sigma0=1.2
        cal=sweep([1.0],6,2500.0,dt,sigma0,tau,Kp,0.0001,0.0,ex)
        fstd1=cal[0]['fstd']
        thr0=round(3.2*fstd1,5)
        print(f'calib: fstd(g=1)={fstd1:.5f} sigma0={sigma0} thr0={thr0}',flush=True)

        # 1) baseline lambda(K)
        rows=sweep(gvals,NR,T,dt,sigma0,tau,Kp,thr0,0.0,ex)
        fit=fit_forms(rows)
        result['sweeps']['baseline']=dict(rows=rows,fit=fit,sigma=sigma0,thr=thr0)
        print('BASELINE',json.dumps(fit),flush=True)
        for r in rows: print(f"  K={r['K']:7.1f} ev={r['events']:4d} rate={r['rate']:.3e} fstd={r['fstd']:.4f}",flush=True)

        # 2) threshold scaling: K*(thr)
        thr_list=[round(x*fstd1,4) for x in [2.6,3.0,3.4,3.8,4.2]]
        thr_fits=[]
        for th in thr_list:
            rw=sweep(gvals,NR,T,dt,sigma0,tau,Kp,th,0.0,ex)
            ft=fit_forms(rw)
            thr_fits.append(dict(thr=th,fit=ft,rows=rw))
            print(f"  thr={th}: Kstar_lin={ft.get('exp_lin',{}).get('Kstar',float('nan')):.1f} "
                  f"R2lin={ft.get('exp_lin',{}).get('R2',float('nan')):.3f} "
                  f"Kstar_quad={ft.get('exp_quad',{}).get('Kstar',float('nan')):.1f} "
                  f"R2quad={ft.get('exp_quad',{}).get('R2',float('nan')):.3f} "
                  f"dec={ft.get('decades',float('nan')):.2f}",flush=True)
        result['sweeps']['threshold']=thr_fits

        # 3) noise scaling: K*(sigma) at fixed thr0
        sig_list=[0.9,1.05,1.2,1.4,1.6]
        sig_fits=[]
        for sg in sig_list:
            rw=sweep(gvals,NR,T,dt,sg,tau,Kp,thr0,0.0,ex)
            ft=fit_forms(rw)
            sig_fits.append(dict(sigma=sg,fit=ft,rows=rw))
            print(f"  sigma={sg}: Kstar_lin={ft.get('exp_lin',{}).get('Kstar',float('nan')):.1f} "
                  f"Kstar_quad={ft.get('exp_quad',{}).get('Kstar',float('nan')):.1f} "
                  f"dec={ft.get('decades',float('nan')):.2f}",flush=True)
        result['sweeps']['noise']=sig_fits

        # 4) converter-penetration dialling (independent of H-scale)
        conv_list=[0.0,0.2,0.4,0.6]
        conv_rows=[]
        for cf in conv_list:
            rw=sweep([1.0],NR*2,T,dt,sigma0,tau,Kp,thr0,cf,ex)
            conv_rows.append(dict(conv_frac=cf,K=rw[0]['K'],rate=rw[0]['rate'],
                                  events=rw[0]['events'],fstd=rw[0]['fstd']))
            print(f"  conv={cf}: K={rw[0]['K']:.1f} rate={rw[0]['rate']:.3e} ev={rw[0]['events']}",flush=True)
        result['sweeps']['converter']=conv_rows

    result['elapsed']=time.time()-t0
    with open('driver_result.json','w') as f: json.dump(result,f,indent=2)
    print(f'DONE {result["elapsed"]:.0f}s -> driver_result.json',flush=True)

if __name__=='__main__':
    main()
