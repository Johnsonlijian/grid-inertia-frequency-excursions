"""
Refined noise scaling (wider sigma range, threshold scaled with sigma to hold the
relative barrier fixed) + clean converter-penetration sweep with per-config
threshold calibration.
"""
import numpy as np, json, sys
from concurrent.futures import ProcessPoolExecutor
import driver as dv

def clean_fit(rows, rate_max=0.2):
    K=np.array([r['K'] for r in rows]); rr=np.array([r['rate'] for r in rows])
    m=(rr>0)&(rr<rate_max)
    if m.sum()<3: m=(rr>0)
    x=K[m]; y=np.log(rr[m]); A=np.vstack([np.ones_like(x),x]).T
    c,*_=np.linalg.lstsq(A,y,rcond=None); yh=A@c
    r2=1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
    return dict(Kstar=float(-1/c[1]) if c[1]<0 else float('nan'),
                R2=float(r2), n=int(m.sum()), lambda0=float(np.exp(c[0])))

if __name__=='__main__':
    W=int(sys.argv[1]) if len(sys.argv)>1 else 60
    NR=int(sys.argv[2]) if len(sys.argv)>2 else 24
    T=float(sys.argv[3]) if len(sys.argv)>3 else 6000.0
    tau=0.004; Kp=8.0; dt=0.002
    gvals=[0.5,0.65,0.8,1.0,1.25,1.55,1.9,2.3,2.8,3.4]
    out={'noise_wide':[], 'converter_clean':[]}
    with ProcessPoolExecutor(max_workers=W, initializer=dv._init) as ex:
        # ---- NOISE: hold thr/fstd(g=1,sigma) ~ constant (=3.2) so relative barrier fixed
        print('NOISE (thr scaled to hold relative barrier ~3.2 fstd):',flush=True)
        for sg in [0.7,0.9,1.1,1.4,1.8,2.3]:
            cal=dv.sweep([1.0],6,2500.0,dt,sg,tau,Kp,0.0001,0.0,ex)
            f1=cal[0]['fstd']; thr=round(3.2*f1,6)
            rows=dv.sweep(gvals,NR,T,dt,sg,tau,Kp,thr,0.0,ex)
            cf=clean_fit(rows)
            out['noise_wide'].append(dict(sigma=sg,thr=thr,fstd1=f1,**cf,rows=rows))
            print(f"  sigma={sg:.2f} thr={thr:.5f} K*={cf['Kstar']:.1f} R2={cf['R2']:.3f} n={cf['n']}",flush=True)
        sg=np.array([e['sigma'] for e in out['noise_wide']])
        ks=np.array([e['Kstar'] for e in out['noise_wide']])
        m=np.isfinite(ks)&(ks>0)
        if m.sum()>=3:
            p=np.polyfit(np.log(sg[m]),np.log(ks[m]),1)
            out['noise_exp']=float(p[0])
            print(f"  => K* ~ sigma^{p[0]:.2f} (relative-barrier-fixed)  R2fit={np.corrcoef(np.log(sg[m]),np.log(ks[m]))[0,1]**2:.3f}",flush=True)

        # ---- CONVERTER penetration with per-config threshold (fixed absolute thr
        #      to represent a fixed operational limit, but calibrate around a
        #      moderate multiple of the conv=0 fstd so counts stay in-range).
        print('CONVERTER (fixed absolute thr, sweep penetration -> K and rate):',flush=True)
        # calibrate thr on conv=0 baseline
        cal0=dv.sweep([1.0],6,2500.0,dt,1.2,tau,Kp,0.0001,0.0,ex)
        thrC=round(3.2*cal0[0]['fstd'],6)
        for cf_ in [0.0,0.1,0.2,0.3,0.4,0.5,0.6]:
            rows=dv.sweep([1.0],NR*2,T,dt,1.2,tau,Kp,thrC,cf_,ex)
            r=rows[0]
            out['converter_clean'].append(dict(conv_frac=cf_,K=r['K'],rate=r['rate'],
                                                events=r['events'],fstd=r['fstd'],thr=thrC))
            print(f"  conv={cf_:.2f} K={r['K']:.1f} rate={r['rate']:.3e} fstd={r['fstd']:.5f} ev={r['events']}",flush=True)
        # fit rate vs K across converter penetrations (independent inertia dial)
        Kc=np.array([e['K'] for e in out['converter_clean']])
        rc=np.array([e['rate'] for e in out['converter_clean']])
        mc=(rc>0)&(rc<0.3)
        if mc.sum()>=3:
            x=Kc[mc]; y=np.log(rc[mc]); A=np.vstack([np.ones_like(x),x]).T
            c,*_=np.linalg.lstsq(A,y,rcond=None); yh=A@c
            r2=1-np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
            out['converter_fit']=dict(Kstar=float(-1/c[1]) if c[1]<0 else float('nan'),
                                      R2=float(r2), n=int(mc.sum()))
            print(f"  CONVERTER exp fit: K*={out['converter_fit']['Kstar']:.1f} R2={r2:.3f} n={mc.sum()}",flush=True)
    json.dump(out, open('noise_conv_result.json','w'), indent=2)
    print('WROTE noise_conv_result.json',flush=True)
