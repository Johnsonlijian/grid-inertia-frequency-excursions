from pathlib import Path

import pandas as pd, numpy as np
from scipy import signal
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_derived"

# Cross-grid corner / relaxation timescale.
# GB: 1 Hz (resolves corner). IE/CE: 3-min (180s) dev series -> Nyquist 1/360=0.00278Hz.
# Nordic fingrid177: ~3-min frequency. All coarse grids CANNOT resolve the ~0.002-0.004Hz
# OU corner; we estimate a low-freq relaxation via AR(1) on the native cadence and PSD shape.

def ar1_relax(x, dt):
    x=np.asarray(x,float); x=x-np.nanmean(x)
    m=~np.isnan(x)
    x=x[m]
    rho=np.dot(x[:-1],x[1:])/np.dot(x[:-1],x[:-1])
    if rho<=0 or rho>=1:
        return rho, np.nan, np.nan
    tau=-dt/np.log(rho); fc=1/(2*np.pi*tau)
    return rho,tau,fc

out=[]

# --- Ireland (3-min dev) ---
ie=pd.read_parquet(DATA / "ie_freq_3min.parquet").sort_values('t')
# regular 180s? check
dt=ie['t'].diff().dt.total_seconds().dropna()
ie_dt=dt.median()
rho,tau,fc=ar1_relax(ie['dev'].values, ie_dt)
out.append(("Ireland (EirGrid 3-min)", ie_dt, len(ie), rho, tau, fc, 1/(2*ie_dt)))

# --- CE (3-min dev) ---
ce=pd.read_parquet(DATA / "ce_freq_3min.parquet").sort_values('t')
dt=ce['t'].diff().dt.total_seconds().dropna(); ce_dt=dt.median()
rho,tau,fc=ar1_relax(ce['dev'].values, ce_dt)
out.append(("CE/DE (3-min dev)", ce_dt, len(ce), rho, tau, fc, 1/(2*ce_dt)))

# --- Nordic fingrid177 (irregular ~3-min frequency Hz) ---
fg=pd.read_csv(DATA / "fingrid_177_frequency_2023-01-01_2025-05-31.csv")
fg['t']=pd.to_datetime(fg['startTime']); fg=fg.sort_values('t')
dt=fg['t'].diff().dt.total_seconds().dropna(); fg_dt=dt.median()
# resample to regular 3-min grid to make AR1 meaningful
fg2=fg.set_index('t')['value'].resample('3min').mean().interpolate(limit=3)
dev=fg2.values-50.0
rho,tau,fc=ar1_relax(dev, 180.0)
out.append(("Nordic (Fingrid 177, 3-min)", fg_dt, len(fg), rho, tau, fc, 1/(2*180.0)))

R=pd.DataFrame(out,columns=['grid','dt_s','n','ar1_rho','ar1_tau_s','ar1_fc_hz','nyquist_hz'])
print(R.to_string(index=False))
R.to_csv(DATA / "crossgrid_corner.csv", index=False)

# PSD shape for coarse grids (welch, note only low-f band available)
print("\n--- coarse-grid PSD low-f shape (only < Nyquist) ---")
for nm,ser,dt0 in [("IE",ie['dev'].values,180.0),("CE",ce['dev'].values,180.0),
                   ("Nordic",dev,180.0)]:
    x=np.asarray(ser,float); x=x[~np.isnan(x)]; x=x-x.mean()
    fr,P=signal.welch(x,fs=1/dt0,nperseg=min(1024,len(x)//8),detrend='constant')
    # loglog slope in available band
    m=(fr>fr[1])&(fr<fr[-1])
    s=np.polyfit(np.log(fr[m]),np.log(P[m]),1)[0]
    print(f"{nm}: Nyquist={1/(2*dt0):.5f}Hz  PSD loglog slope={s:.2f}  (flat~white/plateau, -2~drift-dominated)")
