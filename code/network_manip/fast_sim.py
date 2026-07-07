"""
Numba-accelerated multi-machine swing integrator + escape counting.

Physics additions over the toy single-node OU:
  - real 10-machine New England topology (reduced admittance G,B)
  - heterogeneous inertias H_i, damping D_i
  - OU-correlated stochastic power injections at (renewable) buses
  - light primary frequency response Kp on COI (governor droop proxy) so the
    operating point is well-defined and the COI is a stationary process whose
    rare large excursions obey Kramers' law.

Escape event = |f_coi| upcrossing of threshold thr (Hz), with a refractory
reset (must return below thr*reset_frac before the next event counts), exactly
mirroring the GB 'up_0.1' style excursion counting.
"""
import numpy as np
from numba import njit

@njit(cache=True, fastmath=True)
def _run_bus(H, D, E, G, B, Pm, delta0, T, dt, sigma, tau_ou, seed,
             nb, Kp, thr, reset_frac, jump_rate, jump_size, tbus):
    """Same integrator but excursion counting on the LOCAL frequency of machine
    `tbus` (its rotor speed in Hz), not the COI. This mirrors the single-node OU
    escape at a physical node whose barrier is set by its own inertia + network."""
    np.random.seed(seed)
    n = H.shape[0]
    ws = 2.0*np.pi*50.0
    M = 2.0*H/ws
    Dn = D/ws
    Htot = 0.0
    for i in range(n):
        Htot += H[i]
    delta = delta0.copy()
    omega = np.zeros(n)
    xi = np.zeros(n)
    nsteps = int(T/dt)
    ou_a = np.exp(-dt/tau_ou)
    ou_b = sigma*np.sqrt(1.0 - ou_a*ou_a)
    count = 0
    armed = True
    fmax = 0.0
    sumsq = 0.0
    for k in range(nsteps):
        for i in range(n):
            xi[i] = ou_a*xi[i] + ou_b*np.random.standard_normal()*nb[i]
        if jump_rate > 0.0:
            for i in range(n):
                if nb[i] > 0.0 and np.random.random() < jump_rate*dt:
                    s = 1.0 if np.random.random() < 0.5 else -1.0
                    xi[i] += jump_size*s
        omega_coi = 0.0
        for i in range(n):
            omega_coi += H[i]*omega[i]
        omega_coi /= Htot
        for i in range(n):
            Pe = 0.0; di = delta[i]; Ei = E[i]
            for j in range(n):
                dd = di - delta[j]
                Pe += Ei*E[j]*(G[i,j]*np.cos(dd) + B[i,j]*np.sin(dd))
            pfr = -Kp*omega_coi
            domega = (Pm[i] + xi[i] - Pe - Dn[i]*omega[i] + pfr)/M[i]
            omega[i] += domega*dt
        for i in range(n):
            delta[i] += omega[i]*dt
        f = omega[tbus]/(2.0*np.pi)   # LOCAL bus frequency (Hz deviation)
        af = f if f >= 0.0 else -f
        if af > fmax: fmax = af
        sumsq += f*f
        if armed and af > thr:
            count += 1; armed = False
        if (not armed) and af < thr*reset_frac:
            armed = True
    fstd = np.sqrt(sumsq/nsteps)
    return count, fstd, fmax


@njit(cache=True, fastmath=True)
def _run_filt(H, D, E, G, B, Pm, delta0, T, dt, sigma, tau_ou, seed,
              nb, Kp, thr, reset_frac, jump_rate, jump_size, tau_filt):
    """COI escape on a LOW-PASS FILTERED COI frequency (1st-order, time const
    tau_filt ~ 1s), mimicking real grid frequency measurement which averages out
    fast inter-machine electromechanical modes. The filtered COI is the physical
    'system frequency' whose slow excursions the single-node OU model describes."""
    np.random.seed(seed)
    n = H.shape[0]
    ws = 2.0*np.pi*50.0
    M = 2.0*H/ws
    Dn = D/ws
    Htot = 0.0
    for i in range(n):
        Htot += H[i]
    delta = delta0.copy()
    omega = np.zeros(n)
    xi = np.zeros(n)
    nsteps = int(T/dt)
    ou_a = np.exp(-dt/tau_ou)
    ou_b = sigma*np.sqrt(1.0 - ou_a*ou_a)
    fa = np.exp(-dt/tau_filt)   # low-pass pole
    ffilt = 0.0
    count = 0
    armed = True
    fmax = 0.0
    sumsq = 0.0
    for k in range(nsteps):
        for i in range(n):
            xi[i] = ou_a*xi[i] + ou_b*np.random.standard_normal()*nb[i]
        if jump_rate > 0.0:
            for i in range(n):
                if nb[i] > 0.0 and np.random.random() < jump_rate*dt:
                    s = 1.0 if np.random.random() < 0.5 else -1.0
                    xi[i] += jump_size*s
        omega_coi = 0.0
        for i in range(n):
            omega_coi += H[i]*omega[i]
        omega_coi /= Htot
        for i in range(n):
            Pe = 0.0; di = delta[i]; Ei = E[i]
            for j in range(n):
                dd = di - delta[j]
                Pe += Ei*E[j]*(G[i,j]*np.cos(dd) + B[i,j]*np.sin(dd))
            pfr = -Kp*omega_coi
            domega = (Pm[i] + xi[i] - Pe - Dn[i]*omega[i] + pfr)/M[i]
            omega[i] += domega*dt
        for i in range(n):
            delta[i] += omega[i]*dt
        omega_coi = 0.0
        for i in range(n):
            omega_coi += H[i]*omega[i]
        omega_coi /= Htot
        fraw = omega_coi/(2.0*np.pi)
        ffilt = fa*ffilt + (1.0-fa)*fraw   # low-pass
        af = ffilt if ffilt >= 0.0 else -ffilt
        if af > fmax: fmax = af
        sumsq += ffilt*ffilt
        if armed and af > thr:
            count += 1; armed = False
        if (not armed) and af < thr*reset_frac:
            armed = True
    fstd = np.sqrt(sumsq/nsteps)
    return count, fstd, fmax


@njit(cache=True, fastmath=True)
def _run(H, D, E, G, B, Pm, delta0, T, dt, sigma, tau_ou, seed,
         nb, Kp, thr, reset_frac, jump_rate, jump_size):
    np.random.seed(seed)
    n = H.shape[0]
    ws = 2.0*np.pi*50.0
    M = 2.0*H/ws
    Dn = D/ws
    Htot = 0.0
    for i in range(n):
        Htot += H[i]
    delta = delta0.copy()
    omega = np.zeros(n)
    xi = np.zeros(n)
    nsteps = int(T/dt)
    ou_a = np.exp(-dt/tau_ou)
    ou_b = sigma*np.sqrt(1.0 - ou_a*ou_a)

    count = 0
    armed = True
    fmax = 0.0
    sumsq = 0.0
    # for COI restoring we need running COI omega
    for k in range(nsteps):
        # OU noise
        for i in range(n):
            xi[i] = ou_a*xi[i] + ou_b*np.random.standard_normal()*nb[i]
        if jump_rate > 0.0:
            for i in range(n):
                if nb[i] > 0.0:
                    # thin Poisson approx: prob jump in dt
                    if np.random.random() < jump_rate*dt:
                        s = 1.0 if np.random.random() < 0.5 else -1.0
                        xi[i] += jump_size*s
        # COI omega for primary response
        omega_coi = 0.0
        for i in range(n):
            omega_coi += H[i]*omega[i]
        omega_coi /= Htot
        # electrical power + swing
        for i in range(n):
            Pe = 0.0
            di = delta[i]
            Ei = E[i]
            for j in range(n):
                dd = di - delta[j]
                Pe += Ei*E[j]*(G[i,j]*np.cos(dd) + B[i,j]*np.sin(dd))
            # primary frequency response: -Kp * omega_coi distributed by inertia share
            pfr = -Kp*omega_coi
            domega = (Pm[i] + xi[i] - Pe - Dn[i]*omega[i] + pfr)/M[i]
            omega[i] += domega*dt
        for i in range(n):
            delta[i] += omega[i]*dt
        # recompute COI freq in Hz
        omega_coi = 0.0
        for i in range(n):
            omega_coi += H[i]*omega[i]
        omega_coi /= Htot
        f = omega_coi/(2.0*np.pi)
        af = f if f >= 0.0 else -f
        if af > fmax:
            fmax = af
        sumsq += f*f
        # excursion counting with refractory
        if armed and af > thr:
            count += 1
            armed = False
        if (not armed) and af < thr*reset_frac:
            armed = True
    fstd = np.sqrt(sumsq/nsteps)
    return count, fstd, fmax
