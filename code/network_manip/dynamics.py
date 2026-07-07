"""
Equilibrium + stochastic integration of the reduced multi-machine swing model.
COI (center-of-inertia) frequency is the network analogue of GB system frequency.
"""
import numpy as np
from scipy.optimize import fsolve
from swing import build_reduced, internal_voltages
from ieee39 import GEN, GEN_BUSES, W_BASE, F_BASE, base_H_vector, base_D_vector, base_Pm_vector

def electrical_power(delta, E, G, B):
    """P_ei for all machines given angles delta (rad)."""
    n = len(delta)
    d = delta[:,None] - delta[None,:]
    P = E[:,None]*E[None,:]*(G*np.cos(d) + B*np.sin(d))
    return P.sum(axis=1)

def find_equilibrium(E, G, B, Pm):
    """Solve P_mi - P_ei = 0 for angles, with machine 0 (bus30) as reference=0.
    We solve for the n-1 relative angles and rescale Pm to be balanced so an
    equilibrium exists (redispatch slack to absorb the mismatch)."""
    n = len(E)
    # balance total mechanical power to total electrical losses+load implied by G
    # Simplest: set reference angle=0 and solve n-1 equations for angles 1..n-1,
    # using the n-th (slack, bus39 large inertia) to absorb residual.
    def eqs(x):
        delta = np.concatenate([[0.0], x])  # delta_0 = 0 reference
        Pe = electrical_power(delta, E, G, B)
        # equations: Pm_i - Pe_i = 0 for i=1..n-1 (drop slack eq 0)
        return (Pm - Pe)[1:]
    # adjust Pm so a solution near zero exists: subtract mean mismatch onto slack
    x0 = np.zeros(n-1)
    for _ in range(3):
        sol, info, ier, msg = fsolve(eqs, x0, full_output=True)
        x0 = sol
        if ier == 1:
            break
    delta_eq = np.concatenate([[0.0], sol])
    Pe_eq = electrical_power(delta_eq, E, G, B)
    # redefine Pm to exactly match Pe at equilibrium (consistent operating point)
    Pm_bal = Pe_eq.copy()
    return delta_eq, Pm_bal

def simulate(H, D, E, G, B, Pm, delta0, T, dt, sigma, tau_ou, seed,
             noise_buses=None, jump_rate=0.0, jump_size=0.0):
    """
    Euler-Maruyama integration of the swing model with OU power-injection noise.
    State: delta (n), omega (n rad/s deviation), xi (n OU noise pu).
    Returns COI frequency deviation time series f_coi (Hz) sampled every dt.

    H: inertia const per machine (s). D: damping. G,B: reduced conductance/susceptance.
    sigma: OU stationary std of power injection (pu). tau_ou: OU correlation time (s).
    jump_rate, jump_size: optional compound-Poisson (non-Gaussian) power shocks.
    """
    rng = np.random.default_rng(seed)
    n = len(H)
    ws = W_BASE
    M = 2.0*H/ws          # inertia coefficient
    Dn = D/ws
    if noise_buses is None:
        noise_buses = np.ones(n, dtype=bool)
    nb = noise_buses.astype(float)

    delta = delta0.copy()
    omega = np.zeros(n)
    xi = np.zeros(n)
    nsteps = int(T/dt)
    Htot = H.sum()
    # store COI frequency (weighted by H) as Hz deviation
    f_coi = np.empty(nsteps, dtype=np.float64)
    sqrt_dt = np.sqrt(dt)
    ou_a = np.exp(-dt/tau_ou)
    ou_b = sigma*np.sqrt(1.0 - ou_a*ou_a)

    for k in range(nsteps):
        # OU update of injection noise
        xi = ou_a*xi + ou_b*rng.standard_normal(n)*nb
        # optional Poisson jumps (non-Gaussian tail)
        if jump_rate > 0.0:
            njmp = rng.poisson(jump_rate*dt, n)
            xi = xi + jump_size*njmp*rng.choice([-1.0,1.0], n)*nb
        # electrical power
        dd = delta[:,None] - delta[None,:]
        Pe = (E[:,None]*E[None,:]*(G*np.cos(dd) + B*np.sin(dd))).sum(axis=1)
        # swing
        domega = (Pm + xi - Pe - Dn*omega)/M
        omega = omega + domega*dt
        delta = delta + omega*dt
        # COI frequency deviation in Hz
        omega_coi = (H*omega).sum()/Htot
        f_coi[k] = omega_coi/(2*np.pi)
    return f_coi
