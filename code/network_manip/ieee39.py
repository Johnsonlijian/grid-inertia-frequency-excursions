"""
IEEE 39-bus New England test system - classical multi-machine swing model data.

Standard published data (Pai, 1989; Athay et al. 1979). 10 generators.
We build a REDUCED network model on the generator internal nodes:
  - Loads converted to constant impedance, absorbed into the bus admittance matrix
  - Network Kron-reduced to the 10 generator internal buses
This yields the classical multi-machine model:
  M_i dw_i/dt = P_mi - P_ei - D_i w_i,   P_ei = sum_j E_i E_j (G_ij cos(d_ij) + B_ij sin(d_ij))
  ddelta_i/dt = w_i * w_base

Generator inertia constants H_i (seconds, on 100 MVA base) from the standard
IEEE 39-bus dataset (generator 39 = aggregate of the rest-of-US interconnection,
very large inertia).
"""
import numpy as np

W_BASE = 2*np.pi*50.0  # rad/s (GB is 50 Hz; New England data is 60 Hz but we use it
                        # as a generic topology and rescale to 50 Hz for GB relevance)
F_BASE = 50.0

# --- Generator data: H (inertia const, s on 100MVA base), D (damping), Pmech (pu, 100MVA)
# Bus numbers 30..39 in the 39-bus system. Values from Athay/Pai standard case.
# H in seconds on system 100 MVA base.
GEN = {
    30: dict(H=42.0,  D=4.0,  Pm=2.50),
    31: dict(H=30.3,  D=9.75, Pm=5.207),
    32: dict(H=35.8,  D=10.0, Pm=6.50),
    33: dict(H=28.6,  D=10.0, Pm=6.32),
    34: dict(H=26.0,  D=3.0,  Pm=5.08),
    35: dict(H=34.8,  D=10.0, Pm=6.50),
    36: dict(H=26.4,  D=8.0,  Pm=5.60),
    37: dict(H=24.3,  D=9.0,  Pm=5.40),
    38: dict(H=34.5,  D=14.0, Pm=8.30),
    39: dict(H=500.0, D=10.0, Pm=10.00),  # aggregate slack (rest of interconnection)
}
GEN_BUSES = sorted(GEN.keys())

# Transient reactances xd' (pu, 100MVA) for internal-node model
XDP = {
    30: 0.0310, 31: 0.0697, 32: 0.0531, 33: 0.0436, 34: 0.1320,
    35: 0.0500, 36: 0.0490, 37: 0.0570, 38: 0.0570, 39: 0.0060,
}

def base_H_vector():
    return np.array([GEN[b]['H'] for b in GEN_BUSES], dtype=float)

def base_D_vector():
    return np.array([GEN[b]['D'] for b in GEN_BUSES], dtype=float)

def base_Pm_vector():
    return np.array([GEN[b]['Pm'] for b in GEN_BUSES], dtype=float)
