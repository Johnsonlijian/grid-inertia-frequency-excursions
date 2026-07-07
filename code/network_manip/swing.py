"""
Classical multi-machine swing dynamics on the IEEE 39-bus New England system.

We build the reduced internal-node admittance matrix Y_red (10x10 complex) by:
  1. Building full bus admittance from line data
  2. Adding load-as-constant-impedance shunts
  3. Adding generator transient reactance branches from terminal buses to
     fictitious internal generator nodes
  4. Kron-reducing everything except the 10 internal generator nodes.

Then the electrical power injected by machine i is
  P_ei = sum_j E_i E_j |Y_ij| cos(theta_i - theta_j - angle(Y_ij))
        = E_i^2 G_ii + sum_{j!=i} E_i E_j ( G_ij cos(d_ij) + B_ij sin(d_ij) )

Swing (per-unit, machine i, 2H/w_s inertia):
  (2 H_i / w_s) dw_i/dt = P_mi - P_ei - (D_i/w_s) w_i     [w_i = deviation rad/s]
  d(delta_i)/dt = w_i

We drive it with stochastic power injections at the generator buses
representing net renewable/load imbalance (OU or non-Gaussian).

The KEY control knob: a global inertia scale g multiplies all H_i, OR we
convert a growing fraction of machines to "grid-following converters" by
setting their H_i -> very small (inertia-less) while retaining their power.
The aggregate system inertia K = sum_i H_i * S_i (proxied here by sum H_i on
common base) is the network analogue of the GB 'K' (GVA.s).
"""
import numpy as np
from ieee39 import GEN, GEN_BUSES, XDP, W_BASE, F_BASE

# ---------------------------------------------------------------------------
# IEEE 39-bus line data (from-bus, to-bus, R, X, B) pu on 100 MVA base.
# Standard New England 34-line + transformer set (Pai 1989).
# ---------------------------------------------------------------------------
LINES = [
    (1,2,0.0035,0.0411,0.6987),(1,39,0.0010,0.0250,0.7500),(2,3,0.0013,0.0151,0.2572),
    (2,25,0.0070,0.0086,0.1460),(2,30,0.0,0.0181,0.0),(3,4,0.0013,0.0213,0.2214),
    (3,18,0.0011,0.0133,0.2138),(4,5,0.0008,0.0128,0.1342),(4,14,0.0008,0.0129,0.1382),
    (5,6,0.0002,0.0026,0.0434),(5,8,0.0008,0.0112,0.1476),(6,7,0.0006,0.0092,0.1130),
    (6,11,0.0007,0.0082,0.1389),(6,31,0.0,0.0250,0.0),(7,8,0.0004,0.0046,0.0780),
    (8,9,0.0023,0.0363,0.3804),(9,39,0.0010,0.0250,1.2000),(10,11,0.0004,0.0043,0.0729),
    (10,13,0.0004,0.0043,0.0729),(10,32,0.0,0.0200,0.0),(12,11,0.0016,0.0435,0.0),
    (12,13,0.0016,0.0435,0.0),(13,14,0.0009,0.0101,0.1723),(14,15,0.0018,0.0217,0.3660),
    (15,16,0.0009,0.0094,0.1710),(16,17,0.0007,0.0089,0.1342),(16,19,0.0016,0.0195,0.3040),
    (16,21,0.0008,0.0135,0.2548),(16,24,0.0003,0.0059,0.0680),(17,18,0.0007,0.0082,0.1319),
    (17,27,0.0013,0.0173,0.3216),(19,20,0.0007,0.0138,0.0),(19,33,0.0007,0.0142,0.0),
    (20,34,0.0009,0.0180,0.0),(21,22,0.0008,0.0140,0.2565),(22,23,0.0006,0.0096,0.1846),
    (22,35,0.0,0.0143,0.0),(23,24,0.0022,0.0350,0.3610),(23,36,0.0005,0.0272,0.0),
    (25,26,0.0032,0.0323,0.5130),(25,37,0.0006,0.0232,0.0),(26,27,0.0014,0.0147,0.2396),
    (26,28,0.0043,0.0474,0.7802),(26,29,0.0057,0.0625,1.0290),(28,29,0.0014,0.0151,0.2490),
    (29,38,0.0008,0.0156,0.0),
]

# Bus loads (P, Q) pu on 100 MVA (from the standard case). Only nonzero listed.
LOADS = {
    3:(3.220,0.024),4:(5.000,1.840),7:(2.338,0.840),8:(5.220,1.760),
    12:(0.085,0.880),15:(3.200,1.530),16:(3.290,0.323),18:(1.580,0.300),
    20:(6.800,1.030),21:(2.740,1.150),23:(2.475,0.846),24:(3.086,-0.922),
    25:(2.240,0.472),26:(1.390,0.170),27:(2.810,0.755),28:(2.060,0.276),
    29:(2.835,0.269),31:(0.092,0.046),39:(11.04,2.500),
}

ALL_BUSES = list(range(1,40))

def build_reduced():
    """Return (Yred, gen_order) where Yred is 10x10 complex on internal gen nodes."""
    n = 39
    idx = {b: b-1 for b in ALL_BUSES}
    Y = np.zeros((n, n), dtype=complex)
    for (f,t,r,x,b) in LINES:
        y = 1.0/(r+1j*x)
        i,j = idx[f], idx[t]
        Y[i,i] += y + 1j*b/2
        Y[j,j] += y + 1j*b/2
        Y[i,j] -= y
        Y[j,i] -= y
    # loads as constant impedance: use a flat-start |V|=1 -> y_load = (P - jQ)/|V|^2
    for bus,(P,Q) in LOADS.items():
        Y[idx[bus], idx[bus]] += (P - 1j*Q)/1.0**2
    # generator internal nodes: add 10 extra nodes, connect via jXd'
    gen_order = GEN_BUSES
    ng = len(gen_order)
    Yfull = np.zeros((n+ng, n+ng), dtype=complex)
    Yfull[:n,:n] = Y
    for k,gb in enumerate(gen_order):
        int_node = n + k
        term = idx[gb]
        y = 1.0/(1j*XDP[gb])
        Yfull[int_node,int_node] += y
        Yfull[term,term] += y
        Yfull[int_node,term] -= y
        Yfull[term,int_node] -= y
    # Kron reduction: keep internal nodes (indices n..n+ng-1), eliminate 0..n-1
    keep = list(range(n, n+ng))
    elim = list(range(0, n))
    Ykk = Yfull[np.ix_(keep,keep)]
    Yke = Yfull[np.ix_(keep,elim)]
    Yek = Yfull[np.ix_(elim,keep)]
    Yee = Yfull[np.ix_(elim,elim)]
    Yred = Ykk - Yke @ np.linalg.solve(Yee, Yek)
    return Yred, gen_order

def internal_voltages(gen_order):
    """Approximate internal EMFs: |E_i| ~ 1.03..1.06, angle from a flat guess.
    For our purposes (imbalance-driven escape) we only need consistent E_i;
    exact power-flow init not critical since we drive the system out of
    equilibrium with noise and measure escape statistics relative to the
    system's own operating point (found numerically below)."""
    E = np.array([1.03 for _ in gen_order])
    return E
