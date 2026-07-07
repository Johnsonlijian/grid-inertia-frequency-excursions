"""Fig 5 - the two-regime law across four synchronous areas (closing mechanism figure).
x = excess kurtosis of the 3-min frequency deviation (shape classifier, measured);
y = attenuation a = measured(K*/Kmed)/(2/k^2) (range over k=2/2.5/3, measured).
All numbers audited/verified 2026-07-04/05. Vector PDF + 600dpi PNG via pub_style."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg")
from pub_style import (plt, CB, BROWN, save, set_title, CM_WIDTH_15,
                       LW_REF, MS_MAIN, FS_ANNOT, FS_TITLE)

GRIDS = [
    # name, exKurt(3min), a_lo, a_hi, color, marker, note
    ("Great Britain", -0.75, 4.13, 4.66, CB['green'],  's', "DC fast reserve"),
    ("Ireland",       -0.35, 2.64, 4.88, CB['orange'], '^', "DS3, SNSP limit (proxy dose)"),
    ("Nordic",        +1.49, 0.59, 0.78,  CB['purple'], 'o', "near-diffusive"),
    ("Australia (NEM)", -0.37, 0.57, 1.05, BROWN, 'v', "4th dosed; proxy dose"),
]
fig, ax = plt.subplots(figsize=(CM_WIDTH_15, 3.4))
# regime shading + divider at kurtosis 0
ax.axvspan(-1.1, 0, color=CB['blue'], alpha=0.06)
ax.axvspan(0, 2.1, color=CB['red'], alpha=0.05)
ax.axvline(0, color=CB['grey'], lw=LW_REF, ls=':')
ax.axhline(1.0, color=CB['grey'], lw=1.2, ls='--')
ax.text(-1.05, 1.06, 'pure diffusive first passage (a = 1)', fontsize=FS_ANNOT, ha='left', color='0.35')
ax.text(-1.03, 1.9, 'control-dominated\n(bounded, sub-Gaussian)', fontsize=FS_ANNOT, va='bottom', color='0.25')
ax.text(0.30, 3.2, 'inertia-limited\n(diffusive, heavy-tailed)', fontsize=FS_ANNOT, va='bottom', color='0.25')
LBL = {  # explicit label anchors (x, y) to avoid collisions
    "Great Britain": (-1.05, 6.2), "Ireland": (-0.30, 6.6), "Nordic": (0.80, 0.52), "Australia (NEM)": (-1.05, 0.60),
}
for name, kx, lo, hi, c, m, note in GRIDS:
    mid = np.sqrt(lo*hi)
    ax.errorbar([kx], [mid], yerr=[[mid-lo], [hi-mid]], fmt=m, color=c, ms=MS_MAIN+2,
                mfc='white' if name == 'Ireland' else c, capsize=3, lw=1.4, zorder=5)
    lx, ly = LBL[name]
    ax.annotate(f"{name}\n(a ≈ {lo:.1f}–{hi:.1f})", xy=(kx, mid), xytext=(lx, ly),
                fontsize=FS_ANNOT, color=c)
# 4th synchronous area: Continental Europe, placed by frequency shape ONLY (diffusive; no public CE inertia dose)
ax.plot([1.04],[1.0], marker='D', ms=MS_MAIN+3, mfc='none', mec='0.45', mew=1.7, zorder=6)
ax.annotate('Continental Europe\n(shape only,\non diffusive line)', xy=(1.04,1.0), xytext=(1.16,2.0),
            fontsize=FS_ANNOT, color='0.4', ha='left')
ax.set_yscale('log'); ax.set_ylim(0.4, 12); ax.set_xlim(-1.1, 2.15)
ax.set_xlabel('Excess kurtosis of frequency deviation (3-min)')
ax.set_ylabel('Attenuation  a = (K*/K$_{med}$) / (2/k²)')
set_title(ax, 'Two regimes across five synchronous areas:\nfrequency-distribution shape predicts inertia\'s leverage class')
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
save(fig, os.path.join(FIG, "fig5_regime"))
print("fig5_regime written")
