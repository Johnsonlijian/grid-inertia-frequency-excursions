"""Shared publication style for the P2 figure set (Nature Energy).

Single source of truth for the whole five-figure set: font family/sizes, line
widths, marker sizes, the colorblind-safe (Okabe-Ito) palette, panel labels and
titles.  Individual figure scripts should NOT override these — call TITLE_FS /
LW_* / MS_* / panel_label / set_title so every panel matches.
"""
import matplotlib as mpl, matplotlib.pyplot as plt
import scienceplots  # noqa
from cmcrameri import cm as cmc
plt.style.use(['science','no-latex'])

# ---- canonical type sizes (pt) -------------------------------------------------
FS_TITLE  = 8.5   # panel / axes titles
FS_LABEL  = 8.0   # axis labels
FS_TICK   = 7.0   # tick labels
FS_LEGEND = 6.5   # legend text
FS_ANNOT  = 6.5   # in-axes annotations
FS_PANEL  = 10.0  # bold a/b/c panel letters

# ---- canonical line / marker weights ------------------------------------------
LW_MAIN   = 1.6   # primary data curves
LW_FIT    = 1.4   # fit / secondary curves
LW_REF    = 1.1   # reference / guide lines (theory, axes markers)
LW_AXES   = 0.7   # spine width
MS_MAIN   = 5.0   # primary markers
MS_SMALL  = 4.0   # binned / scatter markers

mpl.rcParams.update({
    'figure.dpi':140, 'savefig.dpi':600,
    'font.size':FS_LABEL, 'axes.labelsize':FS_LABEL, 'axes.titlesize':FS_TITLE,
    'xtick.labelsize':FS_TICK, 'ytick.labelsize':FS_TICK, 'legend.fontsize':FS_LEGEND,
    'axes.linewidth':LW_AXES, 'lines.linewidth':LW_MAIN, 'lines.markersize':MS_MAIN,
    'legend.frameon':True, 'legend.framealpha':0.9, 'legend.edgecolor':'0.8',
    'legend.borderpad':0.4, 'legend.handlelength':1.6, 'legend.columnspacing':1.0,
    'axes.grid':False, 'font.family':'sans-serif',
    'axes.titlepad':4.0, 'axes.labelpad':2.5,
    'svg.fonttype':'none', 'pdf.fonttype':42, 'ps.fonttype':42,
})
# colorblind-safe qualitative set (Okabe-Ito) + Crameri ramps
CB = {'blue':'#0072B2','orange':'#E69F00','green':'#009E73','red':'#D55E00',
      'purple':'#CC79A7','sky':'#56B4E9','yellow':'#F0E442','black':'#000000','grey':'#7f7f7f'}
BROWN = '#8c564b'           # 4th qualitative accent (Australia NEM), kept distinct from CB
SEQ = cmc.batlow            # perceptually-uniform sequential
CM_WIDTH_1=3.5; CM_WIDTH_15=5.2; CM_WIDTH_2=7.0   # inches (single / 1.5 / double col)

# back-compat alias so scripts can read a canonical title size by one name
TITLE_FS = FS_TITLE

def panel_label(ax, s, x=-0.17, y=1.02):
    """Bold panel letter (a/b/...) at a consistent top-left position for every panel."""
    if not s:
        return
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight='bold', va='bottom', ha='right')

def set_title(ax, s):
    """Panel title at the one canonical size (avoids per-figure fontsize drift)."""
    ax.set_title(s, fontsize=FS_TITLE)

def save(fig, path):
    fig.savefig(path+'.png', bbox_inches='tight', dpi=600)
    fig.savefig(path+'.pdf', bbox_inches='tight')
    print('saved', path+'.png/.pdf')
