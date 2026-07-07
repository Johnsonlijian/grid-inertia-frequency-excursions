"""Render the Nature Communications figure set for P2.

This script is the submission-facing figure renderer. It writes the same figure
filenames consumed by md2tex.py, using only project-relative paths.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = ROOT / "data_derived"
RESULTS = ROOT / "results"

PALETTE = {
    "gb": "#0072B2",
    "nordic": "#CC79A7",
    "ireland": "#E69F00",
    "nem": "#8C564B",
    "green": "#009E73",
    "red": "#D55E00",
    "sky": "#56B4E9",
    "grey": "#666666",
    "light_grey": "#D9D9D9",
    "black": "#111111",
}

mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.6,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "lines.linewidth": 1.55,
        "lines.markersize": 4.6,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def panel(ax, label: str) -> None:
    ax.text(
        -0.18,
        1.08,
        label,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def save(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in {
        "pdf": {},
        "svg": {},
        "png": {"dpi": 600},
    }.items():
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def err_from_z(b: float, z: float) -> float:
    return abs(b) / max(abs(z), 1e-9) * 1.96


def figure_1() -> None:
    import matplotlib.patches as patches

    fig = plt.figure(figsize=(7.5, 4.45))

    ax = fig.add_axes([0.055, 0.59, 0.89, 0.34])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def add_box(x, y, w, h, text, fc, ec, fs=7.0, weight="normal", lw=0.8):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=2,
        )
        ax.add_patch(rect)
        if text:
            ax.text(
                x + w / 2,
                y + h / 2,
                text,
                ha="center",
                va="center",
                fontsize=fs,
                fontweight=weight,
                linespacing=1.2,
                zorder=3,
            )
        return rect

    def add_arrow(xy1, xy2, label=None, yoff=0.055, color=PALETTE["grey"], ls="-"):
        ax.add_patch(
            patches.FancyArrowPatch(
                xy1,
                xy2,
                arrowstyle="-|>",
                mutation_scale=9,
                lw=0.85,
                linestyle=ls,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )
        if label:
            ax.text(
                (xy1[0] + xy2[0]) / 2,
                (xy1[1] + xy2[1]) / 2 + yoff,
                label,
                ha="center",
                va="center",
                fontsize=6.2,
                color=color,
                bbox={"fc": "white", "ec": "none", "pad": 0.6},
            )

    add_box(
        0.02,
        0.26,
        0.24,
        0.48,
        "",
        "#F7F7F7",
        PALETTE["grey"],
        lw=0.8,
    )
    ax.text(0.14, 0.65, "grid fluctuation state", ha="center", va="center", fontsize=6.6)
    ax.plot([0.055, 0.225], [0.57, 0.57], color=PALETTE["light_grey"], lw=0.55)
    ax.text(0.14, 0.50, "noise $S$", ha="center", va="center", fontsize=7.0, color=PALETTE["green"])
    ax.text(0.14, 0.42, "damping/reserve $D$", ha="center", va="center", fontsize=7.0, color=PALETTE["grey"])
    ax.text(0.14, 0.34, "inertia $K$", ha="center", va="center", fontsize=7.0, color=PALETTE["gb"])
    add_box(
        0.36,
        0.31,
        0.20,
        0.38,
        "swing variance\n$\\mathrm{Var}(\\Delta f)$\n$\\propto S/(D K)$",
        "#EEF4FB",
        PALETTE["gb"],
        fs=7.1,
    )
    add_box(
        0.66,
        0.38,
        0.16,
        0.24,
        "frequency\nthreshold\n$|\\Delta f|>\\delta$",
        "#FFF7E6",
        PALETTE["ireland"],
        fs=6.8,
    )
    add_box(
        0.66,
        0.13,
        0.16,
        0.20,
        "escape rate\n$\\lambda(K)$",
        "#FCEFEA",
        PALETTE["red"],
        fs=7.0,
    )
    add_box(
        0.86,
        0.18,
        0.12,
        0.40,
        "$K^*$\n$=S/(D\\delta^2)$\n\ngrid-specific\nsensitivity",
        "#FFFFFF",
        PALETTE["light_grey"],
        fs=6.4,
    )
    add_arrow((0.27, 0.50), (0.36, 0.50), None)
    add_arrow((0.56, 0.50), (0.66, 0.50), None, color=PALETTE["gb"])
    add_arrow((0.74, 0.38), (0.74, 0.33), color=PALETTE["red"])
    ax.plot([0.82, 0.86], [0.23, 0.23], color=PALETTE["light_grey"], lw=0.75, ls="--", zorder=1)
    ax.set_title("Mechanistic path from stochastic forcing to frequency excursions", pad=3)
    panel(ax, "a")

    ax = fig.add_axes([0.105, 0.14, 0.36, 0.31])
    x = np.linspace(-1.45, 1.45, 500)
    thr = 1.05
    sigma_low = 0.36
    sigma_high = 0.62
    y1 = np.exp(-0.5 * (x / sigma_low) ** 2) / (sigma_low * np.sqrt(2 * np.pi))
    y2 = np.exp(-0.5 * (x / sigma_high) ** 2) / (sigma_high * np.sqrt(2 * np.pi))
    ax.plot(x, y2 / y2.max(), color=PALETTE["sky"], lw=1.7)
    ax.plot(x, y1 / y1.max(), color=PALETTE["gb"], lw=2.0)
    ax.axvline(thr, color=PALETTE["grey"], ls=":", lw=1.0)
    ax.axvline(-thr, color=PALETTE["grey"], ls=":", lw=1.0)
    ax.fill_between(x[x >= thr], 0, (y2 / y2.max())[x >= thr], color=PALETTE["red"], alpha=0.14)
    ax.fill_between(x[x <= -thr], 0, (y2 / y2.max())[x <= -thr], color=PALETTE["red"], alpha=0.14)
    ax.text(-0.88, 0.78, "higher K", color=PALETTE["gb"], fontsize=6.5, ha="center")
    ax.text(0.62, 0.88, "lower K or\nhigher S", color=PALETTE["sky"], fontsize=6.5, ha="center")
    ax.text(1.14, 0.26, "escape\ntail", color=PALETTE["red"], fontsize=6.6, ha="left", va="center")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([-thr, 0, thr])
    ax.set_xticklabels([r"$-\delta$", "0", r"$+\delta$"])
    ax.set_yticks([])
    ax.set_xlabel("Frequency deviation")
    ax.set_ylabel("Probability density")
    ax.set_title("Inertia narrows fluctuations", pad=7)
    panel(ax, "b")

    ax = fig.add_axes([0.585, 0.14, 0.35, 0.31])
    k = np.linspace(0.25, 1.65, 90)
    for kstar, color, label in [
        (0.28, PALETTE["nordic"], "diffusive / small K*"),
        (0.72, PALETTE["gb"], "bounded / large K*"),
    ]:
        y = np.exp(-(k - 0.25) / kstar)
        ax.semilogy(k, y, color=color, lw=1.9)
        ax.text(k[-1] + 0.02, y[-1], label, color=color, fontsize=7.0, va="center")
    ax.text(
        0.06,
        0.11,
        "same escape form;\nK* differs by grid",
        transform=ax.transAxes,
        color=PALETTE["grey"],
        fontsize=7.0,
    )
    ax.set_xlim(0.22, 1.88)
    ax.set_ylim(3e-3, 1.25)
    ax.set_xlabel("Online inertia K (scaled)")
    ax.set_ylabel("Excursion rate")
    ax.set_title(r"$\lambda(K)=\lambda_0\exp(-K/K^*)$", pad=7)
    panel(ax, "c")

    save(fig, "fig1_mechanism")


def figure_2() -> None:
    specs = ["K only", "+ demand", "+ wind", "+ DC", "+ month"]
    gb_01 = [(+0.00080, +5.0), (-0.00406, -17.4), (-0.00231, -7.7), (-0.00184, -5.8), (-0.00312, -3.6)]
    final = [(0.10, -0.00312, -3.6, "well-powered"), (0.15, -0.00204, -1.6, "under-powered")]

    fig = plt.figure(figsize=(7.5, 3.25), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.04, wspace=0.34, hspace=0.04)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.34, 0.82, 0.98])

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(specs))
    b = np.array([v[0] for v in gb_01]) * 1000
    e = np.array([err_from_z(v[0], v[1]) for v in gb_01]) * 1000
    ax.axhline(0, color=PALETTE["black"], lw=0.75)
    ax.fill_between([-0.5, 4.5], -6.2, 0, color=PALETTE["green"], alpha=0.06, zorder=0)
    ax.errorbar(x, b, yerr=e, fmt="o-", color=PALETTE["gb"], capsize=2.5, lw=1.8, ms=4.6)
    ax.scatter([0], [b[0]], color=PALETTE["red"], zorder=5)
    ax.scatter([4], [b[4]], color=PALETTE["green"], zorder=5)
    ax.annotate(
        "raw sign\nis inverted",
        xy=(0, b[0]),
        xytext=(0.35, 1.55),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.8),
        color=PALETTE["red"],
        fontsize=7.0,
        ha="left",
    )
    ax.annotate(
        r"$K^*=320$ GVA s" + "\ncluster z = -3.6",
        xy=(4, b[4]),
        xytext=(2.45, -5.55),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=0.8),
        color=PALETTE["green"],
        fontsize=7.0,
        ha="left",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(specs, rotation=18, ha="right")
    ax.set_ylabel(r"Inertia coefficient $b_K$ ($10^{-3}$ per GVA s)")
    ax.set_title("GB dose-response after confounder control", pad=7)
    ax.set_ylim(-6.4, 2.3)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    tx = np.arange(len(final))
    vals = np.array([v[1] for v in final]) * 1000
    errs = np.array([err_from_z(v[1], v[2]) for v in final]) * 1000
    colors = [PALETTE["green"], PALETTE["grey"]]
    ax.axhline(0, color=PALETTE["black"], lw=0.75)
    bars = ax.bar(tx, vals, yerr=errs, color=colors, capsize=3, width=0.58)
    bars[0].set_alpha(0.92)
    bars[1].set_alpha(0.55)
    ax.set_xticks(tx)
    ax.set_xticklabels(["0.10 Hz", "0.15 Hz"])
    ax.set_ylabel(r"Fully controlled $b_K$ ($10^{-3}$)")
    ax.set_title("Primary threshold resolves;\ndeep tail does not", pad=7)
    ax.text(0, vals[0] - errs[0] - 0.35, "headline", ha="center", va="top", color=PALETTE["green"], fontsize=7)
    ax.text(1, vals[1] - errs[1] - 0.35, "n.s.", ha="center", va="top", color=PALETTE["grey"], fontsize=7)
    ax.set_ylim(-6.2, 2.3)
    panel(ax, "b")

    ax = fig.add_subplot(gs[0, 2])
    per = pd.read_parquet(DATA / "periods_with_confounds.parquet")
    per = per[per["n"] > 0].copy()
    per["start"] = pd.to_datetime(per["start"])
    per["y"] = per["up_0.1"]
    per["era"] = np.where(per["start"].dt.year == 2023, "2023", "2024-25")
    per["month"] = per["start"].dt.to_period("M").astype(str)
    per["day"] = per["start"].dt.date.astype(str)
    per["logoff"] = np.log(per["n"] / 3600.0)
    era_rows = []
    for era in ["2023", "2024-25"]:
        dd = per[per["era"] == era]
        for kind, formula in [
            ("raw", "y ~ K"),
            ("controlled", "y ~ K + ND + wind + C(month)"),
        ]:
            res = smf.glm(
                formula,
                data=dd,
                family=sm.families.Poisson(),
                offset=dd["logoff"],
            ).fit(cov_type="cluster", cov_kwds={"groups": dd["day"]})
            era_rows.append((era, kind, res.params["K"], res.tvalues["K"]))
    xpos = {"2023": 0, "2024-25": 1}
    offsets = {"raw": -0.08, "controlled": 0.08}
    colors = {"raw": PALETTE["red"], "controlled": PALETTE["green"]}
    markers = {"raw": "s", "controlled": "o"}
    for era, kind, coef, zval in era_rows:
        xx = xpos[era] + offsets[kind]
        yy = coef * 1000
        ee = err_from_z(coef, zval) * 1000
        ax.errorbar(
            xx,
            yy,
            yerr=ee,
            fmt=markers[kind],
            color=colors[kind],
            ms=4.4,
            capsize=2.3,
            label=kind if era == "2023" else None,
        )
    ax.axhline(0, color=PALETTE["black"], lw=0.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["2023", "2024-25"])
    ax.set_ylabel(r"$b_K$ ($10^{-3}$)")
    ax.set_title("Raw sign reverses;\ncontrolled slope stays negative", pad=7)
    ax.legend(loc="lower left", handlelength=1.0)
    ax.set_ylim(-4.8, 2.5)
    panel(ax, "c")

    save(fig, "fig2_gb_confound")


def figure_3() -> None:
    rows = [
        ("0.05 Hz", "raw", -0.00614, -10.8, 1.15),
        ("0.05 Hz", "controlled", -0.01054, -14.0, 0.85),
        ("0.10 Hz", "raw", -0.01246, -8.2, 0.15),
        ("0.10 Hz", "controlled", -0.01931, -10.2, -0.15),
    ]
    fig = plt.figure(figsize=(7.0, 3.05), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.98, 1.05])

    ax = fig.add_subplot(gs[0, 0])
    y = np.array([r[4] for r in rows], dtype=float)
    b = np.array([r[2] for r in rows]) * 1000
    e = np.array([err_from_z(r[2], r[3]) for r in rows]) * 1000
    colors = [PALETTE["nordic"] if r[1] == "controlled" else "#BDBDBD" for r in rows]
    ax.axvline(0, color=PALETTE["black"], lw=0.75)
    for yi, bi, ei, c, row in zip(y, b, e, colors, rows):
        label = row[1] if row[0] == "0.05 Hz" else None
        ax.errorbar(bi, yi, xerr=ei, fmt="o", color=c, capsize=2.5, ms=4.8, zorder=3, label=label)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["0.05 Hz", "0.10 Hz"])
    ax.set_xlabel(r"Nordic $b_K$ ($10^{-3}$ per GW s)")
    ax.set_title("Nordic confirmation strengthens after demand control", pad=7)
    ax.set_xlim(-24, 2)
    ax.set_ylim(-0.55, 1.55)
    ax.legend(loc="upper right", handlelength=1.0)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    k = np.array([2.0, 2.5, 3.0])
    gb = np.array([2.18, 1.49, 0.92])
    ireland = np.array([1.32, 0.95, 1.09])
    nordic = np.array([0.295, 0.218, 0.173])
    theory = 2.0 / k**2
    ax.plot(k, theory, "--", color=PALETTE["grey"], lw=1.2, label="diffusive prediction")
    series = [
        (gb, PALETTE["gb"], "s", "Great Britain"),
        (ireland, PALETTE["ireland"], "^", "Ireland proxy"),
        (nordic, PALETTE["nordic"], "o", "Nordic"),
    ]
    for values, color, marker, label in series:
        ax.plot(k, values, marker=marker, color=color, lw=1.7, ms=5.0, mfc="white" if marker == "^" else color)
        ax.text(3.05, values[-1], label, color=color, fontsize=6.8, va="center")
    ax.text(3.05, theory[-1], "diffusive prediction", color=PALETTE["grey"], fontsize=6.8, va="center")
    ax.set_yscale("log")
    ax.set_xlim(1.95, 3.45)
    ax.set_xlabel(r"Threshold $k\sigma$")
    ax.set_ylabel(r"Sensitivity $K^*/K_{med}$")
    ax.set_title("Matched thresholds expose grid-specific attenuation", pad=7)
    panel(ax, "b")

    save(fig, "fig3_nordic_crossregion")


def figure_4() -> None:
    arr = np.load(RESULTS / "swing_lambdaM.npy")
    mvals = arr[0]
    rates = arr[1:]
    thresholds = [0.10, 0.15, 0.20]
    colors = [PALETTE["gb"], PALETTE["ireland"], PALETTE["red"]]
    kstars = []

    fig = plt.figure(figsize=(7.0, 3.05), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 0.92])

    ax = fig.add_subplot(gs[0, 0])
    for rate, thr, color in zip(rates, thresholds, colors):
        mask = rate > 0
        coef, intercept = np.polyfit(mvals[mask], np.log(rate[mask]), 1)
        kstar = -1.0 / coef
        kstars.append(kstar)
        ax.semilogy(mvals[mask], rate[mask], "o", color=color, ms=4.4)
        mm = np.linspace(mvals[mask].min(), mvals[mask].max(), 80)
        ax.semilogy(mm, np.exp(intercept + coef * mm), color=color, lw=1.7, label=f"{thr:.2f} Hz")
    ax.set_xlabel("Dialed inertia M")
    ax.set_ylabel("Escape rate (events per hour)")
    ax.set_title("Swing manipulation reproduces exponential suppression", pad=7)
    ax.legend(title="Threshold", title_fontsize=6.8)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    th = np.array(thresholds)
    sim = np.array(kstars)
    pred = sim[0] * (th[0] / th) ** 2
    gb_data = np.array([799, 449, 218], dtype=float)
    ax.plot(th, sim / sim[0], "o-", color=PALETTE["gb"], lw=1.8, label="swing model")
    ax.plot(th, pred / pred[0], "--", color=PALETTE["black"], lw=1.1, label=r"$1/\delta^2$")
    ax.plot(th, gb_data / gb_data[0], "s-", color=PALETTE["green"], lw=1.5, label="GB binned fit")
    ax.set_xlabel("Excursion threshold (Hz)")
    ax.set_ylabel("Relative sensitivity")
    ax.set_title("Rarer excursions produce steeper sensitivity", pad=7)
    ax.legend()
    panel(ax, "b")

    save(fig, "fig4_swing")


def figure_5() -> None:
    grids = [
        ("Great Britain", -0.75, 4.13, 4.66, PALETTE["gb"], "s", (-1.02, 6.1)),
        ("Ireland", -0.35, 2.64, 4.88, PALETTE["ireland"], "^", (-0.35, 6.8)),
        ("Nordic", 1.49, 0.59, 0.78, PALETTE["nordic"], "o", (1.12, 0.55)),
    ]
    fig, ax = plt.subplots(figsize=(5.35, 3.45), constrained_layout=True)
    ax.axvspan(-1.1, 0, color=PALETTE["sky"], alpha=0.10, lw=0)
    ax.axvspan(0, 2.1, color=PALETTE["red"], alpha=0.06, lw=0)
    ax.axvline(0, color=PALETTE["grey"], lw=1.0, ls=":")
    ax.axhline(1, color=PALETTE["grey"], lw=1.15, ls="--")
    ax.text(-1.04, 1.06, "diffusive reference", fontsize=7.0, color=PALETTE["grey"], va="bottom")
    ax.text(-1.02, 1.8, "bounded frequency\ncontrol-dominated", fontsize=7.0, color=PALETTE["grey"])
    ax.text(0.28, 2.75, "heavy-tailed frequency\ninertia-limited", fontsize=7.0, color=PALETTE["grey"])

    for name, kurt, lo, hi, color, marker, label_xy in grids:
        mid = np.sqrt(lo * hi)
        ax.errorbar(
            kurt,
            mid,
            yerr=[[mid - lo], [hi - mid]],
            fmt=marker,
            color=color,
            mfc="white" if marker == "^" else color,
            ms=6.2,
            mew=1.4,
            capsize=3,
            lw=1.4,
            zorder=5,
        )
        ax.annotate(
            f"{name}\n{lo:.1f}-{hi:.1f}x",
            xy=(kurt, mid),
            xytext=label_xy,
            textcoords="data",
            color=color,
            fontsize=7.0,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.75),
        )
    ax.plot(1.04, 1.0, marker="D", ms=6.2, mfc="none", mec=PALETTE["grey"], mew=1.5)
    ax.annotate(
        "Continental Europe\nshape only",
        xy=(1.04, 1.0),
        xytext=(1.18, 1.80),
        color=PALETTE["grey"],
        fontsize=7.0,
        arrowprops=dict(arrowstyle="-", color=PALETTE["grey"], lw=0.7),
    )
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(
        -0.37,
        -0.08,
        marker="v",
        ms=6.2,
        color=PALETTE["nem"],
        transform=trans,
        clip_on=False,
        zorder=6,
    )
    ax.annotate(
        "Australia/NEM: proxy-dose replication;\nattenuation not matched",
        xy=(-0.37, -0.08),
        xycoords=trans,
        xytext=(-1.02, -0.23),
        textcoords=trans,
        color=PALETTE["nem"],
        fontsize=7.0,
        arrowprops=dict(arrowstyle="-", color=PALETTE["nem"], lw=0.7),
    )
    ax.set_yscale("log")
    ax.set_xlim(-1.1, 2.15)
    ax.set_ylim(0.40, 12)
    ax.set_xlabel("Excess kurtosis of 3-min frequency deviation")
    ax.set_ylabel(r"Attenuation $a=(K^*/K_{med})/(2/k^2)$")
    ax.set_title("Frequency shape stratifies inertia-limited and control-dominated regimes", pad=7)
    save(fig, "fig5_regime")


def main() -> None:
    figure_1()
    figure_2()
    figure_3()
    figure_4()
    figure_5()
    print("Rendered NC figure set to", FIG)


if __name__ == "__main__":
    main()
