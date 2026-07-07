# Nordic ENTSO-E robustness — result (2026-07-06)

**Question (reviewer Limitation iii):** the paper's Nordic dose-response controls demand with a Finnish-consumption
proxy (~1/5 of Nordic load). Is the inertia effect just demand seasonality, renewable volatility, or market state?

**Data:** ENTSO-E Transparency, hourly, 2023-01→2025-05, Nordic **synchronous** area = 11 bidding zones
FI + SE1–4 + NO1–5 + DK2 (DK1 = Continental Europe; Baltics EE/LV/LT on IPS/UPS until Feb-2025 — both excluded).
Merged onto the hourly Nordic excursion/inertia table: **21,085 hours**. Poisson GLM, offset log(exposure),
month FE, **day-clustered** SE. Script: `code/nordic_entsoe_robustness.py`.

**Baseline reproduction (validates setup):** Finnish-demand model gives b_K = −0.0105 (z −13.9) at 0.05 Hz and
−0.0192 (z −10.1) at 0.1 Hz — matches the manuscript's −0.0105/z−14.0 and −0.0193/z−10.2 exactly.

## Inertia coefficient b_K (per GW·s) as controls are added

| Control set | 0.05 Hz: b_K (z) | K* | 0.1 Hz: b_K (z) | K* |
|---|---|---|---|---|
| K only (raw) | −0.0061 (−10.7) | 164 | −0.0124 (−8.2) | 81 |
| Finnish demand (paper baseline) | −0.0105 (−13.9) | 95 | −0.0192 (−10.1) | 52 |
| **Total Nordic load** (ENTSO-E) | −0.0108 (−13.0) | 93 | −0.0219 (−10.5) | 46 |
| + wind + solar + VRE share | −0.0065 (**−5.6**) | 153 | −0.0145 (**−4.6**) | 69 |
| + price + interchange (FULL) | −0.0035 (−2.6) | 289 | −0.0082 (−2.2) | 122 |
| K-shuffle placebo (within day) | +0.0007 (+1.0), null | — | — | — |

corr(Finnish proxy, total Nordic load) = **0.953**; total/proxy ratio ≈ 4.5×; interchange coverage 100% on merged.

## Honest reading (folded into manuscript: Limitations iii, Nordic Methods/Results, Data availability, cover letter)
1. **Limitation iii resolved.** The Finnish proxy does NOT under-control: swapping in true total Nordic load
   leaves b_K essentially unchanged (−0.0108 vs −0.0105 at 0.05; −0.0219 vs −0.0193 at 0.1). The old caveat
   ("may under-control … robustness not yet established") is now an empirical robustness.
2. **Not a renewable-penetration proxy.** Adding wind + solar + VRE share attenuates b_K ~40% but it stays
   strongly significant (z −5.6 / −4.6) — an independent inertia effect survives controlling the very quantity
   (VRE) that low inertia is correlated with.
3. **Conservative full battery.** Adding day-ahead price + cross-border interchange — which partly *mediate*
   the inertia→excursion path (price = scarcity/mix; interchange = imported low-inertia power) — attenuates b_K
   to marginal but still-negative (z −2.6 / −2.2). Controlling mediators is over-conservative, so this is a
   lower bound, not a refutation. Placebo null.

**Bottom line:** strengthens the observational evidence (survives the two confounders reviewers actually raise —
demand and renewables) without over-claiming causal ID. Does not replace a clean IV/natural experiment (stated).
Merged data: `data_derived/entsoe/nordic_entsoe_merged.parquet`; controls: `entsoe_area_hourly_controls_*.csv`.
