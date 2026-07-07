# Preregistration note for the Ireland third-grid test

Date recorded: 2026-07-04

This note records the fixed analysis plan for the Ireland third-grid test before the Ireland frequency/inertia proxy data were analysed.

## Fixed analysis plan

1. Construct period-level tables at the same cadence and with the same outcome definition used for the GB and Nordic analyses where data resolution permits.
2. Use measured kinetic energy where available; otherwise use SNSP as a prespecified inverse proxy for system inertia, with higher SNSP indicating lower synchronous inertia.
3. Estimate Poisson GLMs with exposure offsets and day-clustered robust standard errors.
4. Control for demand, wind and month fixed effects.
5. Report K* or its proxy-dose analogue using the same decision criteria as in the GB and Nordic analyses.
6. Classify frequency-shape regime using tail and boundedness diagnostics before interpreting the attenuation factor.

## Prespecified predictions

- P-A: After controls, the inertia/proxy dose should have the same protective sign as in the GB and Nordic analyses.
- P-B: The inferred sensitivity should vary monotonically with the threshold level.
- P-C: Ireland's shape diagnostics should predict where its attenuation factor lies relative to the GB and Nordic cases.
- P-D: If both occupation-count and upcrossing-rate metrics are available in the same grid, their ratio will be used only as a measurement calibration check, not as a post hoc model-selection device.

## Decision criteria

- If P-A and P-C hold, the third-grid replication supports the cross-grid mechanism.
- If P-A holds but P-C fails, the manuscript must report a replication of the protective association but weaken the regime-law interpretation.
- If P-A fails for reasons not attributable to low power or data resolution, the manuscript must report a boundary to the claimed generality.

All negative or inconclusive outcomes must be reported in the manuscript rather than being used to alter the preregistered specification.

