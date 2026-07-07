# Effective-temperature / noise-intensity test

Question: if K* = S/(D*delta^2), do operational noise proxies modulate the inertia slope?
Expected sign: a positive K x noise interaction means high noise makes the K slope less negative,
equivalent to a larger K* and weaker inertia leverage at higher effective temperature.

Frequency-variance rows are labelled diagnostic because that proxy is computed from the same
frequency signal used to count excursions; operational ramp and VRE proxies are the cleaner tests.

## Interaction models

| system | threshold | proxy | role | n | events | b_K | K* | b_noise (z) | KxNoise b (z) | read |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| GB | 0.1 Hz | net-load ramp | operational | 23325 | 234733 | -0.00349 | 287 | 0.039 (4.7) | -0.00002 (-0.1) | not supporting |
| GB | 0.1 Hz | wind ramp | operational | 23325 | 234733 | -0.00318 | 314 | 0.016 (1.4) | 0.00000 (0.0) | directional only |
| GB | 0.1 Hz | solar ramp | operational | 23325 | 234733 | -0.00324 | 308 | 0.007 (0.7) | -0.00024 (-1.1) | not supporting |
| GB | 0.1 Hz | VRE-share ramp | operational | 23325 | 234733 | -0.00332 | 301 | 0.013 (1.2) | -0.00033 (-1.3) | not supporting |
| GB | 0.1 Hz | frequency sigma | diagnostic/outcome-adjacent | 23326 | 234734 | -0.00325 | 308 | 0.119 (11.2) | -0.00015 (-0.7) | not supporting |
| Nordic | 0.05 Hz | net-load ramp | operational | 21084 | 54382 | -0.01160 | 86 | 0.139 (14.2) | 0.00031 (0.8) | directional only |
| Nordic | 0.05 Hz | wind ramp | operational | 21084 | 54382 | -0.01023 | 98 | 0.091 (8.8) | 0.00003 (0.1) | directional only |
| Nordic | 0.05 Hz | solar ramp | operational | 21084 | 54382 | -0.01101 | 91 | -0.064 (-4.0) | -0.00224 (-3.8) | not supporting |
| Nordic | 0.05 Hz | VRE share | operational | 21085 | 54384 | -0.00601 | 166 | 0.105 (5.8) | -0.00087 (-1.7) | not supporting |
| Nordic | 0.05 Hz | VRE-share ramp | operational | 21084 | 54382 | -0.00920 | 109 | 0.113 (11.4) | 0.00072 (1.8) | directional only |
| Nordic | 0.1 Hz | net-load ramp | operational | 21084 | 4880 | -0.02375 | 42 | 0.235 (11.7) | 0.00006 (0.1) | directional only |
| Nordic | 0.1 Hz | wind ramp | operational | 21084 | 4880 | -0.02063 | 48 | 0.193 (7.8) | -0.00035 (-0.4) | not supporting |
| Nordic | 0.1 Hz | solar ramp | operational | 21084 | 4880 | -0.02187 | 46 | -0.074 (-1.4) | -0.00484 (-3.2) | not supporting |
| Nordic | 0.1 Hz | VRE share | operational | 21085 | 4880 | -0.01346 | 74 | 0.168 (3.6) | -0.00235 (-1.7) | not supporting |
| Nordic | 0.1 Hz | VRE-share ramp | operational | 21084 | 4880 | -0.01955 | 51 | 0.191 (6.5) | 0.00163 (1.6) | directional only |

## Low-vs-high noise split

| system | threshold | proxy | role | band | n | events | proxy median | b_K | z_K | K* |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| GB | 0.1 Hz | net-load ramp | operational | low_Q1 | 5847 | 54500 | 150.000 | -0.00395 | -4.0 | 253 |
| GB | 0.1 Hz | net-load ramp | operational | high_Q4 | 5833 | 63175 | 1674.000 | -0.00354 | -3.3 | 283 |
| GB | 0.1 Hz | wind ramp | operational | low_Q1 | 5858 | 53387 | 7.000 | -0.00209 | -1.8 | 478 |
| GB | 0.1 Hz | wind ramp | operational | high_Q4 | 5854 | 65620 | 101.000 | -0.00251 | -2.3 | 399 |
| GB | 0.1 Hz | solar ramp | operational | low_Q1 | 11304 | 113151 | 0.000 | -0.00396 | -3.5 | 253 |
| GB | 0.1 Hz | solar ramp | operational | high_Q4 | 5836 | 56701 | 725.000 | -0.00316 | -3.4 | 316 |
| GB | 0.1 Hz | VRE-share ramp | operational | low_Q1 | 5832 | 53760 | 0.001 | -0.00288 | -2.3 | 348 |
| GB | 0.1 Hz | VRE-share ramp | operational | high_Q4 | 5832 | 56250 | 0.032 | -0.00302 | -3.6 | 331 |
| GB | 0.1 Hz | frequency sigma | diagnostic/outcome-adjacent | low_Q1 | 5832 | 58065 | 0.031 | -0.00252 | -2.0 | 397 |
| GB | 0.1 Hz | frequency sigma | diagnostic/outcome-adjacent | high_Q4 | 5832 | 76775 | 0.075 | -0.00369 | -4.2 | 271 |
| Nordic | 0.05 Hz | net-load ramp | operational | low_Q1 | 5271 | 11155 | 186.290 | -0.01306 | -9.8 | 77 |
| Nordic | 0.05 Hz | net-load ramp | operational | high_Q4 | 5271 | 17589 | 2161.910 | -0.00902 | -7.2 | 111 |
| Nordic | 0.05 Hz | wind ramp | operational | low_Q1 | 5271 | 12036 | 102.175 | -0.00908 | -6.2 | 110 |
| Nordic | 0.05 Hz | wind ramp | operational | high_Q4 | 5271 | 16979 | 1497.191 | -0.01082 | -7.7 | 92 |
| Nordic | 0.05 Hz | solar ramp | operational | low_Q1 | 5289 | 16661 | 0.020 | -0.01100 | -6.6 | 91 |
| Nordic | 0.05 Hz | VRE share | operational | low_Q1 | 5272 | 9919 | 0.097 | -0.00815 | -2.8 | 123 |
| Nordic | 0.05 Hz | VRE share | operational | high_Q4 | 5272 | 17617 | 0.350 | -0.00930 | -5.1 | 108 |
| Nordic | 0.05 Hz | VRE-share ramp | operational | low_Q1 | 5271 | 11775 | 0.002 | -0.01047 | -7.7 | 96 |
| Nordic | 0.05 Hz | VRE-share ramp | operational | high_Q4 | 5271 | 16491 | 0.029 | -0.00671 | -5.1 | 149 |
| Nordic | 0.1 Hz | net-load ramp | operational | low_Q1 | 5271 | 846 | 186.290 | -0.02346 | -5.9 | 43 |
| Nordic | 0.1 Hz | net-load ramp | operational | high_Q4 | 5271 | 1845 | 2161.910 | -0.01467 | -4.1 | 68 |
| Nordic | 0.1 Hz | wind ramp | operational | low_Q1 | 5271 | 954 | 102.175 | -0.01730 | -2.7 | 58 |
| Nordic | 0.1 Hz | wind ramp | operational | high_Q4 | 5271 | 1881 | 1497.191 | -0.02043 | -6.4 | 49 |
| Nordic | 0.1 Hz | solar ramp | operational | low_Q1 | 5289 | 1479 | 0.020 | -0.02100 | -4.2 | 48 |
| Nordic | 0.1 Hz | VRE share | operational | low_Q1 | 5272 | 677 | 0.097 | -0.02172 | -1.9 | 46 |
| Nordic | 0.1 Hz | VRE share | operational | high_Q4 | 5272 | 1857 | 0.350 | -0.01819 | -4.7 | 55 |
| Nordic | 0.1 Hz | VRE-share ramp | operational | low_Q1 | 5271 | 921 | 0.002 | -0.02906 | -6.8 | 34 |
| Nordic | 0.1 Hz | VRE-share ramp | operational | high_Q4 | 5271 | 1694 | 0.029 | -0.01062 | -3.5 | 94 |

## Manuscript-level reading

- The interaction evidence is mixed, so this should not be used as a new headline claim.
- The cleanest positive pattern is in Nordic net-load and VRE-share ramps: the high-noise quartile has a
  weaker K slope and larger K* than the low-noise quartile at both thresholds.
- GB operational proxies do not show the same modulation, and the frequency-sigma diagnostic is outcome-adjacent.
- Safe wording: the operational-noise test is directionally consistent in the Nordic leg and motivates the
  K* = S/(D*delta^2) interpretation, but it remains exploratory and not causal identification.
