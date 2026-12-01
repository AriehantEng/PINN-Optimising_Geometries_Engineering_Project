## Shuffle test of the slope rule

Rule: measured/predicted in [0.8, 1.4], or, where both shifts are below 0.0005, |measured - predicted| <= 0.0003. Data: `docs/re_study/tierA/diagnostics_local_slope.json` (produced by `bifurcation/tier_a_diagnostics.py`).

- True pairing: **16 of 18** runs agree (disagree: parametric_re0.1_3090_q0.2_corners_s21, parametric_re0.1_3090_q0.65_corners_s21).
- 100,000 random pairings (seed 2026): at most **9** agree, mean 2.01; 0 reach 16.

| agreements | shuffles |
|---|---|
| 0 | 12,044 |
| 1 | 26,900 |
| 2 | 28,339 |
| 3 | 19,298 |
| 4 | 9,178 |
| 5 | 3,164 |
| 6 | 844 |
| 7 | 196 |
| 8 | 34 |
| 9 | 3 |
